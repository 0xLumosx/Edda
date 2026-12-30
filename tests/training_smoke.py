"""Offline integration test. Uses a random single-layer model and writes only under a marked directory."""
import hashlib
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", ACCELERATE_USE_CPU="true")
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "worker"))
from trainer_engine import run_training, _work_partitions, _cache_reference_margins, DpoCollator, TokenizedCausalDataset


def verify_real_tokenizer(root):
    from transformers import AutoTokenizer
    from trainer_engine import _build_causal_datasets
    tokenizer = AutoTokenizer.from_pretrained(str(Path(os.environ["EDDA_TOKENIZER_DIR"]) / "Qwen/Qwen3-14B"),
                                             local_files_only=True)
    def build(records, limit):
        return _build_causal_datasets(records, "messages", "sft", tokenizer, limit, False, False, 0, 42)
    for limit in (1800, 4096):
        rows = [json.loads(s) for s in (Path(root) / f"grouped-{limit}.jsonl").read_text().splitlines()]
        ds, _, stats = build(rows, limit)
        assert stats["budget_verified"] == len(ds) == len(rows)
        by_hash = {r["sftBudget"]["tokenHash"]:r for r in rows}
        for item in ds:
            record = by_hash[hashlib.sha256(",".join(map(str,item["input_ids"])).encode()).hexdigest()]
            budget = record["sftBudget"]
            ids = item["input_ids"]
            rendered = tokenizer.apply_chat_template(record["messages"][:-1], tokenize=False,
                                                      enable_thinking=False, add_generation_prompt=True)
            prefix = tokenizer.encode(rendered, add_special_tokens=False)
            assert len(ids) == budget["tokens"] <= limit
            assert ids[:len(prefix)] == prefix and item["labels"][:len(prefix)] == [-100] * len(prefix)
            assert item["labels"][len(prefix):] == ids[len(prefix):]
            assert tokenizer.eos_token_id in ids[-3:]
            assert tokenizer.decode(ids[len(prefix):],skip_special_tokens=True).strip() == record["messages"][-1]["content"]
        assert stats["truncated_count"] == 0
        # A changed cutoff may still fit. Smaller limits or different token streams must fail closed.
        build(rows, 8192)
        for bad, cutoff in [(rows, 512),([dict(rows[0],sftBudget=dict(rows[0]["sftBudget"],tokenHash="changed"))],limit)]:
            try:
                build(bad, cutoff)
            except ValueError:
                pass
            else:
                raise AssertionError("accepted invalid tokenizer or incomplete example")
        print("PASS training prompt masks, assistant targets, EOS, changed budget and fingerprint",limit)


def smoke():
    # Force model loading onto the same device as this CPU-only Trainer on Apple Silicon.
    import trainer_engine as engine
    import transformers.training_args
    transformers.training_args.is_torch_mps_available = lambda: False
    load = engine.load_pretrained_text_model
    engine.load_pretrained_text_model = lambda src, opts: load(src, dict(opts, device_map="cpu", dtype=torch.float32))
    torch.set_num_threads(1)
    torch.manual_seed(42)
    root = Path(tempfile.mkdtemp(prefix="DELETABLE-edda-ml-"))
    print("Artifacts", root)
    base = root / "base"
    words = ["<pad>", "<unk>", "<end>", "user", "assistant", "system", "a", "b", "c", "d"]
    t = Tokenizer(models.WordLevel({s:i for i,s in enumerate(words)}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<end>", pad_token="<pad>", unk_token="<unk>",
        chat_template="{% for m in messages %}{{m.role}} {{m.content}} <end> {% endfor %}{% if add_generation_prompt %}assistant {% endif %}")
    tokenizer.save_pretrained(base)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(words), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
        pad_token_id=0, eos_token_id=2, bos_token_id=1, tie_word_embeddings=False,
    ))
    model.save_pretrained(base)
    parent = None
    for stage in ["cpt", "sft", "long", "dpo"]:
        meta = dict(plan="smoke", stage=stage)
        method = {"cpt":"cpt_lora", "dpo":"dpo_lora"}.get(stage,"sft_lora")
        records = []
        for split, symbol in [("train","a"), ("validation","b")]:
            r = {"edda":dict(**meta,work=symbol,split=split,task=stage)}
            if stage == "cpt":
                r["text"] = (symbol + " c ") * 90
            elif stage == "dpo":
                r.update(prompt=symbol,chosen="a b c d a b c d",rejected="a b c d d d d d")
            else:
                r["messages"] = [{"role":"user","content": (symbol+" ") * (800 if stage=="long" else 5)},
                    {"role":"assistant","content": "a b c d a b c d"}]
            records.append(r)
        try:
            _work_partitions([records[0],dict(records[1],edda=dict(records[1]["edda"],work="a"))],meta)
            raise AssertionError("overlapping work accepted")
        except ValueError:
            pass
        source = root / (stage + ".jsonl")
        source.write_text("".join(json.dumps(r)+"\n" for r in records))
        cfg = dict(precision="fp16",packing=True,cutoffLen=1024,seed=42,epochs=1,maxSteps=2,warmupRatio=0,
            batchSize=1,gradAccum=1,evalSteps=1,saveSteps=1,loggingSteps=1,
            loraR=4,loraAlpha=4,optim="adamw_torch",learningRate=0.001,gradientCheckpoint=False,
            loadBestModelAtEnd=True,valSize=0.0,earlyStoppingPatience=0,_workPlan=meta,
            sampleSteps=1,samplePrompt="a b" if stage=="sft" else "",pairedProbe=True)
        events = []
        def emit(e):
            events.append(e)
            if "line" in e:
                print(e["line"])
        dest = root / stage
        result = run_training(stage,source,"messages",str(base),cfg,dest,emit,threading.Event(),
                              train_method=method,resume_adapter_dir=parent)
        assert result["totalSteps"] == 2 and not result["stopped"]
        assert any(e.get("evalLoss") is not None for e in events)
        if stage=="sft":
            assert {e["variant"] for e in events if e["type"]=="train_sample"} == {"原始采样","写作参数"}
        model = PeftModel.from_pretrained(Qwen3ForCausalLM.from_pretrained(base),dest)
        assert torch.isfinite(model(torch.tensor([[3,6,2]])).logits).all()
        if stage == "dpo":
            assert any("初始权重的参考分差" in e.get("line","") for e in events)
        parent = dest
        print("PASS",stage)
    # Changing the policy after caching must never change the reference.
    row = {}
    for name, ids in [("chosen",[3,6,7,8,2]), ("rejected",[3,6,7,7,2])]:
        row.update({name+"_input_ids":ids, name+"_attention_mask":[1]*5, name+"_labels":[-100]+ids[1:]})
    data = TokenizedCausalDataset([row])
    collate = DpoCollator(0)
    _cache_reference_margins(model,[data],collate,lambda:False,print)
    margin = row["reference_margin"]
    with model.disable_adapter():
        assert abs(collate([row])["reference_margin"].item()-margin) < 1e-6
        _cache_reference_margins(model,[data],collate,lambda:False,print)
        assert abs(row["reference_margin"] - margin) > 1e-7
    print("PASS frozen parent reference")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        verify_real_tokenizer(sys.argv[1])
    else:
        smoke()
