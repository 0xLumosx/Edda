import hashlib
import importlib.util
import io
import json
import os
import random
import shutil
import sys
import tarfile
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

# Reuse the stub bootstrap from test_worker_fixes so tests run without GPU/torch installed
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "worker") not in sys.path:
    sys.path.insert(0, str(ROOT / "worker"))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

import test_worker_fixes  # noqa: E402,F401  (installs lightweight torch/transformers/peft stubs)
import storage_client  # noqa: E402
import trainer_engine  # noqa: E402


def _load_real_inference_engine():
    # Ensure minimal transformers symbols exist for importing real inference_engine.py
    tr_mod = sys.modules["transformers"]
    for attr in ("AutoModelForCausalLM", "AutoTokenizer", "BitsAndBytesConfig", "LogitsProcessor", "LogitsProcessorList", "StoppingCriteria", "StoppingCriteriaList", "TextIteratorStreamer"):
        if not hasattr(tr_mod, attr):
            setattr(tr_mod, attr, type(attr, (), {}))
    spec = importlib.util.spec_from_file_location("real_inference_engine", str(ROOT / "worker" / "inference_engine.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


inference_engine = _load_real_inference_engine()


class _WordTokenizer:
    """Deterministic lightweight tokenizer for testing token budgets, truncation, and SFT masking."""

    eos_token_id = 2

    def __init__(self):
        self._vocab = {"<eos>": 2, "<|im_end|>": 3}
        self._inv = {2: "<eos>", 3: "<|im_end|>"}
        self._next_id = 10

    def _id_for(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = self._next_id
            self._inv[self._next_id] = tok
            self._next_id += 1
        return self._vocab[tok]

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False, truncation: bool = False):
        if not text:
            return []
        ids = []
        for ch in str(text):
            ids.append(self._id_for(ch))
        return ids

    def decode(self, ids, skip_special_tokens: bool = True):
        out = []
        for i in ids:
            t = self._inv.get(int(i), "")
            if skip_special_tokens and t in ("<eos>", "<|im_end|>"):
                continue
            out.append(t)
        return "".join(out)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=None):
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if enable_thinking is False:
                parts.append("<think>\n\n</think>\n\n")
        return "".join(parts)

    def __call__(self, texts, return_tensors=None, truncation=False, max_length=None):
        txt = texts[0] if isinstance(texts, list) else texts
        ids = self.encode(txt)
        if truncation and max_length is not None:
            ids = ids[:max_length]

        class _Arr:
            def __init__(self, data):
                self.data = list(data)
                self.shape = (1, len(self.data))

            def to(self, dev):
                return self

            def __getitem__(self, idx):
                return self.data

        return {"input_ids": _Arr(ids), "attention_mask": _Arr([1] * len(ids))}


class TestP0InferenceFixes(unittest.TestCase):
    def test_encode_prompt_safely_reserves_output_tokens(self):
        eng = inference_engine.EddaInferenceEngine(base_model_id="Qwen/Qwen3-14B", max_model_len=2048)
        tok = _WordTokenizer()
        eng.tokenizer = tok
        eng.model = types.SimpleNamespace(device="cpu")

        # Install minimal tensor/torch helpers needed by _encode_prompt_safely
        torch_mod = sys.modules["torch"]
        orig_tensor = getattr(torch_mod, "tensor", None)
        orig_ones_like = getattr(torch_mod, "ones_like", None)
        orig_long = getattr(torch_mod, "long", None)

        class _FakeTensor:
            def __init__(self, rows):
                self.rows = rows
                self.shape = (len(rows), len(rows[0]) if rows else 0)

            def to(self, dev):
                return self

        torch_mod.long = int
        torch_mod.tensor = lambda data, dtype=None, device=None: _FakeTensor(data)
        torch_mod.ones_like = lambda t: _FakeTensor([[1] * t.shape[1]])
        try:
            long_prompt = "系统头部约束。" * 30 + "中段填充文本。" * 240 + "末尾生成指令。" * 30
            inputs = eng._encode_prompt_safely(long_prompt, reserve_output_tokens=512)
            # max_model_len=2048, reserve=512 -> prompt must be trimmed to <= 1536 tokens, keeping head & tail
            self.assertLessEqual(inputs["input_ids"].shape[1], 1536)
            self.assertEqual(inputs["input_ids"].shape[1], 1536)
            decoded = tok.decode(inputs["input_ids"].rows[0])
            self.assertTrue(decoded.startswith("系统头部约束。"))
            self.assertTrue(decoded.endswith("末尾生成指令。"))
        finally:
            if orig_tensor is None:
                delattr(torch_mod, "tensor")
            else:
                torch_mod.tensor = orig_tensor
            if orig_ones_like is None:
                delattr(torch_mod, "ones_like")
            else:
                torch_mod.ones_like = orig_ones_like
            if orig_long is None:
                delattr(torch_mod, "long")
            else:
                torch_mod.long = orig_long


class TestP1TrainingHardening(unittest.TestCase):
    def test_measure_probe_copy_metrics_catches_prefix_and_midbody_copy(self):
        prompt = (
            "【待文风改写的剧情逻辑初稿】\n"
            "深秋的风从戈壁滩北麓横扫过来，吹得四十二号射电望远镜的钢缆发出低沉而持久的金属颤鸣，值班员陈默合上了日志走进控制室并发现屏幕出现异常频谱脉冲信号。"
        )
        # Prefix verbatim copy (>=32 chars)
        out_prefix = "深秋的风从戈壁滩北麓横扫过来，吹得四十二号射电望远镜的钢缆发出低沉而持久的金属颤鸣，随后他关掉了阀门。"
        m1 = trainer_engine._measure_probe_copy_metrics(prompt, out_prefix)
        self.assertTrue(m1["copyAlert"])
        self.assertGreaterEqual(m1["prefixOverlap"], 32)

        # Mid-body verbatim copy (>=48 chars)
        out_mid = (
            "凌晨三点的观测站安静得只剩风扇低响。此时吹得四十二号射电望远镜的钢缆发出低沉而持久的金属颤鸣，值班员陈默合上了日志走进控制室并发现屏幕出现异常频谱脉冲信号。"
        )
        m2 = trainer_engine._measure_probe_copy_metrics(prompt, out_mid)
        self.assertTrue(m2["copyAlert"])
        self.assertGreaterEqual(m2["longestOverlap"], 48)

        # Genuine stylized rewrite passes cleanly
        out_good = "冷湖的夜风刮过铁塔支架，值班日志合拢的轻响被机柜嗡鸣吞没。示波器一角亮起一串违背天体衰减规律的脉冲曲线。"
        m3 = trainer_engine._measure_probe_copy_metrics(prompt, out_good)
        self.assertFalse(m3["copyAlert"])

    def test_budget_probe_user_prompt_preserves_assistant_header(self):
        tok = _WordTokenizer()
        sys_prompt = "你是中文小说作家。"
        huge_user = "故事开头段落。" * 100 + "中段冗余细节。" * 300 + "关键结尾转折。" * 100
        rendered = trainer_engine._budget_probe_user_prompt(tok, sys_prompt, huge_user, max_prompt_tokens=260)
        self.assertLessEqual(len(tok.encode(rendered)), 265)
        self.assertTrue(
            rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            f"Assistant generation header must remain intact! Tail={rendered[-80:]!r}",
        )
        self.assertIn("故事开头段落", rendered)
        self.assertIn("关键结尾转折", rendered)

    def test_cpt_does_not_pack_across_excluded_prose(self):
        tok = _WordTokenizer()
        data = [{"text": "左"*80}, {"text": "右"*90, "gapBefore": True, "chapterStart": True}]
        ds, _, stats = trainer_engine._build_causal_datasets(data, "text_cpt", "cpt", tok, 512, True, False, 0, 42)
        self.assertEqual(stats["total_tokens"], 172)
        self.assertEqual(len(ds), 2)
        for item in ds:
            text = tok.decode(item["input_ids"])
            self.assertFalse("左" in text and "右" in text)

    def test_build_causal_datasets_hygiene_dedup_and_post_snap_retention(self):
        tok = _WordTokenizer()
        good_user = "请将下面剧情扩写成小说：主角在雨夜登上旧灯塔检查蓄电池并发现海面远处出现异常光点。"
        good_ans = "暴雨斜打在灯塔锈蚀的铁梯上，陈默扶着栏杆爬上蓄电池室，刚拧开手电就看见黑漆漆的海平线上亮起了一道冷蓝色的脉冲光柱。"
        dup_rec = {"messages": [{"role": "user", "content": good_user}, {"role": "assistant", "content": good_ans}]}
        trailing_user = {
            "messages": [
                {"role": "user", "content": "写一段开场"},
                {"role": "assistant", "content": "雪落了下来。"},
                {"role": "user", "content": "接着写"},
            ]
        }
        assistant_only = {"messages": [{"role": "assistant", "content": "没有用户输入的一段话"}]}
        prompt_copy_label = {
            "messages": [
                {"role": "user", "content": "深秋的风从戈壁滩北麓横扫过来，吹得四十二号射电望远镜的钢缆发出低沉而持久的金属颤鸣。"},
                {"role": "assistant", "content": "深秋的风从戈壁滩北麓横扫过来，吹得四十二号射电望远镜的钢缆发出低沉而持久的金属颤鸣。"},
            ]
        }
        # Long assistant that gets cut below 85% at cutoff_len=140
        severely_truncated = {
            "messages": [
                {"role": "user", "content": "写一段很长的海底探测场景"},
                {"role": "assistant", "content": "深潜器缓慢下降穿过幽暗的温跃层。" * 15},
            ]
        }

        train_ds, val_ds, stats = trainer_engine._build_causal_datasets(
            records=[dup_rec, dup_rec, trailing_user, assistant_only, prompt_copy_label, severely_truncated],
            dataset_format="messages",
            effective_mode="sft",
            tokenizer=tok,
            cutoff_len=160,
            packing=False,
            qwen3_thinking=False,
            val_size=0.0,
            seed=42,
        )
        self.assertEqual(len(train_ds), 1, f"Only 1 clean unique sample should remain, stats={stats}")
        self.assertEqual(stats["dropped_malformed_roles"], 2)
        self.assertEqual(stats["dropped_prompt_copy_label"], 1)
        self.assertEqual(stats["dropped_duplicate_samples"], 1)
        self.assertEqual(stats["dropped_severe_truncation"], 1)

    def test_dpo_training_args_explicitly_set_label_names(self):
        class _FakeTA:
            def __init__(self, output_dir="", label_names=None, **kw):
                self.kw = {"output_dir": output_dir, "label_names": label_names, **kw}

        tr_mod = sys.modules["transformers"]
        orig_ta = getattr(tr_mod, "TrainingArguments", None)
        orig_te_ta = getattr(trainer_engine, "TrainingArguments", None)
        tr_mod.TrainingArguments = _FakeTA
        trainer_engine.TrainingArguments = _FakeTA
        try:
            args, _ = trainer_engine._build_training_args(
                work_dir=Path("/tmp/edda_dpo_test"),
                config={"epochs": 1, "batchSize": 1, "gradAccum": 1, "learningRate": 5e-6},
                use_bf16=True,
                use_fp16=False,
                has_val=True,
                is_dpo=True,
                train_dataset_size=20,
            )
            self.assertEqual(args.kw.get("label_names"), ["chosen_labels", "rejected_labels"])
        finally:
            if orig_ta is None:
                delattr(tr_mod, "TrainingArguments")
            else:
                tr_mod.TrainingArguments = orig_ta
            if orig_te_ta is not None:
                trainer_engine.TrainingArguments = orig_te_ta

    def test_generate_sample_isolates_rng_state(self):
        tr_mod = sys.modules["transformers"]
        torch_mod = sys.modules["torch"]
        orig_sc = getattr(tr_mod, "StoppingCriteria", None)
        orig_scl = getattr(tr_mod, "StoppingCriteriaList", None)
        orig_im = getattr(torch_mod, "inference_mode", None)

        class _FakeIM:
            def __enter__(self):
                return None

            def __exit__(self, *a):
                return False

        tr_mod.StoppingCriteria = type("StoppingCriteria", (), {})
        tr_mod.StoppingCriteriaList = list
        torch_mod.inference_mode = lambda: _FakeIM()
        try:
            tok = _WordTokenizer()

            class _FakeModel:
                training = True
                device = "cpu"
                config = types.SimpleNamespace(use_cache=False)

                def eval(self):
                    self.training = False

                def train(self):
                    self.training = True

                def generate(self, **kw):
                    # Mutate Python RNG heavily inside generate
                    for _ in range(17):
                        random.random()
                    return [kw["input_ids"].data + [tok._id_for("风"), tok._id_for("起")]]

            random.seed(2026)
            expected_next = [random.random() for _ in range(5)]

            random.seed(2026)
            events = []
            cb = trainer_engine.EddaTrainerCallback(
                run_id="run_rng_iso",
                emit=events.append,
                stop_event=threading.Event(),
                tokenizer=tok,
                sample_prompt="写一段风起",
                sample_steps=1,
                method_label="sft_lora",
            )
            cb._generate_sample(_FakeModel(), step=1)
            actual_next = [random.random() for _ in range(5)]
            self.assertEqual(actual_next, expected_next, "Probe generation must not perturb training RNG state")
        finally:
            if orig_sc is None:
                delattr(tr_mod, "StoppingCriteria")
            else:
                tr_mod.StoppingCriteria = orig_sc
            if orig_scl is None:
                delattr(tr_mod, "StoppingCriteriaList")
            else:
                tr_mod.StoppingCriteriaList = orig_scl
            if orig_im is None:
                delattr(torch_mod, "inference_mode")
            else:
                torch_mod.inference_mode = orig_im


class TestP3StorageIntegrity(unittest.TestCase):
    def test_is_complete_artifact_dir_rejects_config_only_and_missing_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Config-only LoRA dir must be rejected
            lora_bad = root / "lora_bad"
            lora_bad.mkdir()
            (lora_bad / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
            self.assertFalse(storage_client._is_complete_artifact_dir(lora_bad, "lora"))

            # Adding empty weight file still rejected
            (lora_bad / "adapter_model.safetensors").write_bytes(b"")
            self.assertFalse(storage_client._is_complete_artifact_dir(lora_bad, "lora"))

            # Non-empty weight file accepted
            (lora_bad / "adapter_model.safetensors").write_bytes(b"WEIGHTS_OK")
            self.assertTrue(storage_client._is_complete_artifact_dir(lora_bad, "lora"))

            # Sharded full model missing shard 2 rejected
            full_dir = root / "full_sharded"
            full_dir.mkdir()
            (full_dir / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
            (full_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w1": "model-00001-of-00002.safetensors", "w2": "model-00002-of-00002.safetensors"}}),
                encoding="utf-8",
            )
            (full_dir / "model-00001-of-00002.safetensors").write_bytes(b"SHARD1")
            self.assertFalse(storage_client._is_complete_artifact_dir(full_dir, "full"))
            (full_dir / "model-00002-of-00002.safetensors").write_bytes(b"SHARD2")
            self.assertTrue(storage_client._is_complete_artifact_dir(full_dir, "full"))

    def test_download_adapter_atomic_staging_leaves_no_partial_dir_on_incomplete_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Build a tar.gz containing ONLY adapter_config.json (missing weights!)
            bad_src = root / "bad_src"
            bad_src.mkdir()
            (bad_src / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
            tar_buf = io.BytesIO()
            with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
                tf.add(bad_src / "adapter_config.json", arcname="adapter_config.json")
            bad_archive = tar_buf.getvalue()

            cache_root = root / "cache"
            with mock.patch.object(storage_client, "_create_http_session", return_value=None), mock.patch.object(
                storage_client,
                "_fetch_ranged_bytes_resumable",
                return_value=(bad_archive, {}),
            ):
                with self.assertRaises(RuntimeError):
                    storage_client.download_adapter(
                        adapter_key="bad_lora_atomic",
                        storage_type="local",
                        storage_uri="local://bad_lora_atomic.tar.gz",
                        storage_config={},
                        server_http_url="http://127.0.0.1:9",
                        worker_token="tok",
                        cache_root=cache_root,
                        artifact_type="lora",
                    )

            dest = cache_root / "loras" / "bad_lora_atomic"
            self.assertFalse(dest.exists(), "Incomplete download must NEVER leave a partial dir at dest_dir")

    def test_chunked_upload_recovers_when_final_chunk_response_lost_but_server_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = Path(tmp) / "adapter"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
            (adapter_dir / "adapter_model.safetensors").write_bytes(b"FAKE_LORA_WEIGHTS_" * 100)

            status_calls = {"n": 0}
            post_calls = {"n": 0}

            class _FakeResp:
                def __init__(self, payload, status_code=200):
                    self._payload = payload
                    self.status_code = status_code
                    self.ok = 200 <= status_code < 300

                def json(self):
                    return self._payload

                def raise_for_status(self):
                    if not self.ok:
                        raise RuntimeError(f"HTTP {self.status_code}")

            class _FakeSession:
                def get(self, url, **kw):
                    status_calls["n"] += 1
                    if status_calls["n"] == 1:
                        return _FakeResp({"ok": True, "completed": False, "existing": {}})
                    # Second status check (during final chunk retry) confirms server already assembled it!
                    return _FakeResp(
                        {
                            "ok": True,
                            "completed": True,
                            "storageType": "local",
                            "storageUri": "local://edda_idem.tar.gz",
                            "sizeMb": 0.01,
                        }
                    )

                def post(self, url, **kw):
                    post_calls["n"] += 1
                    # Simulate network reset right after server assembled the single/final chunk
                    raise ConnectionResetError("Connection reset by peer after assembly")

                def close(self):
                    pass

            with mock.patch.object(storage_client, "_create_http_session", return_value=_FakeSession()), mock.patch.object(
                storage_client, "_sleep_interruptible", return_value=None
            ):
                st_type, st_uri, _ = storage_client._upload_local_chunked(
                    adapter_dir=adapter_dir,
                    adapter_key="edda_idem",
                    server_http_url="http://127.0.0.1:9",
                    worker_token="tok",
                    log_fn=lambda _: None,
                )

            self.assertEqual(st_type, "local")
            self.assertEqual(st_uri, "local://edda_idem.tar.gz")
            self.assertEqual(post_calls["n"], 1, "Should verify completed status on retry instead of blindly re-POSTing")
            self.assertGreaterEqual(status_calls["n"], 2)


if __name__ == "__main__":
    unittest.main()
