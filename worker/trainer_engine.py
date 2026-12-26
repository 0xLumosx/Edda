"""
Edda Trainer Engine — Native PEFT + Transformers Trainer + bitsandbytes LoRA / QLoRA engine
tailored for Qwen3-8B novel SFT (Alpaca / ShareGPT / Messages) and Continual Pretraining (CPT).

Designed for clean compatibility with Colab's preinstalled torch 2.14 / transformers 5.x / peft 0.22
without fragile TRL version pin conflicts.
"""

import gc
import inspect
import json
import math
import random
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


def _extract_sft_messages(rec: Dict[str, Any], dataset_format: str) -> Optional[List[Dict[str, str]]]:
    if dataset_format == "messages" or isinstance(rec.get("messages"), list):
        msgs = []
        for m in rec.get("messages", []):
            role = str(m.get("role", "")).strip().lower()
            content = str(m.get("content", ""))
            if role in ("system", "user", "assistant") and content:
                msgs.append({"role": role, "content": content})
        return msgs if any(m["role"] == "assistant" for m in msgs) else None

    if dataset_format == "sharegpt" or isinstance(rec.get("conversations"), list):
        role_map = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant"}
        msgs = []
        for turn in rec.get("conversations", []):
            raw_role = str(turn.get("from", turn.get("role", ""))).strip().lower()
            role = role_map.get(raw_role)
            content = str(turn.get("value", turn.get("content", "")))
            if role and content:
                msgs.append({"role": role, "content": content})
        return msgs if any(m["role"] == "assistant" for m in msgs) else None

    if "instruction" in rec and "output" in rec:
        inst = str(rec.get("instruction") or "").strip()
        inp = str(rec.get("input") or "").strip()
        out = str(rec.get("output") or "").strip()
        sys_txt = str(rec.get("system") or "").strip()
        if not out:
            return None
        user_txt = f"{inst}\n\n{inp}".strip() if inp else inst
        msgs = []
        if sys_txt:
            msgs.append({"role": "system", "content": sys_txt})
        msgs.append({"role": "user", "content": user_txt or "请续写小说正文。"})
        msgs.append({"role": "assistant", "content": out})
        return msgs

    if "text" in rec and str(rec["text"]).strip():
        return [
            {"role": "user", "content": "请撰写一段高质量中文小说正文。"},
            {"role": "assistant", "content": str(rec["text"]).strip()},
        ]
    return None


def _extract_cpt_text(rec: Dict[str, Any]) -> str:
    if isinstance(rec.get("text"), str) and rec["text"].strip():
        return rec["text"].strip()
    if isinstance(rec.get("output"), str) and rec["output"].strip():
        return rec["output"].strip()
    if isinstance(rec.get("messages"), list):
        return "\n\n".join(str(m.get("content", "")) for m in rec["messages"] if m.get("content")).strip()
    if isinstance(rec.get("conversations"), list):
        return "\n\n".join(str(m.get("value", "")) for m in rec["conversations"] if m.get("value")).strip()
    return ""


class TokenizedCausalDataset(Dataset):
    def __init__(self, items: List[Dict[str, List[int]]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.items[idx]


class CausalLMCollator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        batch_input_ids = []
        batch_attention = []
        batch_labels = []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def _build_datasets(
    records: List[Dict[str, Any]],
    dataset_format: str,
    train_mode: str,
    tokenizer,
    cutoff_len: int,
    packing: bool,
    qwen3_thinking: bool,
    val_size: float,
    seed: int,
) -> Tuple[TokenizedCausalDataset, Optional[TokenizedCausalDataset]]:
    encoded: List[Dict[str, List[int]]] = []
    eos_id = tokenizer.eos_token_id

    effective_mode = train_mode
    if effective_mode == "auto":
        effective_mode = "cpt" if dataset_format == "text_cpt" else "sft"

    if effective_mode == "cpt":
        if packing:
            all_ids: List[int] = []
            for rec in records:
                txt = _extract_cpt_text(rec)
                if not txt:
                    continue
                ids = tokenizer.encode(txt, add_special_tokens=False)
                if ids:
                    all_ids.extend(ids)
                    if eos_id is not None:
                        all_ids.append(eos_id)
            for i in range(0, len(all_ids), cutoff_len):
                chunk = all_ids[i : i + cutoff_len]
                if len(chunk) >= 16:
                    encoded.append(
                        {
                            "input_ids": chunk,
                            "attention_mask": [1] * len(chunk),
                            "labels": list(chunk),
                        }
                    )
        else:
            for rec in records:
                txt = _extract_cpt_text(rec)
                if not txt:
                    continue
                ids = tokenizer.encode(txt, truncation=True, max_length=cutoff_len)
                if eos_id is not None and (not ids or ids[-1] != eos_id) and len(ids) < cutoff_len:
                    ids.append(eos_id)
                if len(ids) >= 8:
                    encoded.append(
                        {
                            "input_ids": ids,
                            "attention_mask": [1] * len(ids),
                            "labels": list(ids),
                        }
                    )
    else:
        for rec in records:
            msgs = _extract_sft_messages(rec, dataset_format)
            if not msgs:
                continue
            try:
                full_text = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=qwen3_thinking,
                )
            except TypeError:
                full_text = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )

            # Mask prompt tokens up to the final assistant reply so loss focuses on prose generation
            last_asst_idx = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
            prompt_msgs = msgs[:last_asst_idx]
            prompt_len = 0
            if prompt_msgs:
                try:
                    prompt_text = tokenizer.apply_chat_template(
                        prompt_msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=qwen3_thinking,
                    )
                except TypeError:
                    prompt_text = tokenizer.apply_chat_template(
                        prompt_msgs, tokenize=False, add_generation_prompt=True
                    )
                prompt_len = len(tokenizer.encode(prompt_text, add_special_tokens=False))

            full_ids = tokenizer.encode(full_text, add_special_tokens=False, truncation=True, max_length=cutoff_len)
            if len(full_ids) < 8:
                continue
            if prompt_len >= len(full_ids) - 4:
                # If prompt got truncated near cutoff_len, train on the whole sequence instead of all -100
                labels = list(full_ids)
            else:
                labels = [-100] * prompt_len + full_ids[prompt_len:]

            encoded.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                }
            )

    if not encoded:
        raise ValueError("数据集中没有解析出可训练的样本，请检查格式或增加文本长度。")

    rng = random.Random(seed)
    rng.shuffle(encoded)

    val_ds = None
    if val_size > 0 and len(encoded) >= 5:
        n_val = max(1, int(round(len(encoded) * min(0.3, val_size))))
        if len(encoded) - n_val >= 2:
            val_ds = TokenizedCausalDataset(encoded[:n_val])
            encoded = encoded[n_val:]

    return TokenizedCausalDataset(encoded), val_ds


class EddaTrainerCallback(TrainerCallback):
    def __init__(
        self,
        run_id: str,
        emit: Callable[[Dict[str, Any]], None],
        stop_event: threading.Event,
        tokenizer,
        sample_prompt: str,
        sample_steps: int,
    ):
        self.run_id = run_id
        self.emit = emit
        self.stop_event = stop_event
        self.tokenizer = tokenizer
        self.sample_prompt = sample_prompt.strip()
        self.sample_steps = int(sample_steps or 0)
        self.started_at = time.time()
        self.last_loss: Optional[float] = None
        self.stopped_by_user = False

    def _log(self, line: str) -> None:
        self.emit({"type": "train_log", "runId": self.run_id, "line": line})

    def on_train_begin(self, args, state, control, **kwargs):
        self.started_at = time.time()
        self.emit(
            {
                "type": "train_started",
                "runId": self.run_id,
                "totalSteps": int(state.max_steps or 0),
            }
        )
        self._log(f"[Train] Started LoRA training ({state.max_steps} total optimizer steps).")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        step = int(state.global_step or 0)
        total = int(state.max_steps or 0)
        train_loss = logs.get("loss")
        eval_loss = logs.get("eval_loss")
        lr = logs.get("learning_rate")
        grad_norm = logs.get("grad_norm")
        epoch = logs.get("epoch")

        if train_loss is not None and not math.isnan(float(train_loss)):
            self.last_loss = float(train_loss)

        eta_sec = None
        if step > 0 and total > step:
            elapsed = max(0.1, time.time() - self.started_at)
            eta_sec = int(round((elapsed / step) * (total - step)))

        if train_loss is not None or eval_loss is not None:
            self.emit(
                {
                    "type": "train_metric",
                    "runId": self.run_id,
                    "step": step,
                    "totalSteps": total,
                    "epoch": round(float(epoch), 3) if epoch is not None else None,
                    "trainLoss": round(float(train_loss), 4) if train_loss is not None else None,
                    "evalLoss": round(float(eval_loss), 4) if eval_loss is not None else None,
                    "lr": float(lr) if lr is not None else None,
                    "gradNorm": round(float(grad_norm), 4) if grad_norm is not None else None,
                    "etaSec": eta_sec,
                }
            )
            parts = [f"step {step}/{total}"]
            if train_loss is not None:
                parts.append(f"loss={float(train_loss):.4f}")
            if eval_loss is not None:
                parts.append(f"eval_loss={float(eval_loss):.4f}")
            if lr is not None:
                parts.append(f"lr={float(lr):.2e}")
            if grad_norm is not None:
                parts.append(f"grad_norm={float(grad_norm):.3f}")
            if eta_sec is not None:
                parts.append(f"eta={eta_sec}s")
            self._log("[Metric] " + " | ".join(parts))

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self.stop_event.is_set():
            self.stopped_by_user = True
            control.should_training_stop = True
            self._log(f"[Train] Stop requested at step {state.global_step}; saving LoRA checkpoint...")
            return control

        step = int(state.global_step or 0)
        if (
            self.sample_prompt
            and self.sample_steps > 0
            and step > 0
            and step % self.sample_steps == 0
            and model is not None
        ):
            self._generate_sample(model, step)
        return control

    def _generate_sample(self, model, step: int) -> None:
        self._log(f"[Sample] Generating probe novel excerpt at step {step}...")
        was_training = model.training
        prev_cache = getattr(model.config, "use_cache", False)
        try:
            model.eval()
            model.config.use_cache = True
            msgs = [
                {
                    "role": "system",
                    "content": "你是一位中文小说作家，请直接输出连贯的小说正文片段，不要写标题或说明。",
                },
                {"role": "user", "content": self.sample_prompt},
            ]
            try:
                prompt_text = self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt_text = self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )

            inputs = self.tokenizer([prompt_text], return_tensors="pt", truncation=True, max_length=1024)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=180,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            self.emit(
                {
                    "type": "train_sample",
                    "runId": self.run_id,
                    "step": step,
                    "prompt": self.sample_prompt,
                    "output": text,
                }
            )
            self._log(f"[Sample] Probe excerpt recorded ({len(text)} chars).")
        except Exception as exc:
            self._log(f"[Sample] Probe generation skipped due to error: {exc}")
        finally:
            model.config.use_cache = prev_cache
            if was_training:
                model.train()


def run_lora_training(
    run_id: str,
    dataset_path: Path,
    dataset_format: str,
    base_model: str,
    config: Dict[str, Any],
    output_dir: Path,
    emit: Callable[[Dict[str, Any]], None],
    stop_event: threading.Event,
) -> Dict[str, Any]:
    """
    Runs a complete PEFT LoRA / QLoRA training session and saves the adapter to output_dir.
    Returns dict: {stopped: bool, finalLoss: float | None, totalSteps: int}.
    """
    def log(line: str):
        print(f"[Edda Train {run_id}] {line}", flush=True)
        emit({"type": "train_log", "runId": run_id, "line": line})

    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_dir.parent / f"_{output_dir.name}_ckpt"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Parse hyperparameters cleanly with safe defaults
    train_mode = str(config.get("trainMode", "auto"))  # auto | sft | cpt
    precision = str(config.get("precision", "4bit"))  # 4bit | bf16 | fp16
    lora_r = int(config.get("loraR", 16))
    lora_alpha = int(config.get("loraAlpha", 32))
    lora_dropout = float(config.get("loraDropout", 0.05))
    target_modules_raw = config.get("targetModules", "all-linear")
    if isinstance(target_modules_raw, str):
        cleaned_tm = target_modules_raw.strip()
        if cleaned_tm == "all-linear" or not cleaned_tm:
            target_modules: Any = "all-linear"
        else:
            target_modules = [x.strip() for x in cleaned_tm.split(",") if x.strip()]
    else:
        target_modules = target_modules_raw or "all-linear"

    use_rslora = bool(config.get("useRslora", False))
    use_dora = bool(config.get("useDora", False))
    epochs = float(config.get("epochs", 3))
    max_steps = int(config.get("maxSteps", -1))
    batch_size = max(1, int(config.get("batchSize", 1)))
    grad_accum = max(1, int(config.get("gradAccum", 8)))
    cutoff_len = max(128, min(8192, int(config.get("cutoffLen", 2048))))
    lr = float(config.get("learningRate", 2e-4))
    scheduler = str(config.get("lrScheduler", "cosine"))
    warmup_ratio = float(config.get("warmupRatio", 0.05))
    weight_decay = float(config.get("weightDecay", 0.01))
    optim = str(config.get("optim", "paged_adamw_8bit"))
    seed = int(config.get("seed", 42))
    grad_ckpt = bool(config.get("gradientCheckpoint", True))
    packing = bool(config.get("packing", False))
    qwen3_thinking = bool(config.get("qwen3Thinking", False))
    val_size = float(config.get("valSize", 0.0))
    eval_steps = max(1, int(config.get("evalSteps", 20)))
    save_steps = max(1, int(config.get("saveSteps", 50)))
    logging_steps = max(1, int(config.get("loggingSteps", 1)))
    sample_prompt = str(config.get("samplePrompt", "") or "")
    sample_steps = int(config.get("sampleSteps", 0) or 0)

    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    bf16_supported = torch.cuda.is_available() and cc_major >= 8

    use_4bit = precision == "4bit"
    use_bf16 = (precision == "bf16" or (use_4bit and bf16_supported)) and bf16_supported
    use_fp16 = not use_bf16 and torch.cuda.is_available()

    if precision == "bf16" and not bf16_supported:
        log("[Config] Current GPU does not support native BF16 (compute capability < 8.0); switching to FP16.")

    if use_dora and use_4bit:
        log("[Config] DoRA with 4-bit quantization is slow on consumer GPUs; proceeding as requested.")

    log(
        f"[Config] base={base_model} | mode={train_mode} ({dataset_format}) | "
        f"precision={precision} (bf16={use_bf16}, fp16={use_fp16}) | r={lora_r} alpha={lora_alpha} | "
        f"lr={lr} bs={batch_size}x{grad_accum} len={cutoff_len} max_steps={max_steps}"
    )

    records: List[Dict[str, Any]] = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    log(f"[Dataset] Loaded {len(records)} raw records from {dataset_path.name}.")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_ds, val_ds = _build_datasets(
        records=records,
        dataset_format=dataset_format,
        train_mode=train_mode,
        tokenizer=tokenizer,
        cutoff_len=cutoff_len,
        packing=packing,
        qwen3_thinking=qwen3_thinking,
        val_size=val_size,
        seed=seed,
    )
    log(
        f"[Dataset] Prepared {len(train_ds)} train samples"
        + (f" and {len(val_ds)} validation samples." if val_ds else ".")
    )

    model = None
    trainer = None
    try:
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
        load_kwargs: Dict[str, Any] = {
            "device_map": "auto",
            "low_cpu_mem_usage": True,
        }
        if use_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            load_kwargs["dtype"] = compute_dtype
        else:
            load_kwargs["dtype"] = compute_dtype

        log(f"[Model] Loading base weights {base_model}...")
        try:
            model = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
        except TypeError:
            dt = load_kwargs.pop("dtype", compute_dtype)
            load_kwargs["torch_dtype"] = dt
            model = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)

        model.config.use_cache = False

        if use_4bit:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_ckpt)
        elif grad_ckpt:
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            use_rslora=use_rslora,
            use_dora=use_dora,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_cfg)
        trainable_params, all_params = model.get_nb_trainable_parameters()
        pct = 100.0 * trainable_params / max(1, all_params)
        log(f"[LoRA] Trainable params: {trainable_params:,} / {all_params:,} ({pct:.3f}%)")

        # Build TrainingArguments dynamically compatible with transformers 4.x & 5.x
        ta_sig = inspect.signature(TrainingArguments.__init__).parameters
        ta_kwargs: Dict[str, Any] = {
            "output_dir": str(work_dir),
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "learning_rate": lr,
            "lr_scheduler_type": scheduler,
            "weight_decay": weight_decay,
            "optim": optim,
            "logging_steps": logging_steps,
            "save_strategy": "no",
            "seed": seed,
            "bf16": use_bf16,
            "fp16": use_fp16,
            "gradient_checkpointing": grad_ckpt,
            "report_to": "none",
            "disable_tqdm": True,
            "remove_unused_columns": False,
            "dataloader_pin_memory": False,
        }
        if max_steps > 0:
            ta_kwargs["max_steps"] = max_steps
        else:
            ta_kwargs["num_train_epochs"] = max(0.1, epochs)

        if "warmup_ratio" in ta_sig:
            ta_kwargs["warmup_ratio"] = warmup_ratio
        elif "warmup_steps" in ta_sig and max_steps > 0:
            ta_kwargs["warmup_steps"] = max(0, int(round(max_steps * warmup_ratio)))

        if val_ds is not None:
            eval_key = "eval_strategy" if "eval_strategy" in ta_sig else "evaluation_strategy"
            ta_kwargs[eval_key] = "steps"
            ta_kwargs["eval_steps"] = eval_steps
            ta_kwargs["per_device_eval_batch_size"] = 1

        if "gradient_checkpointing_kwargs" in ta_sig and grad_ckpt:
            ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

        # Drop any keys unsupported by installed transformers version
        ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in ta_sig}
        training_args = TrainingArguments(**ta_kwargs)

        callback = EddaTrainerCallback(
            run_id=run_id,
            emit=emit,
            stop_event=stop_event,
            tokenizer=tokenizer,
            sample_prompt=sample_prompt,
            sample_steps=sample_steps,
        )

        trainer_sig = inspect.signature(Trainer.__init__).parameters
        trainer_kwargs: Dict[str, Any] = {
            "model": model,
            "args": training_args,
            "train_dataset": train_ds,
            "eval_dataset": val_ds,
            "data_collator": CausalLMCollator(pad_token_id=tokenizer.pad_token_id),
            "callbacks": [callback],
        }
        if "processing_class" in trainer_sig:
            trainer_kwargs["processing_class"] = tokenizer
        elif "tokenizer" in trainer_sig:
            trainer_kwargs["tokenizer"] = tokenizer

        trainer = Trainer(**trainer_kwargs)
        trainer.train()

        # Run one final probe sample if requested and not yet generated on the final step
        final_step = int(trainer.state.global_step or 0)
        if (
            sample_prompt.strip()
            and final_step > 0
            and (sample_steps <= 0 or final_step % sample_steps != 0)
            and not callback.stopped_by_user
        ):
            callback._generate_sample(model, final_step)

        log(f"[Save] Exporting LoRA adapter weights to {output_dir}...")
        model.save_pretrained(str(output_dir), safe_serialization=True)

        # Downcast fp32 trainable LoRA tensors to bf16/fp16 to halve storage & transfer size cleanly
        sf_path = output_dir / "adapter_model.safetensors"
        if sf_path.is_file():
            try:
                from safetensors.torch import load_file, save_file

                target_dt = torch.bfloat16 if use_bf16 else torch.float16
                sd = load_file(str(sf_path))
                casted = {
                    k: (v.to(target_dt) if v.is_floating_point() and v.dtype == torch.float32 else v)
                    for k, v in sd.items()
                }
                save_file(casted, str(sf_path))
                log(f"[Save] Saved compact {str(target_dt).replace('torch.', '')} adapter ({sf_path.stat().st_size / (1024 * 1024):.1f} MB).")
            except Exception as cast_exc:
                log(f"[Save] Kept original adapter dtype ({cast_exc}).")

        return {
            "stopped": callback.stopped_by_user,
            "finalLoss": callback.last_loss,
            "totalSteps": final_step,
        }
    finally:
        del trainer
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
