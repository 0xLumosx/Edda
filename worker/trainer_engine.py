"""
Edda Pluggable Post-Training Engine — Strategy-based training framework supporting:
- sft_lora (default): Supervised Fine-Tuning with LoRA / QLoRA
- cpt_lora: Continual Pretraining on raw novel prose with LoRA / QLoRA
- dpo_lora: Direct Preference Optimization (DPO) LoRA using the frozen initial policy as reference
- full_ft: Full-parameter SFT or CPT fine-tuning exporting a complete HF checkpoint

Extensible via @register_training_strategy("name") for future methods (e.g., GRPO / ORPO).
"""

import difflib
import gc
import hashlib
import inspect
import json
import math
import os
import random
import re
import threading
import time
from array import array
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from inference_engine import load_pretrained_text_model, resolve_model_source

STANDARD_TEXT_LINEAR_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

GLM_LINEAR_TARGETS = [
    "query_key_value",
    "dense",
    "dense_h_to_4h",
    "dense_4h_to_h",
]

TRAINING_STRATEGIES: Dict[str, Callable[..., Dict[str, Any]]] = {}


def register_training_strategy(name: str):
    def decorator(fn: Callable[..., Dict[str, Any]]):
        TRAINING_STRATEGIES[name] = fn
        return fn

    return decorator


def list_training_strategies() -> List[str]:
    return sorted(TRAINING_STRATEGIES.keys())


def resolve_safe_target_modules(model, target_modules_raw: Any) -> Any:
    """
    Resolves user target_modules while preventing 'all-linear' from accidentally injecting
    LoRA adapters into vision encoders or MoE routers on multimodal/MoE backbones.
    """
    if isinstance(target_modules_raw, list) and target_modules_raw:
        return target_modules_raw
    cleaned = str(target_modules_raw or "all-linear").strip()
    if cleaned and cleaned != "all-linear":
        return [x.strip() for x in cleaned.split(",") if x.strip()]

    model_type = str(getattr(getattr(model, "config", None), "model_type", "") or "").lower()
    arch_str = " ".join(getattr(getattr(model, "config", None), "architectures", []) or []).lower()
    is_hybrid_or_vlm = any(
        k in model_type or k in arch_str
        for k in ("vl", "3_5", "gemma3", "gemma4", "moe", "mllama", "conditional", "vision")
    )
    if not is_hybrid_or_vlm:
        return "all-linear"

    present_names = {name.split(".")[-1] for name, _ in model.named_modules()}
    std_hits = [m for m in STANDARD_TEXT_LINEAR_TARGETS if m in present_names]
    if std_hits:
        return std_hits
    glm_hits = [m for m in GLM_LINEAR_TARGETS if m in present_names]
    if glm_hits:
        return glm_hits
    return "all-linear"


def _build_lower_key_map(rec: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not isinstance(rec, dict):
        return out
    for k, v in rec.items():
        lk = str(k).lower()
        if lk not in out or k == lk:
            out[lk] = v
    return out


def _get_str_field(lk: Dict[str, Any], *names: str) -> str:
    for name in names:
        val = lk.get(name)
        if isinstance(val, str):
            return val.strip()
    return ""


def _has_str_key(lk: Dict[str, Any], *names: str) -> bool:
    return any(isinstance(lk.get(name), str) for name in names)


def _parse_context_wrapper(raw_context: str) -> Tuple[str, str]:
    """Strips ChatGLM / LuXun-GPT `Instruction: ...\\nInput: ...\\nAnswer:` wrappers cleanly."""
    text = str(raw_context or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return "", ""
    text = re.sub(r"(?:^|\n)[ \t]*(?:Answer|Response|Output)[ \t]*[:：][ \t]*$", "", text, flags=re.IGNORECASE).strip()
    m = re.match(
        r"^Instruction[ \t]*[:：][ \t]*([\s\S]*?)(?:\n[ \t]*Input[ \t]*[:：][ \t]*([\s\S]*))?$",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        inst = (m.group(1) or "").strip()
        inp = (m.group(2) or "").strip()
        if not inst and inp:
            return inp, ""
        return inst, inp
    m_inp = re.match(r"^Input[ \t]*[:：][ \t]*([\s\S]*)$", text, flags=re.IGNORECASE)
    if m_inp:
        return (m_inp.group(1) or "").strip(), ""
    return text, ""


def _extract_sft_messages(rec: Dict[str, Any], dataset_format: str) -> Optional[List[Dict[str, str]]]:
    """
    Extracts chat messages from a single SFT record regardless of heterogeneous file mixing.
    Never short-circuits on `dataset_format` when an individual record uses another valid schema.
    """
    del dataset_format  # Always inspect each record's own schema to avoid dropping mixed-format rows
    if not isinstance(rec, dict):
        return None
    lk = _build_lower_key_map(rec)
    role_map = {
        "system": "system",
        "human": "user",
        "user": "user",
        "gpt": "assistant",
        "assistant": "assistant",
        "model": "assistant",
    }

    if isinstance(lk.get("messages"), list):
        msgs = []
        for m in lk["messages"]:
            if not isinstance(m, dict):
                continue
            mlk = _build_lower_key_map(m)
            role = role_map.get(_get_str_field(mlk, "role", "from").lower())
            content = str(mlk.get("content") if mlk.get("content") is not None else (mlk.get("value") or ""))
            if role and content.strip():
                msgs.append({"role": role, "content": content})
        if any(m["role"] == "assistant" for m in msgs):
            return msgs

    if isinstance(lk.get("conversations"), list):
        msgs = []
        for turn in lk["conversations"]:
            if not isinstance(turn, dict):
                continue
            tlk = _build_lower_key_map(turn)
            role = role_map.get(_get_str_field(tlk, "from", "role").lower())
            content = str(tlk.get("value") if tlk.get("value") is not None else (tlk.get("content") or ""))
            if role and content.strip():
                msgs.append({"role": role, "content": content})
        if any(m["role"] == "assistant" for m in msgs):
            return msgs

    sys_txt = _get_str_field(lk, "system")
    inst = ""
    inp = ""
    out = ""
    matched_pair = False

    if _has_str_key(lk, "instruction") and _has_str_key(lk, "output", "response", "completion", "target", "answer"):
        inst = _get_str_field(lk, "instruction")
        inp = _get_str_field(lk, "input", "context")
        out = _get_str_field(lk, "output", "response", "completion", "target", "answer")
        matched_pair = True
    elif _has_str_key(lk, "question") and _has_str_key(lk, "answer", "response", "output", "target"):
        inst = _get_str_field(lk, "question")
        inp = _get_str_field(lk, "context", "input")
        out = _get_str_field(lk, "answer", "response", "output", "target")
        matched_pair = True
    elif _has_str_key(lk, "query") and _has_str_key(lk, "response", "answer", "output", "target"):
        inst = _get_str_field(lk, "query")
        inp = _get_str_field(lk, "context", "input")
        out = _get_str_field(lk, "response", "answer", "output", "target")
        matched_pair = True
    elif _has_str_key(lk, "prompt") and _has_str_key(lk, "completion", "response", "output", "target", "answer"):
        inst = _get_str_field(lk, "prompt")
        inp = _get_str_field(lk, "input", "context")
        out = _get_str_field(lk, "completion", "response", "output", "target", "answer")
        matched_pair = True
    elif _has_str_key(lk, "context") and _has_str_key(lk, "target", "output", "response", "answer", "completion"):
        inst, inp = _parse_context_wrapper(_get_str_field(lk, "context"))
        out = _get_str_field(lk, "target", "output", "response", "answer", "completion")
        matched_pair = True
    elif _has_str_key(lk, "input") and _has_str_key(lk, "output", "response", "target", "answer", "completion"):
        inst = _get_str_field(lk, "input")
        inp = ""
        out = _get_str_field(lk, "output", "response", "target", "answer", "completion")
        matched_pair = True
    elif _has_str_key(lk, "user", "human") and _has_str_key(lk, "assistant", "gpt", "model", "output", "response"):
        inst = _get_str_field(lk, "user", "human")
        inp = ""
        out = _get_str_field(lk, "assistant", "gpt", "model", "output", "response")
        matched_pair = True

    if matched_pair and out:
        if not inst and inp:
            inst, inp = inp, ""
        user_txt = f"{inst}\n\n{inp}".strip() if inp else inst
        msgs = []
        if sys_txt:
            msgs.append({"role": "system", "content": sys_txt})
        msgs.append({"role": "user", "content": user_txt or "请续写小说正文。"})
        msgs.append({"role": "assistant", "content": out})
        return msgs

    raw_text = _get_str_field(lk, "text", "content")
    if raw_text:
        return [
            {"role": "user", "content": "请撰写一段高质量中文小说正文。"},
            {"role": "assistant", "content": raw_text},
        ]
    return None


def _extract_cpt_text(rec: Dict[str, Any]) -> str:
    if not isinstance(rec, dict):
        return ""
    lk = _build_lower_key_map(rec)
    direct = _get_str_field(lk, "text", "output", "target", "answer", "completion", "response", "content")
    if direct:
        return direct
    if isinstance(lk.get("messages"), list):
        return "\n\n".join(
            str(m.get("content", "")) for m in lk["messages"] if isinstance(m, dict) and m.get("content")
        ).strip()
    if isinstance(lk.get("conversations"), list):
        return "\n\n".join(
            str(m.get("value", "")) for m in lk["conversations"] if isinstance(m, dict) and m.get("value")
        ).strip()
    return ""


def _extract_dpo_sample(rec: Dict[str, Any]) -> Optional[Tuple[Optional[str], str, str, str]]:
    if not isinstance(rec, dict):
        return None
    lk = _build_lower_key_map(rec)
    chosen = _get_str_field(lk, "chosen")
    rejected = _get_str_field(lk, "rejected")
    prompt = _get_str_field(lk, "prompt")
    if not prompt:
        inst = _get_str_field(lk, "instruction", "question", "query")
        inp = _get_str_field(lk, "input")
        if not inst and _has_str_key(lk, "context"):
            inst, inp = _parse_context_wrapper(_get_str_field(lk, "context"))
        prompt = f"{inst}\n\n{inp}".strip() if inp else inst
    sys_txt = _get_str_field(lk, "system") or None
    if not prompt or not chosen or not rejected:
        return None
    return sys_txt, prompt, chosen, rejected


def _apply_chat(tokenizer, msgs: List[Dict[str, str]], add_generation_prompt: bool, enable_thinking: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


class _TokenRows:
    """Unpadded rows. Every target is the input with a single ignored prefix."""
    def __init__(self, paired=False):
        self.paired = paired
        self.tokens = array("i")
        self.offsets = array("Q", [0])
        self.prefixes = array("I")

    def append(self, ids, prefix=0, rejected=None):
        if self.paired != (rejected is not None):
            raise ValueError("Expected a matching chosen/rejected pair")
        for seq in (ids, rejected) if self.paired else (ids,):
            if not 0 <= prefix <= len(seq):
                raise ValueError("Invalid prompt length")
            self.tokens.extend(seq)
            self.offsets.append(len(self.tokens))
        self.prefixes.append(prefix)

    def finalize(self):
        # Allocate once, after tokenization. Training and tail validation can
        # share this CPU storage while shuffling only their own row indices.
        if isinstance(self.tokens, array) and self.tokens:
            if self.tokens.itemsize != 4:
                raise ValueError("Expected 32-bit token IDs")
            self.tokens = torch.frombuffer(self.tokens, dtype=torch.int32).clone()

    def __len__(self):
        return len(self.prefixes)

    def __getitem__(self, i):
        prefix = self.prefixes[i]
        if i < 0:
            i += len(self)
        row = {}
        sides = ("chosen_", "rejected_") if self.paired else ("",)
        for k, side in enumerate(sides):
            j = len(sides) * i + k
            ids = self.tokens[self.offsets[j]:self.offsets[j + 1]].tolist()
            row[side + "input_ids"] = ids
            row[side + "attention_mask"] = [1] * len(ids)
            row[side + "labels"] = [-100] * prefix + ids[prefix:]
        return row


class TokenizedCausalDataset(Dataset):
    def __init__(self, items, order=None):
        self.items = items
        self.order = order
        self.margins = None

    def __len__(self) -> int:
        return len(self.items) if self.order is None else len(self.order)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.items[idx if self.order is None else self.order[idx]]
        if self.margins is not None:
            row["reference_margin"] = self.margins[idx]
        return row

    def set_margin(self, idx, value):
        if self.order is None:
            self.items[idx]["reference_margin"] = value
        else:
            if self.margins is None:
                self.margins = array("d", [0.0]) * len(self)
            self.margins[idx] = value


_HEAD_CHUNK = 512


def _active_chunks(labels, size=_HEAD_CHUNK):
    """Compute a bit per nonempty shifted target chunk before device transfer."""
    bits = 0
    for row in labels:
        for index, start in enumerate(range(1, len(row), size)):
            end = min(len(row), start + size)
            if row[start:end].count(-100) != end - start:
                bits |= 1 << index
    return bits


class CausalLMCollator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        batch_input_ids, batch_attention, batch_labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        batch = {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }
        if max_len > _HEAD_CHUNK:
            batch["_edda_chunks"] = _active_chunks(batch_labels)
        return batch


class DpoCollator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def _pad_group(self, seqs: List[List[int]], masks: List[List[int]], labels: List[List[int]]):
        max_len = max(len(x) for x in seqs)
        if self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem
        out_ids, out_mask, out_lbl = [], [], []
        for s, m, l in zip(seqs, masks, labels):
            pad_len = max_len - len(s)
            out_ids.append(s + [self.pad_token_id] * pad_len)
            out_mask.append(m + [0] * pad_len)
            out_lbl.append(l + [-100] * pad_len)
        return (
            torch.tensor(out_ids, dtype=torch.long),
            torch.tensor(out_mask, dtype=torch.long),
            torch.tensor(out_lbl, dtype=torch.long),
        )

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, Any]:
        c_ids, c_mask, c_lbl = self._pad_group(
            [f["chosen_input_ids"] for f in features],
            [f["chosen_attention_mask"] for f in features],
            [f["chosen_labels"] for f in features],
        )
        r_ids, r_mask, r_lbl = self._pad_group(
            [f["rejected_input_ids"] for f in features],
            [f["rejected_attention_mask"] for f in features],
            [f["rejected_labels"] for f in features],
        )
        batch = {
            "chosen_input_ids": c_ids,
            "chosen_attention_mask": c_mask,
            "chosen_labels": c_lbl,
            "rejected_input_ids": r_ids,
            "rejected_attention_mask": r_mask,
            "rejected_labels": r_lbl,
        }
        if "reference_margin" in features[0]:
            batch["reference_margin"] = torch.tensor([r["reference_margin"] for r in features], dtype=torch.float32)
        for side in ("chosen", "rejected"):
            if batch[side + "_labels"].shape[1] > _HEAD_CHUNK:
                batch[side + "_chunks"] = _active_chunks([r[side + "_labels"] for r in features])
        return batch


def _resolve_causal_backbone_and_head(model):
    """Returns (backbone, lm_head) for standard decoder-only CausalLM models (including PeftModel)."""
    unwrapped = model.module if hasattr(model, "module") else model
    base = unwrapped
    if hasattr(base, "get_base_model"):
        try:
            base = base.get_base_model()
        except Exception:
            pass
    lm_head = getattr(base, "lm_head", None)
    backbone = getattr(base, "model", None)
    # Guard against multimodal wrappers where base.model wraps language_model + vision_tower
    if backbone is None or lm_head is None or not hasattr(lm_head, "weight"):
        return None, None
    if hasattr(backbone, "vision_tower") or hasattr(backbone, "visual"):
        return None, None
    return backbone, lm_head


class ChunkedCausalLMTrainer(Trainer):
    """
    Computes exact causal-LM cross-entropy in 512-token chunks over lm_head with activation
    checkpointing, cutting peak logits VRAM on 150k-vocab models (e.g. Qwen3 at 6K-8K len)
    from ~10 GiB down to <0.6 GiB with mathematically identical gradients.
    """

    def __init__(self, *args, lm_chunk_size: int = _HEAD_CHUNK, **kwargs):
        super().__init__(*args, **kwargs)
        self.lm_chunk_size = max(128, int(lm_chunk_size))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Never pass private CPU metadata to a model, including fallback models.
        if "_edda_chunks" in inputs:
            inputs = dict(inputs)
            active = inputs.pop("_edda_chunks")
        else:
            active = None
        labels = inputs.get("labels")
        input_ids = inputs.get("input_ids")
        allow_chunked = (not return_outputs) or bool(getattr(self.args, "prediction_loss_only", False))
        if (
            not allow_chunked
            or labels is None
            or input_ids is None
            or input_ids.ndim != 2
            or input_ids.shape[1] <= self.lm_chunk_size
        ):
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        backbone, lm_head = _resolve_causal_backbone_and_head(model)
        if backbone is None or lm_head is None:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        if active is None or self.lm_chunk_size != _HEAD_CHUNK:
            active = _active_chunks(labels.detach().cpu().tolist(), self.lm_chunk_size)
        attention_mask = inputs.get("attention_mask")
        backbone_out = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = backbone_out[0] if isinstance(backbone_out, tuple) else backbone_out.last_hidden_state

        shift_hidden = hidden[:, :-1, :]
        shift_labels = labels[:, 1:]
        seq_len = shift_hidden.shape[1]

        valid_mask = shift_labels != -100
        valid_tokens = valid_mask.sum()
        if not active:
            zero_loss = shift_hidden.sum() * 0.0
            return (zero_loss, {"loss": zero_loss}) if return_outputs else zero_loss

        head_dtype = lm_head.weight.dtype

        def _chunk_ce(h_chunk: torch.Tensor, l_chunk: torch.Tensor) -> torch.Tensor:
            logits_c = lm_head(h_chunk.to(head_dtype))
            return F.cross_entropy(
                logits_c.reshape(-1, logits_c.size(-1)).float(),
                l_chunk.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )

        total_loss: Optional[torch.Tensor] = None
        use_ckpt = model.training and torch.is_grad_enabled()
        for start in range(0, seq_len, self.lm_chunk_size):
            end = min(seq_len, start + self.lm_chunk_size)
            l_chunk = shift_labels[:, start:end]
            if not (active & (1 << (start // self.lm_chunk_size))):
                continue
            h_chunk = shift_hidden[:, start:end, :]
            if use_ckpt:
                chunk_loss = grad_checkpoint(_chunk_ce, h_chunk, l_chunk, use_reentrant=False)
            else:
                chunk_loss = _chunk_ce(h_chunk, l_chunk)
            total_loss = chunk_loss if total_loss is None else (total_loss + chunk_loss)

        if total_loss is None:
            zero_loss = shift_hidden.sum() * 0.0
            return (zero_loss, {"loss": zero_loss}) if return_outputs else zero_loss

        # Match Trainer.training_step loss_is_scaled_for_ga semantics across transformers 4.x & 5.x
        if num_items_in_batch is not None and getattr(self, "model_accepts_loss_kwargs", False):
            denom = (
                num_items_in_batch.to(total_loss.device, dtype=total_loss.dtype)
                if isinstance(num_items_in_batch, torch.Tensor)
                else float(num_items_in_batch)
            )
            final_loss = total_loss / denom
        else:
            final_loss = total_loss / valid_tokens.to(total_loss.dtype).clamp(min=1.0)
        return (final_loss, {"loss": final_loss}) if return_outputs else final_loss


def _sequence_logps(logits: torch.Tensor, labels: torch.Tensor, average_log_prob: bool = True) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:].clone()
    loss_mask = shift_labels != -100
    shift_labels[~loss_mask] = 0
    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_token_logps = torch.gather(log_probs, dim=2, index=shift_labels.unsqueeze(2)).squeeze(2)
    token_sum = (per_token_logps * loss_mask).sum(dim=-1)
    if average_log_prob:
        counts = loss_mask.sum(dim=-1).clamp(min=1).to(token_sum.dtype)
        return token_sum / counts
    return token_sum


def _chunked_sequence_logps(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = _HEAD_CHUNK,
    average_log_prob: bool = True,
    active: Optional[int] = None,
) -> torch.Tensor:
    """Computes sequence logps in chunks over lm_head to avoid 150k-vocab logits OOM on long novels."""
    backbone, lm_head = _resolve_causal_backbone_and_head(model)
    if backbone is None or lm_head is None or input_ids.shape[1] <= chunk_size:
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        return _sequence_logps(out.logits, labels, average_log_prob=average_log_prob)

    if active is None or chunk_size != _HEAD_CHUNK:
        active = _active_chunks(labels.detach().cpu().tolist(), chunk_size)
    backbone_out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = backbone_out[0] if isinstance(backbone_out, tuple) else backbone_out.last_hidden_state
    shift_hidden = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]
    seq_len = shift_hidden.shape[1]
    head_dtype = lm_head.weight.dtype
    use_ckpt = model.training and torch.is_grad_enabled()

    def _chunk_logp(h_chunk: torch.Tensor, l_chunk: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_chunk.to(head_dtype)).float()
        mask_c = l_chunk != -100
        safe_lbl = l_chunk.masked_fill(~mask_c, 0)
        lp = F.log_softmax(logits_c, dim=-1)
        tok_lp = torch.gather(lp, dim=2, index=safe_lbl.unsqueeze(2)).squeeze(2)
        return (tok_lp * mask_c).sum(dim=-1)

    total_lp = torch.zeros(input_ids.shape[0], device=input_ids.device, dtype=torch.float32)
    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        l_chunk = shift_labels[:, start:end]
        if not (active & (1 << (start // chunk_size))):
            continue
        h_chunk = shift_hidden[:, start:end, :]
        if use_ckpt:
            part = grad_checkpoint(_chunk_logp, h_chunk, l_chunk, use_reentrant=False)
        else:
            part = _chunk_logp(h_chunk, l_chunk)
        total_lp = total_lp + part

    if average_log_prob:
        counts = (shift_labels != -100).sum(dim=-1).clamp(min=1).to(total_lp.dtype)
        return total_lp / counts
    return total_lp


def _cache_reference_margins(model, datasets, collator, should_stop, log):
    """Cache two initial-policy scores per pair as a single FP32 margin before the first update."""
    was_training = model.training
    model.eval()
    count = 0
    try:
        with torch.no_grad():
            for ds in datasets:
                if ds is None:
                    continue
                for idx in range(len(ds)):
                    if should_stop():
                        return False
                    batch = collator([ds[idx]])
                    scores = []
                    for side in ("chosen", "rejected"):
                        scores.append(_chunked_sequence_logps(
                            model, *[batch[side + "_" + k].to(model.device)
                                     for k in ("input_ids", "attention_mask", "labels")],
                            active=batch.get(side + "_chunks")
                        ))
                    chosen, rejected = torch.cat(scores).tolist()
                    margin = chosen - rejected
                    if not math.isfinite(margin):
                        raise ValueError("偏好参考分数异常，请检查权重和训练精度")
                    ds.set_margin(idx, margin)
                    count += 1
                    if count % 50 == 0:
                        log(f"[DPO] 已计算 {count} 对初始策略分差")
    finally:
        model.train(was_training)
    log(f"[DPO] 已冻结实际初始权重的参考分差，共 {count} 对。使用长度归一化 logp 和 chosen NLL。")
    return True


class DpoLoraTrainer(Trainer):
    """
    Length-normalized preference loss against the cached initial policy (including parent LoRA).
    Fixes transformers 4.46+/5.x gradient-accumulation scaling by disabling model_accepts_loss_kwargs,
    uses chunked length-normalized logps (safe for long Chinese novel paragraphs), and adds a light
    RPO/NLL anchor on chosen responses to prevent fluency collapse.
    """

    def __init__(self, *args, dpo_beta: float = 0.1, rpo_alpha: float = 0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.dpo_beta = float(dpo_beta)
        self.rpo_alpha = float(rpo_alpha)
        self._preference_deltas = []
        # Critical: Trainer must divide loss by gradient_accumulation_steps instead of assuming
        # compute_loss normalized over num_items_in_batch across the full accumulation window.
        self.model_accepts_loss_kwargs = False

    def evaluate(self, *args, **kwargs):
        self._preference_deltas.clear()
        metrics = super().evaluate(*args, **kwargs)
        gains = self._preference_deltas
        if gains:
            metrics["eval_preference_delta"] = sum(gains) / len(gains)
            metrics["eval_preference_improved"] = sum(x > 0 for x in gains) / len(gains)
            self.log({k: v for k, v in metrics.items() if k.startswith("eval_preference_")})
        return metrics

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        pi_chosen = _chunked_sequence_logps(
            model,
            inputs["chosen_input_ids"],
            inputs["chosen_attention_mask"],
            inputs["chosen_labels"],
            average_log_prob=True,
            active=inputs.get("chosen_chunks"),
        )
        pi_rejected = _chunked_sequence_logps(
            model,
            inputs["rejected_input_ids"],
            inputs["rejected_attention_mask"],
            inputs["rejected_labels"],
            average_log_prob=True,
            active=inputs.get("rejected_chunks"),
        )

        logits_diff = (pi_chosen - pi_rejected) - inputs["reference_margin"].to(pi_chosen.device)
        dpo_loss = -F.logsigmoid(self.dpo_beta * logits_diff).mean()
        # Light NLL anchor on chosen keeps literary fluency intact while pushing down rejected loops
        nll_loss = -pi_chosen.mean()
        loss = dpo_loss + self.rpo_alpha * nll_loss
        if not model.training:
            self._preference_deltas.extend(logits_diff.detach().float().cpu().reshape(-1).tolist())
        return (loss, {"loss": loss}) if return_outputs else loss


def _percentile(sorted_vals: List[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = int(round((len(sorted_vals) - 1) * q))
    idx = max(0, min(len(sorted_vals) - 1, idx))
    return sorted_vals[idx]


def _resolve_stop_token_ids(tokenizer) -> Tuple[Optional[int], List[int]]:
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    stop_ids: List[int] = []
    if isinstance(raw_eos, int):
        stop_ids.append(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        for x in raw_eos:
            if isinstance(x, int) and x not in stop_ids:
                stop_ids.append(x)
    primary_eos = stop_ids[0] if stop_ids else None

    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    for tok in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|endoftext|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok)
        except Exception:
            tid = None
        if isinstance(tid, int) and tid >= 0 and (not special_ids or tid in special_ids):
            if tid not in stop_ids:
                stop_ids.append(tid)
    return primary_eos, stop_ids


def _extract_closing_suffix(raw_ids: List[int], primary_eos: Optional[int], stop_ids: List[int]) -> List[int]:
    if stop_ids and raw_ids:
        tail_start = max(0, len(raw_ids) - 4)
        for idx in range(len(raw_ids) - 1, tail_start - 1, -1):
            if raw_ids[idx] in stop_ids:
                return list(raw_ids[idx:])
    return [primary_eos] if primary_eos is not None else []


def _snap_truncated_body(
    body_ids: List[int],
    min_keep_len: int,
    tokenizer,
    max_lookback_tokens: int = 128,
) -> List[int]:
    """
    Pulls a truncated sequence slightly back to a clean sentence/paragraph boundary
    (and avoids splitting multi-byte UTF-8 tokens) before re-attaching the EOS suffix.
    """
    if len(body_ids) <= min_keep_len:
        return list(body_ids)

    lookback_floor = max(min_keep_len, len(body_ids) - max_lookback_tokens)

    for pos in range(len(body_ids), lookback_floor, -1):
        ctx_start = max(0, pos - 6)
        piece = tokenizer.decode(body_ids[ctx_start:pos], skip_special_tokens=False)
        if not piece or piece.endswith("\ufffd"):
            continue
        stripped = piece.rstrip(" \t")
        if not stripped:
            continue
        if stripped.endswith("\n"):
            trim_pos = pos
            while trim_pos > lookback_floor:
                prev_tok = tokenizer.decode([body_ids[trim_pos - 1]], skip_special_tokens=False)
                if prev_tok and prev_tok.strip() == "":
                    trim_pos -= 1
                else:
                    break
            if trim_pos >= min_keep_len:
                return list(body_ids[:trim_pos])
            return list(body_ids[:pos])
        trimmed_quotes = stripped.rstrip("”’」』）)]\"'")
        if trimmed_quotes and trimmed_quotes[-1] in "。！？!?…":
            return list(body_ids[:pos])

    for pos in range(len(body_ids), max(min_keep_len, len(body_ids) - 4) - 1, -1):
        ctx_start = max(0, pos - 6)
        piece = tokenizer.decode(body_ids[ctx_start:pos], skip_special_tokens=False)
        if piece and not piece.endswith("\ufffd"):
            return list(body_ids[:pos])

    return list(body_ids)


def _fit_sequence_with_eos(
    raw_ids: List[int],
    cutoff_len: int,
    min_body_len: int,
    tokenizer,
    primary_eos: Optional[int],
    stop_ids: List[int],
    preserve_chat_suffix: bool = True,
) -> Tuple[List[int], bool, bool]:
    """
    Fits raw_ids within cutoff_len while ensuring the stop/EOS token (<|im_end|> / eos_token_id)
    is never silently chopped off by truncation.
    Returns (fitted_ids, was_truncated, eos_preserved).
    """
    closing_suffix = (
        _extract_closing_suffix(raw_ids, primary_eos, stop_ids)
        if preserve_chat_suffix
        else ([primary_eos] if primary_eos is not None else [])
    )

    if len(raw_ids) <= cutoff_len:
        has_stop = bool(stop_ids) and any(tid in stop_ids for tid in raw_ids[-4:])
        if not has_stop and closing_suffix:
            if len(raw_ids) + len(closing_suffix) <= cutoff_len:
                return list(raw_ids) + closing_suffix, False, True
            body_limit = cutoff_len - len(closing_suffix)
            if body_limit < min_body_len:
                return [], True, False
            assistant_span = max(0, body_limit - min_body_len)
            snap_floor = min_body_len + int(assistant_span * 0.75)
            body_ids = _snap_truncated_body(raw_ids[:body_limit], snap_floor, tokenizer)
            return body_ids + closing_suffix, True, True
        return list(raw_ids), False, has_stop

    body_limit = cutoff_len - len(closing_suffix)
    if body_limit < min_body_len:
        return [], True, False

    assistant_span = max(0, body_limit - min_body_len)
    snap_floor = min_body_len + int(assistant_span * 0.75)
    body_ids = _snap_truncated_body(raw_ids[:body_limit], snap_floor, tokenizer)
    return body_ids + closing_suffix, True, bool(closing_suffix)


def _align_prompt_prefix_len(prompt_ids: List[int], full_ids: List[int]) -> Tuple[int, bool]:
    """
    Ensures prompt_len matches the exact longest common token prefix of full_ids so BPE boundary
    merges or template differences never misalign loss masks by even 1 token.
    """
    max_cmp = min(len(prompt_ids), len(full_ids))
    lcp = 0
    while lcp < max_cmp and prompt_ids[lcp] == full_ids[lcp]:
        lcp += 1
    return lcp, (lcp != len(prompt_ids))


def _compute_io_4gram_overlap(user_text: str, assistant_text: str) -> Optional[float]:
    """Measures 4-gram verbatim overlap between user input (draft body) and assistant output."""
    if not user_text or not assistant_text:
        return None
    marker = "【待文风改写的剧情逻辑初稿】"
    body = user_text.split(marker, 1)[1] if marker in user_text else user_text
    strip_re = re.compile(r"[\s，。！？、；：“”‘’「」『』《》〈〉（）()【】\[\]—…·\-~`.,!?;:'\"<>\/\\|_+=@#$%^&*]+")
    a = strip_re.sub("", body)
    b = strip_re.sub("", assistant_text)
    if len(a) < 24 or len(b) < 24:
        return None
    orig_grams = {b[i : i + 4] for i in range(len(b) - 3)}
    total = len(a) - 3
    if total <= 0:
        return None
    hits = sum(1 for i in range(total) if a[i : i + 4] in orig_grams)
    return hits / total


def _log_dataset_stats(stats: Dict[str, Any], cutoff_len: int, log: Callable[[str], None]) -> None:
    for key in ("budget_verified", "dropped_incomplete", "dropped_pairs", "task_tokens"):
        if stats.get(key):
            log(f"[Dataset] {key}={stats[key]}")
    if stats.get("mode") == "cpt_packed":
        log(
            f"[Dataset] CPT Packing 统计 (cutoff_len={cutoff_len}): "
            f"原始文本 {stats['raw_docs']} 段 -> 打包 {stats['packed_blocks']} 块 "
            f"(共 {stats['total_tokens']:,} tokens，无单段截断)"
        )
        return

    raw_lengths: List[int] = stats.get("raw_lengths", [])
    total = int(stats.get("total_checked", len(raw_lengths)))
    trunc = int(stats.get("truncated_count", 0))
    eos_saved = int(stats.get("eos_preserved_on_trunc", 0))
    dropped = int(stats.get("dropped_prompt_too_long", 0))
    dropped_trunc = int(stats.get("dropped_severe_truncation", 0))
    prefix_realigned = int(stats.get("prefix_realigned_count", 0))
    think_auto_aligned = int(stats.get("think_template_auto_aligned", 0))
    trunc_pct = (100.0 * trunc / total) if total > 0 else 0.0

    if raw_lengths:
        sorted_lens = sorted(raw_lengths)
        min_l = sorted_lens[0]
        p50 = _percentile(sorted_lens, 0.50)
        p95 = _percentile(sorted_lens, 0.95)
        max_l = sorted_lens[-1]
        log(
            f"[Dataset] Token 长度统计 (cutoff_len={cutoff_len}): "
            f"共 {total} 条样本 | min={min_l}, p50={p50}, p95={p95}, max={max_l} | "
            f"轻微截断: {trunc}/{total} ({trunc_pct:.1f}%)"
        )

    if dropped_trunc > 0:
        log(
            f"[Dataset] 已丢弃 {dropped_trunc} 条正文被截断超过 15% 的超长样本（防止完整提示词配半截正文导致提前停笔或细纲失配）；"
            f"如需纳入请调高 cutoffLen 或缩短切片字数。"
        )

    if prefix_realigned > 0:
        log(f"[Dataset] 已自动校正 {prefix_realigned} 条样本的 Prompt-Assistant BPE 边界对齐。")

    if think_auto_aligned > 0:
        log(
            f"[Warning] 检测到 {think_auto_aligned} 条不含 <think> 思考链的正文样本开启了 qwen3Thinking=True；"
            f"已自动按非思考前缀对齐 loss mask，避免把空 <think></think> 训进权重。"
        )

    if trunc > 0:
        max_l = max(raw_lengths) if raw_lengths else cutoff_len
        eos_note = (
            f"已自动在句末安全截断并保留 {eos_saved} 条样本的 <|im_end|>/EOS 停止符"
            if eos_saved > 0
            else "部分样本因提示词本身超长而被跳过"
        )
        if trunc_pct >= 20.0:
            log(
                f"[Warning] 严重超长截断：{trunc}/{total} 条样本 ({trunc_pct:.1f}%) 超过 cutoffLen={cutoff_len}"
                f"（最长 {max_l} tokens）。{eos_note}，"
                f"但仍建议缩短单段切分字数或调高最大序列长度，以免丢失后半段正文对齐。"
            )
        else:
            log(
                f"[Warning] 检测到 {trunc}/{total} 条样本 ({trunc_pct:.1f}%) 超过 cutoffLen={cutoff_len}"
                f"（最长 {max_l} tokens），{eos_note}。"
            )

    if dropped > 0:
        log(
            f"[Warning] 已跳过 {dropped} 条因提示词本身超过 cutoffLen={cutoff_len} 而没有正文训练空间的样本。"
        )
    if int(stats.get("dropped_malformed_roles", 0)) > 0:
        log(
            f"[Warning] 已拦截 {stats['dropped_malformed_roles']} 条角色结构异常的 SFT 样本（末尾非 assistant 或缺少 user 轮，防止把提示词/角色标记训进标签）。"
        )
    if int(stats.get("dropped_prompt_copy_label", 0)) > 0:
        log(
            f"[Warning] 已拦截 {stats['dropped_prompt_copy_label']} 条答案等于输入或以完整题干开头的拷贝脏样本。"
        )
    if int(stats.get("dropped_duplicate_samples", 0)) > 0:
        log(f"[Dataset] 已自动去重 {stats['dropped_duplicate_samples']} 条重复样本（防止多文件合并导致回放泄漏进验证集）。")

    io_median = stats.get("io_4gram_overlap_median")
    io_p90 = stats.get("io_4gram_overlap_p90")
    if io_median is not None:
        log(
            f"[Dataset] 输入-输出 4-gram 重合率: median={io_median * 100:.1f}%, p90={(io_p90 or 0.0) * 100:.1f}% "
            f"(安全线 <35%)"
        )
        if io_median >= 0.38:
            log(
                f"[Warning] 严重数据隐患：输入与输出 4-gram 逐字重合中位数高达 {io_median * 100:.1f}%！"
                f"模型极易在 20 步内学成直接复读提示词（恒等拷贝）。请停止训练并用新版压缩去风格反推重新生成数据集。"
            )


def _split_train_val(encoded: _TokenRows, val_size: float, seed: int):
    """
    Uses contiguous tail split for validation BEFORE shuffling train_ds.
    Prevents sequential chunk leakage (adjacent novel chunks sharing context/names/tails)
    so eval_loss reliably reflects true generalization and overfitting.
    """
    val_ds = None
    train_items = array("Q", range(len(encoded)))
    if val_size > 0 and len(train_items) >= 5:
        n_val = max(1, int(round(len(train_items) * min(0.3, val_size))))
        if len(train_items) - n_val >= 2:
            val_ds = TokenizedCausalDataset(encoded, train_items[-n_val:])
            train_items = train_items[:-n_val]
    rng = random.Random(seed)
    rng.shuffle(train_items)
    return TokenizedCausalDataset(encoded, train_items), val_ds


def _build_causal_datasets(
    records: List[Dict[str, Any]],
    dataset_format: str,
    effective_mode: str,  # "sft" | "cpt"
    tokenizer,
    cutoff_len: int,
    packing: bool,
    qwen3_thinking: bool,
    val_size: float,
    seed: int,
) -> Tuple[TokenizedCausalDataset, Optional[TokenizedCausalDataset], Dict[str, Any]]:
    encoded = _TokenRows()
    primary_eos, stop_ids = _resolve_stop_token_ids(tokenizer)
    stats: Dict[str, Any] = {
        "mode": effective_mode,
        "total_checked": 0,
        "truncated_count": 0,
        "eos_preserved_on_trunc": 0,
        "dropped_prompt_too_long": 0,
        "dropped_severe_truncation": 0,
        "dropped_malformed_roles": 0,
        "dropped_prompt_copy_label": 0,
        "dropped_duplicate_samples": 0,
        "prefix_realigned_count": 0,
        "think_template_auto_aligned": 0,
        "raw_lengths": [],
        "primary_system_prompt": None,
        "io_4gram_overlap_median": None,
        "io_4gram_overlap_p90": None,
    }

    if effective_mode == "cpt":
        if packing:
            all_ids = array("i")
            raw_docs = 0
            total_tokens = 0

            def flush_block():
                nonlocal total_tokens
                total_tokens += len(all_ids)
                for i in range(0, len(all_ids), cutoff_len):
                    chunk = all_ids[i : i + cutoff_len]
                    if len(chunk) >= 16:
                        encoded.append(chunk)
                del all_ids[:]

            for rec in records:
                # An EOS does not block causal attention across a removed sentence.
                if rec.get("gapBefore"):
                    flush_block()
                txt = _extract_cpt_text(rec)
                if not txt:
                    continue
                ids = tokenizer.encode(txt, add_special_tokens=False)
                if ids:
                    raw_docs += 1
                    all_ids.extend(ids)
                    if primary_eos is not None:
                        all_ids.append(primary_eos)
            flush_block()
            stats = {
                "mode": "cpt_packed",
                "raw_docs": raw_docs,
                "packed_blocks": len(encoded),
                "total_tokens": total_tokens,
                "total_checked": raw_docs,
                "truncated_count": 0,
                "eos_preserved_on_trunc": 0,
                "dropped_prompt_too_long": 0,
                "raw_lengths": [],
            }
        else:
            for rec in records:
                txt = _extract_cpt_text(rec)
                if not txt:
                    continue
                raw_ids = tokenizer.encode(txt, truncation=False)
                if len(raw_ids) < 8:
                    continue
                stats["total_checked"] += 1
                stats["raw_lengths"].append(len(raw_ids))
                ids, was_trunc, eos_ok = _fit_sequence_with_eos(
                    raw_ids=raw_ids,
                    cutoff_len=cutoff_len,
                    min_body_len=8,
                    tokenizer=tokenizer,
                    primary_eos=primary_eos,
                    stop_ids=stop_ids,
                    preserve_chat_suffix=False,
                )
                if was_trunc:
                    stats["truncated_count"] += 1
                    if eos_ok:
                        stats["eos_preserved_on_trunc"] += 1
                if len(ids) >= 8:
                    encoded.append(ids)
    else:
        sys_prompt_counts: Dict[str, int] = {}
        io_overlaps: List[float] = []
        seen_sample_hashes: set = set()
        strip_re = re.compile(r"[\s，。！？、；：“”‘’「」『』《》〈〉（）()【】\[\]—…·\-~`.,!?;:'\"<>\/\\|_+=@#$%^&*]+")
        for rec in records:
            msgs = _extract_sft_messages(rec, dataset_format)
            if not msgs:
                continue
            # Strict SFT turn hygiene: final effective turn must be assistant AND must be preceded by at least one user turn
            if msgs[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in msgs[:-1]):
                stats["dropped_malformed_roles"] += 1
                continue
            last_asst_idx = len(msgs) - 1
            last_asst_content = msgs[last_asst_idx]["content"]
            last_user_content = next(
                (m["content"] for m in reversed(msgs[:last_asst_idx]) if m["role"] == "user"),
                "",
            )
            # Quarantine exact prompt-copy or full-prompt-prefix leakage labels
            clean_u = strip_re.sub("", last_user_content)
            clean_a = strip_re.sub("", last_asst_content)
            if clean_u and clean_a and (
                clean_a == clean_u or (len(clean_u) >= 24 and clean_a.startswith(clean_u))
            ):
                stats["dropped_prompt_copy_label"] += 1
                continue

            # Deduplicate exact normalized SFT pairs so merged datasets never leak duplicates into val_ds
            dedup_key = hashlib.sha1(f"{clean_u}\n===\n{clean_a}".encode("utf-8")).hexdigest()
            if dedup_key in seen_sample_hashes:
                stats["dropped_duplicate_samples"] += 1
                continue
            seen_sample_hashes.add(dedup_key)

            for m in msgs:
                if m["role"] == "system" and m["content"].strip():
                    sc = m["content"].strip()
                    sys_prompt_counts[sc] = sys_prompt_counts.get(sc, 0) + 1
                    break
            ov = _compute_io_4gram_overlap(last_user_content, last_asst_content)
            if ov is not None:
                io_overlaps.append(ov)
            sample_has_think = "</think>" in last_asst_content
            # Qwen3 chat_template always emits `<think>\n\n</think>\n\n` on the final assistant turn
            # when reasoning_content is empty. For non-CoT samples, always align prompt_text with
            # enable_thinking=False so empty `<think></think>` tags are masked (-100) rather than trained.
            effective_sample_thinking = bool(qwen3_thinking and sample_has_think)
            if qwen3_thinking and not sample_has_think:
                stats["think_template_auto_aligned"] += 1

            full_text = _apply_chat(
                tokenizer, msgs, add_generation_prompt=False, enable_thinking=effective_sample_thinking
            )
            prompt_msgs = msgs[:last_asst_idx]
            raw_ids = tokenizer.encode(full_text, add_special_tokens=False, truncation=False)
            if len(raw_ids) < 8:
                continue

            prompt_len = 0
            if prompt_msgs:
                prompt_text = _apply_chat(
                    tokenizer,
                    prompt_msgs,
                    add_generation_prompt=True,
                    enable_thinking=effective_sample_thinking,
                )
                prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
                prompt_len, shifted = _align_prompt_prefix_len(prompt_ids, raw_ids)
                if shifted:
                    stats["prefix_realigned_count"] += 1

            measured = rec.get("sftBudget")
            if measured:
                digest = hashlib.sha256(",".join(map(str, raw_ids)).encode()).hexdigest()
                if (not prompt_msgs or shifted or measured.get("tokenHash") != digest
                        or measured.get("promptTokens") != prompt_len or measured.get("tokens") != len(raw_ids)
                        or measured.get("thinking") != effective_sample_thinking):
                    raise ValueError("提炼与训练的模板、前缀或分词结果不同，请使用当前底座重新提炼")
                if len(raw_ids) > cutoff_len:
                    raise ValueError(f"完整提炼样本为 {len(raw_ids)} tokens，超过训练 cutoff_len={cutoff_len}。请重新提炼或提高上限，禁止截断正文")
                stats["budget_verified"] = stats.get("budget_verified", 0) + 1
            stats["total_checked"] += 1
            stats["raw_lengths"].append(len(raw_ids))

            orig_asst_tokens = max(1, len(raw_ids) - prompt_len)
            min_body_len = (prompt_len + 4) if prompt_msgs else 8
            full_ids, was_trunc, eos_ok = _fit_sequence_with_eos(
                raw_ids=raw_ids,
                cutoff_len=cutoff_len,
                min_body_len=min_body_len,
                tokenizer=tokenizer,
                primary_eos=primary_eos,
                stop_ids=stop_ids,
                preserve_chat_suffix=True,
            )
            if not full_ids or len(full_ids) < 8 or (prompt_msgs and prompt_len >= len(full_ids)):
                stats["dropped_prompt_too_long"] += 1
                continue
            # Check retained assistant token ratio AFTER sentence-boundary rollback (_snap_truncated_body)
            # so samples losing >15% of their target prose never teach premature EOS.
            kept_asst_tokens = max(0, len(full_ids) - prompt_len)
            if was_trunc and measured:
                raise ValueError("提炼样本缺少完整结束标记，已拒绝截断")
            if was_trunc and rec.get("edda"):
                stats["dropped_incomplete"] = stats.get("dropped_incomplete", 0) + 1
                continue
            if was_trunc and prompt_msgs and kept_asst_tokens < int(orig_asst_tokens * 0.85):
                stats["dropped_severe_truncation"] += 1
                continue
            if was_trunc:
                stats["truncated_count"] += 1
                if eos_ok and full_ids:
                    stats["eos_preserved_on_trunc"] += 1

            task = (rec.get("edda") or {}).get("task", "legacy")
            totals = stats.setdefault("task_tokens", {})
            totals[task] = totals.get(task, 0) + len(full_ids) - prompt_len
            encoded.append(full_ids, prompt_len if prompt_msgs else 0)

        if sys_prompt_counts:
            stats["primary_system_prompt"] = max(sys_prompt_counts.items(), key=lambda kv: kv[1])[0]
        if io_overlaps:
            io_overlaps.sort()
            stats["io_4gram_overlap_median"] = io_overlaps[len(io_overlaps) // 2]
            stats["io_4gram_overlap_p90"] = io_overlaps[min(len(io_overlaps) - 1, int(round((len(io_overlaps) - 1) * 0.9)))]

    if not encoded:
        raise ValueError("数据集中没有解析出可训练的样本，请检查格式或调高最大序列长度。")

    train_ds, val_ds = _split_train_val(encoded, val_size, seed)
    return train_ds, val_ds, stats


def _build_dpo_datasets(
    records: List[Dict[str, Any]],
    tokenizer,
    cutoff_len: int,
    qwen3_thinking: bool,
    val_size: float,
    seed: int,
) -> Tuple[TokenizedCausalDataset, Optional[TokenizedCausalDataset], Dict[str, Any]]:
    encoded = _TokenRows(paired=True)
    primary_eos, stop_ids = _resolve_stop_token_ids(tokenizer)
    stats: Dict[str, Any] = {
        "mode": "dpo",
        "total_checked": 0,
        "truncated_count": 0,
        "eos_preserved_on_trunc": 0,
        "dropped_prompt_too_long": 0,
        "raw_lengths": [],
    }
    for rec in records:
        extracted = _extract_dpo_sample(rec)
        if not extracted:
            continue
        sys_txt, prompt, chosen, rejected = extracted
        base_msgs: List[Dict[str, str]] = []
        if sys_txt:
            base_msgs.append({"role": "system", "content": sys_txt})
        base_msgs.append({"role": "user", "content": prompt})

        prompt_text = _apply_chat(tokenizer, base_msgs, add_generation_prompt=True, enable_thinking=qwen3_thinking)
        prompt_len = len(tokenizer.encode(prompt_text, add_special_tokens=False))

        c_text = _apply_chat(
            tokenizer,
            base_msgs + [{"role": "assistant", "content": chosen}],
            add_generation_prompt=False,
            enable_thinking=qwen3_thinking,
        )
        r_text = _apply_chat(
            tokenizer,
            base_msgs + [{"role": "assistant", "content": rejected}],
            add_generation_prompt=False,
            enable_thinking=qwen3_thinking,
        )

        c_raw_ids = tokenizer.encode(c_text, add_special_tokens=False, truncation=False)
        r_raw_ids = tokenizer.encode(r_text, add_special_tokens=False, truncation=False)
        if len(c_raw_ids) < 8 or len(r_raw_ids) < 8:
            continue

        stats["total_checked"] += 1
        stats["raw_lengths"].append(max(len(c_raw_ids), len(r_raw_ids)))

        c_ids, c_trunc, _ = _fit_sequence_with_eos(
            raw_ids=c_raw_ids,
            cutoff_len=cutoff_len,
            min_body_len=prompt_len + 4,
            tokenizer=tokenizer,
            primary_eos=primary_eos,
            stop_ids=stop_ids,
            preserve_chat_suffix=True,
        )
        r_ids, r_trunc, _ = _fit_sequence_with_eos(
            raw_ids=r_raw_ids,
            cutoff_len=cutoff_len,
            min_body_len=prompt_len + 4,
            tokenizer=tokenizer,
            primary_eos=primary_eos,
            stop_ids=stop_ids,
            preserve_chat_suffix=True,
        )
        if c_trunc or r_trunc or c_ids == r_ids:
            # A pair may differ only in its ending. Never train on a clipped preference.
            stats["dropped_pairs"] = stats.get("dropped_pairs", 0) + 1
            continue

        if not c_ids or not r_ids or len(c_ids) < 8 or len(r_ids) < 8 or prompt_len >= min(len(c_ids), len(r_ids)) - 2:
            stats["dropped_prompt_too_long"] += 1
            continue

        encoded.append(c_ids, prompt_len, r_ids)

    if not encoded:
        raise ValueError("数据集中没有解析出有效的 DPO 偏好对（需要 prompt / chosen / rejected 且不超过截断长度）。")

    train_ds, val_ds = _split_train_val(encoded, val_size, seed)
    return train_ds, val_ds, stats


DEFAULT_CREATIVE_PROBE_SYSTEM = (
    "你是一位中文小说作家，请根据要求直接创作连贯的小说正文片段，不要写标题、开场白或说明，严禁复述提示词。"
)

_SCHEME_A_SYSTEM_MARKERS = (
    "压缩剧情逻辑草稿",
    "待文风改写的剧情逻辑初稿",
    "不要照抄草稿原句",
    "不要先概述或复述草稿",
    "写到本场终点即停",
    "改写铁律",
    "100% 忠实保留草稿",
    "忠实保留草稿",
    "绝不增删关键剧情",
    "禁止增删",
    "文风精修作家",
)

_SCHEME_A_PROMPT_MARKERS = (
    "【待文风改写的剧情逻辑初稿】",
    "【剧情逻辑初稿】",
    "【待改写初稿】",
    "【待改写草稿】",
    "压缩剧情逻辑草稿",
)

_SCHEME_B_SYSTEM_MARKERS = (
    "【本章路线目标与禁区】",
    "【前序事件账本】",
    "【角色状态卡】",
    "【伏笔状态机】",
)

_SCHEME_B_PROMPT_MARKERS = (
    "【本场剧情细纲与指令】",
    "【剧情细纲】",
)


def _extract_style_tag_from_system(system_text: str) -> str:
    m = re.search(r"^\s*目标文风\s*[:：]\s*(.+?)\s*$", str(system_text or ""), flags=re.MULTILINE)
    return m.group(1).strip() if m else ""


def _resolve_probe_system_prompt(
    sample_prompt: str, dataset_system_prompt: Optional[str]
) -> Tuple[str, str]:
    """
    Prevents probe-protocol mismatch: Scheme A rewrite system prompts ("100% 忠实保留草稿、绝不增删剧情")
    must ONLY be attached when `sample_prompt` itself is a Scheme A rewrite prompt containing a plot draft.
    Free-form creative probes receive a clean general novel-writing system prompt (preserving `目标文风` if present).
    """
    ds_sys = (dataset_system_prompt or "").strip()
    prompt_txt = (sample_prompt or "").strip()
    if not ds_sys:
        return DEFAULT_CREATIVE_PROBE_SYSTEM, "default_creative"

    is_scheme_a_sys = any(marker in ds_sys for marker in _SCHEME_A_SYSTEM_MARKERS)
    is_scheme_a_prompt = any(marker in prompt_txt for marker in _SCHEME_A_PROMPT_MARKERS)
    if is_scheme_a_sys:
        if is_scheme_a_prompt:
            return ds_sys, "scheme_a_rewrite"
        style_tag = _extract_style_tag_from_system(ds_sys)
        free_sys = (
            f"{DEFAULT_CREATIVE_PROBE_SYSTEM}\n\n目标文风：{style_tag}"
            if style_tag
            else DEFAULT_CREATIVE_PROBE_SYSTEM
        )
        return free_sys, "free_creative_override"

    is_scheme_b_sys = any(marker in ds_sys for marker in _SCHEME_B_SYSTEM_MARKERS)
    is_scheme_b_prompt = any(marker in prompt_txt for marker in _SCHEME_B_PROMPT_MARKERS)
    if is_scheme_b_sys and not is_scheme_b_prompt:
        style_tag = _extract_style_tag_from_system(ds_sys)
        free_sys = (
            f"{DEFAULT_CREATIVE_PROBE_SYSTEM}\n\n目标文风：{style_tag}"
            if style_tag
            else DEFAULT_CREATIVE_PROBE_SYSTEM
        )
        return free_sys, "free_creative_override"

    return ds_sys, "dataset_system"


def _measure_probe_copy_metrics(prompt_text: str, output_text: str) -> Dict[str, Any]:
    """
    Computes leading-prefix verbatim overlap and longest contiguous substring match anywhere
    between the probe prompt/draft body and generated output (catches both start & mid-body copying).
    """
    body = str(prompt_text or "")
    for marker in _SCHEME_A_PROMPT_MARKERS:
        if marker in body:
            body = body.split(marker, 1)[1]
            break
    strip_re = re.compile(r"[\s，。！？、；：“”‘’「」『』《》〈〉（）()【】\[\]—…·\-~`.,!?;:'\"<>\/\\|_+=@#$%^&*]+")
    p = strip_re.sub("", body)
    y = strip_re.sub("", str(output_text or ""))
    if not p or not y:
        return {
            "draftLen": len(p),
            "outputLen": len(y),
            "prefixOverlap": 0,
            "longestOverlap": 0,
            "copyRatio": 0.0,
            "copyAlert": False,
        }
    prefix = 0
    lim = min(len(p), len(y))
    while prefix < lim and p[prefix] == y[prefix]:
        prefix += 1
    longest = difflib.SequenceMatcher(None, p, y, autojunk=False).find_longest_match(0, len(p), 0, len(y)).size
    copy_ratio = round(longest / max(1, len(p)), 3)
    copy_alert = bool(
        prefix >= 32
        or longest >= 48
        or (len(p) >= 40 and copy_ratio >= 0.55)
    )
    return {
        "draftLen": len(p),
        "outputLen": len(y),
        "prefixOverlap": prefix,
        "longestOverlap": longest,
        "copyRatio": copy_ratio,
        "copyAlert": copy_alert,
    }


def _budget_probe_user_prompt(tokenizer, system_text: str, user_text: str, max_prompt_tokens: int = 2048) -> str:
    """
    Trims user_text from the middle BEFORE rendering the chat template so right-truncation
    can never chop off the assistant header (`<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`).
    """
    rendered = _apply_chat(
        tokenizer,
        [{"role": "system", "content": system_text}, {"role": "user", "content": user_text}],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not callable(getattr(tokenizer, "encode", None)):
        return rendered
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if len(ids) <= max_prompt_tokens:
        return rendered

    overhead_rendered = _apply_chat(
        tokenizer,
        [{"role": "system", "content": system_text}, {"role": "user", "content": ""}],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    overhead_len = len(tokenizer.encode(overhead_rendered, add_special_tokens=False))
    user_budget = max(64, max_prompt_tokens - overhead_len - 8)
    user_ids = tokenizer.encode(user_text, add_special_tokens=False)
    if len(user_ids) > user_budget:
        head_keep = int(user_budget * 0.4)
        tail_keep = max(16, user_budget - head_keep)
        trimmed_ids = user_ids[:head_keep] + user_ids[-tail_keep:]
        user_text = tokenizer.decode(trimmed_ids, skip_special_tokens=True)
    return _apply_chat(
        tokenizer,
        [{"role": "system", "content": system_text}, {"role": "user", "content": user_text}],
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _probe_loop(text):
    """Require a run, not a single repeated expression or an isolated quoted term."""
    last, end, run = "", 0, 0
    for match in re.finditer(r'[“「"]([^”」"\n]{1,100})[”」"]', text):
        value = re.sub(r"\W", "", match[1])
        run = run + 1 if value and value == last and len(re.sub(r"\W", "", text[end:match.start()])) <= 12 else 1
        if run >= 4:
            return "相同引语连续重复"
        last, end = value, match.end()
    last, run = "", 0
    for line in re.split(r'[。！？!?；;\n]+', text):
        words = re.sub(r"\W", "", line)
        if words:
            start = words[:6] if len(words) >= 10 else ""
            run = run + 1 if start and start == last else 1
            if run >= 5:
                return "相同句式连续重复"
            last = start
    clean = re.sub(r"\W", "", text)
    # Windows at stride 8 catch any two non-overlapping passages of >= 72 characters.
    for i in range(0, len(clean)-127, 8):
        if clean.find(clean[i:i+64], i+64) >= 0:
            return "长段重复"
    return ""


class EddaTrainerCallback(TrainerCallback):
    def __init__(
        self,
        run_id: str,
        emit: Callable[[Dict[str, Any]], None],
        stop_event: threading.Event,
        tokenizer,
        sample_prompt: str,
        sample_steps: int,
        method_label: str,
        sample_system_prompt: Optional[str] = None,
        discard_event: Optional[threading.Event] = None,
        probe: Optional[Dict[str, Any]] = None,
    ):
        self.run_id = run_id
        self.emit = emit
        self.stop_event = stop_event
        self.discard_event = discard_event
        self.tokenizer = tokenizer
        self.sample_prompt = sample_prompt.strip()
        self.sample_steps = int(sample_steps or 0)
        self.method_label = method_label
        self.paired_probe = False
        self.probe_seed = 42
        self.suite = (probe or {}).get("suite")
        self.last_suite_step = None
        self.snapshot_dir = None
        self.snapshot_interval = 0
        self.fixed_seed = False
        self.sample_max_tokens = 640
        if probe and probe["mode"] == "rewrite":
            # Controller freezes the exact WriteView request. Never vote over replay prompts.
            system, user = probe["messages"]
            if system["role"] != "system" or user["role"] != "user":
                raise ValueError("改写试写需要完整的 system 和 user 消息")
            self.sample_system_prompt = system["content"]
            self.sample_prompt = user["content"]
            self.sample_protocol_mode = "scheme_a_rewrite"
            self.sample_max_tokens = int(probe["maxTokens"])
        elif probe and probe["mode"] == "creative":
            self.sample_system_prompt = DEFAULT_CREATIVE_PROBE_SYSTEM
            self.sample_protocol_mode = "free_creative_override"
        elif method_label in ("sft_lora", "full_ft") and any(
            marker in self.sample_prompt for marker in _SCHEME_A_PROMPT_MARKERS
        ):
            # Legacy jobs cannot reconstruct the current TS template locally.
            self.sample_prompt = ""
            self.sample_system_prompt = ""
            self.sample_protocol_mode = "missing_rewrite_template"
            self._log("[Sample] 缺少写作页的改写模板，已跳过试写。请使用新版控制端重新保存任务。")
        else:
            self.sample_system_prompt, self.sample_protocol_mode = _resolve_probe_system_prompt(
                self.sample_prompt, sample_system_prompt
            )
        self.started_at = time.time()
        self.last_loss: Optional[float] = None
        self.stopped_by_user = False

    def _is_discarding(self) -> bool:
        return bool(self.discard_event is not None and self.discard_event.is_set())

    def _log(self, line: str) -> None:
        self.emit({"type": "train_log", "runId": self.run_id, "line": line})

    def on_train_begin(self, args, state, control, **kwargs):
        self.started_at = time.time()
        total_steps = int(state.max_steps or 0)
        self.emit({"type": "train_started", "runId": self.run_id, "totalSteps": total_steps})
        warmup_note = ""
        if total_steps > 0 and hasattr(args, "get_warmup_steps"):
            try:
                actual_warmup = int(args.get_warmup_steps(total_steps))
                warmup_note = f", warmup_steps={actual_warmup}"
            except Exception:
                pass
        self._log(
            f"[Train] Started {self.method_label} training ({total_steps} total optimizer steps{warmup_note})."
        )
        if self.sample_prompt and self.sample_steps > 0:
            self._log(f"[Sample] Probe protocol active: {self.sample_protocol_mode} (every {self.sample_steps} steps).")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        step = int(state.global_step or 0)
        total = int(state.max_steps or 0)
        train_loss = logs.get("loss")
        eval_loss = logs.get("eval_loss")
        if "eval_preference_delta" in logs:
            self._log(f"[DPO] 验证集较训练前的平均偏好分差变化 {logs['eval_preference_delta']:+.6f}，改善比例 {logs['eval_preference_improved']:.1%}")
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

    def on_substep_end(self, args, state, control, **kwargs):
        if self._is_discarding():
            self.stopped_by_user = True
            control.should_training_stop = True
            control.should_evaluate = False
            control.should_save = False
        return control

    def on_evaluate(self, args, state, control, **kwargs):
        if self.stop_event.is_set() or self._is_discarding():
            self.stopped_by_user = True
            control.should_training_stop = True
            control.should_save = False
        return control

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self.stop_event.is_set() or self._is_discarding():
            self.stopped_by_user = True
            control.should_training_stop = True
            control.should_evaluate = False
            control.should_save = False
            if self._is_discarding():
                self._log(
                    f"[Train] Force-discard stop requested at step {state.global_step}; aborting without saving weights..."
                )
            else:
                self._log(f"[Train] Stop requested at step {state.global_step}; saving weights...")
            return control

        step = int(state.global_step or 0)
        if (model is not None and self.snapshot_dir and self.snapshot_interval and step > 0
                and step % self.snapshot_interval == 0 and getattr(state, "is_world_process_zero", True)):
            import shutil
            dest = self.snapshot_dir / f"step-{step}"
            dest.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(dest), safe_serialization=True)
            self._log(f"[Save] 阶段 LoRA step={step} 保存到 {dest}")
            checkpoints = sorted((v for v in self.snapshot_dir.glob("step-*") if v.name[5:].isdigit()),
                                 key=lambda v: int(v.name[5:]))
            for old in checkpoints[:-3]:
                shutil.rmtree(old)
        if (
            self.sample_prompt
            and self.sample_steps > 0
            and step > 0
            and step % self.sample_steps == 0
            and model is not None
        ):
            main = self._generate_sample(model, step)
            stride = int((self.suite or {}).get("interval", 0))
            if stride > 0 and step % (self.sample_steps * stride) == 0:
                self.run_suite(model, step, main_sampled=main is not None)
        return control

    def _generate_sample(self, model, step: int, tag: str = "") -> Optional[Dict[str, Any]]:
        result = self._sample_once(model, step, tag, False)
        if self.paired_probe and result is not None:
            self._sample_once(model, step, tag, True)
        return result

    def run_suite(self, model, step, main_sampled):
        if not self.suite or self.sample_protocol_mode != "scheme_a_rewrite":
            return
        if self.last_suite_step == step:
            return
        saved = (self.sample_system_prompt, self.sample_prompt, self.sample_max_tokens, self.probe_seed)
        try:
            self.fixed_seed = True
            for case in [None, *self.suite["cases"]]:
                if case:
                    system, user = case["messages"]
                    self.sample_system_prompt, self.sample_prompt = system["content"], user["content"]
                    self.sample_max_tokens = int(case["maxTokens"])
                for seed in self.suite["seeds"]:
                    if not case and main_sampled and self.paired_probe and seed == saved[3]:
                        continue
                    if self.stop_event.is_set() or self._is_discarding():
                        return
                    self.probe_seed = seed
                    title = case["name"] if case else "主试写"
                    self._sample_once(model, step, f"{title} · 种子 {seed}", True)
            self.last_suite_step = step
        finally:
            self.fixed_seed = False
            self.sample_system_prompt, self.sample_prompt, self.sample_max_tokens, self.probe_seed = saved

    def _sample_once(self, model, step, tag, production):
        if self.stop_event.is_set() or self._is_discarding():
            self._log(f"[Sample] Skipped probe generation at step {step} because stop was requested.")
            return None
        variant = ("写作参数" if production else "原始采样") + (f" · {tag}" if tag else "")
        label_suffix = f" ({variant})"
        scales = []
        self._log(f"[Sample] Generating probe novel excerpt at step {step}{label_suffix}...")
        was_training = model.training
        prev_cache = getattr(model.config, "use_cache", False)
        # Isolate RNG state so enabling/disabling probes never alters training randomness/gradients
        py_rng_state = random.getstate()
        torch_cpu_state = torch.get_rng_state() if callable(getattr(torch, "get_rng_state", None)) else None
        torch_cuda_states = (
            torch.cuda.get_rng_state_all()
            if (
                hasattr(torch, "cuda")
                and callable(getattr(torch.cuda, "is_available", None))
                and callable(getattr(torch.cuda, "get_rng_state_all", None))
                and torch.cuda.is_available()
            )
            else None
        )
        try:
            model.eval()
            model.config.use_cache = True
            if self.sample_protocol_mode == "scheme_a_rewrite":
                messages = [{"role": "system", "content": self.sample_system_prompt},
                            {"role": "user", "content": self.sample_prompt}]
                prompt_text = _apply_chat(self.tokenizer, messages, add_generation_prompt=True, enable_thinking=False)
                inputs = self.tokenizer([prompt_text], return_tensors="pt", truncation=False, add_special_tokens=False)
                if inputs["input_ids"].shape[1] > 2048:
                    self._log("[Sample] 改写试写输入超过 2048 tokens，已跳过。请只填写一个写作分段。")
                    return None
            else:
                prompt_text = _budget_probe_user_prompt(
                    self.tokenizer, self.sample_system_prompt, self.sample_prompt, max_prompt_tokens=2048
                )
                inputs = self.tokenizer([prompt_text], return_tensors="pt", truncation=False)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            max_new = self.sample_max_tokens
            loop = ""
            prefix_length = inputs["input_ids"].shape[1]
            tokenizer = self.tokenizer
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new,
                "do_sample": True,
                "temperature": 0.78,
                "top_p": 0.9,
                "top_k": 0,
                "pad_token_id": self.tokenizer.eos_token_id,
            }
            try:
                from transformers import StoppingCriteria, StoppingCriteriaList

                stop_ev = self.stop_event
                disc_ev = self.discard_event

                class _ProbeStopCriteria(StoppingCriteria):
                    def __call__(self, input_ids, scores, **kwargs) -> bool:
                        nonlocal loop
                        n = input_ids.shape[1] - prefix_length if input_ids is not None else 0
                        if n >= 32 and n % 16 == 0:
                            loop = _probe_loop(tokenizer.decode(input_ids[0, prefix_length:], skip_special_tokens=True))
                        return bool(loop or stop_ev.is_set() or (disc_ev is not None and disc_ev.is_set()))

                gen_kwargs["stopping_criteria"] = StoppingCriteriaList([_ProbeStopCriteria()])
            except Exception:
                pass
            if self.paired_probe or self.fixed_seed:
                torch.manual_seed(self.probe_seed)
            if production:
                from inference_engine import EddaInferenceEngine, CreativeDecodingProcessor
                from transformers import LogitsProcessorList
                engine = EddaInferenceEngine()
                engine.tokenizer = self.tokenizer
                gen_kwargs["logits_processor"] = LogitsProcessorList([CreativeDecodingProcessor(
                    inputs["input_ids"].shape[1], 0.15, 1.0, 0.8, 0.06,
                    engine._collect_presence_exempt_ids(), engine._collect_hard_exempt_ids(),
                    engine._collect_dry_breaker_ids(),
                )])
                for mod in model.modules():
                    sc = getattr(mod, "scaling", None)
                    if isinstance(sc, dict) and "default" in sc:
                        scales.append((sc, sc["default"]))
                        sc["default"] = sc["default"] * 0.65
            with torch.inference_mode():
                out_ids = model.generate(**inputs, **gen_kwargs)
            if self.stop_event.is_set() or self._is_discarding():
                self._log(f"[Sample] Aborted probe generation at step {step} due to stop request.")
                return None
            gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
            finish_reason = "length" if len(gen_ids) >= max_new else "stop"
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            if loop:
                variant += " · 循环中止"
                finish_reason = "loop"
                self._log(f"[Sample][WARN] {loop}，已停止本次试写，训练继续")
            elif finish_reason == "length":
                variant += " · 长度上限"
            copy_metrics = _measure_probe_copy_metrics(self.sample_prompt, text)
            self.emit(
                {
                    "type": "train_sample",
                    "variant": variant,
                    "runId": self.run_id,
                    "step": step,
                    "prompt": self.sample_prompt,
                    "output": text,
                }
            )
            self._log(
                f"[Sample][Gate] step={step}{label_suffix} | protocol={self.sample_protocol_mode} | "
                f"chars={len(text)} | finish={finish_reason} | "
                f"prefix_copy={copy_metrics['prefixOverlap']} | longest_copy={copy_metrics['longestOverlap']} "
                f"({copy_metrics['copyRatio'] * 100:.1f}%)"
            )
            if copy_metrics["copyAlert"]:
                self._log(
                    f"[Sample][WARN] step={step}{label_suffix} 触发拷贝退化告警："
                    f"开头连续重合 {copy_metrics['prefixOverlap']} 字，最长连续重合 {copy_metrics['longestOverlap']} 字！"
                    f"仅凭 eval_loss 下降不能说明该权重可用，请对比更早步数检查点或降低 LoRA 强度复测。"
                )
            return copy_metrics
        except Exception as exc:
            self._log(f"[Sample] Probe generation skipped due to error: {exc}")
            return None
        finally:
            for sc, scale in scales:
                sc["default"] = scale
            random.setstate(py_rng_state)
            if torch_cpu_state is not None:
                try:
                    torch.set_rng_state(torch_cpu_state)
                except Exception:
                    pass
            if torch_cuda_states is not None:
                try:
                    torch.cuda.set_rng_state_all(torch_cuda_states)
                except Exception:
                    pass
            model.config.use_cache = prev_cache
            if was_training:
                model.train()


def _estimate_total_optimizer_steps(
    max_steps: int,
    epochs: float,
    train_dataset_size: Optional[int],
    batch_size: int,
    grad_accum: int,
) -> Optional[int]:
    if max_steps > 0:
        return int(max_steps)
    if train_dataset_size is not None and train_dataset_size > 0:
        steps_per_epoch = max(1, math.ceil(train_dataset_size / max(1, batch_size * grad_accum)))
        return max(1, int(math.ceil(steps_per_epoch * max(0.1, epochs))))
    return None


def _compute_int_warmup_steps(est_total_steps: Optional[int], warmup_ratio: float) -> int:
    if warmup_ratio <= 0 or not est_total_steps or est_total_steps <= 1:
        return 0
    return max(1, min(est_total_steps - 1, int(math.ceil(est_total_steps * warmup_ratio))))


def _build_training_args(
    work_dir: Path,
    config: Dict[str, Any],
    use_bf16: bool,
    use_fp16: bool,
    has_val: bool,
    is_full_ft: bool = False,
    is_sft: bool = True,
    is_dpo: bool = False,
    default_lr: float = 2e-5,
    train_dataset_size: Optional[int] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[TrainingArguments, bool]:
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    epochs = float(config.get("epochs", 2))
    max_steps = int(config.get("maxSteps", -1))
    batch_size = max(1, int(config.get("batchSize", 1)))
    grad_accum = max(1, int(config.get("gradAccum", 8)))
    lr = float(config.get("learningRate", default_lr))
    scheduler = str(config.get("lrScheduler", "cosine"))
    raw_warmup = config.get("warmupRatio")
    if raw_warmup is None or (isinstance(raw_warmup, str) and not raw_warmup.strip()):
        warmup_ratio = 0.05
    else:
        warmup_ratio = max(0.0, min(0.5, float(raw_warmup)))
    weight_decay = float(config.get("weightDecay", 0.01))
    optim = str(config.get("optim", "paged_adamw_8bit"))
    seed = int(config.get("seed", 42))
    grad_ckpt = bool(config.get("gradientCheckpoint", True))
    eval_steps = max(1, int(config.get("evalSteps", 20)))
    logging_steps = max(1, int(config.get("loggingSteps", 1)))
    neftune_alpha = float(config.get("neftuneNoiseAlpha", 5.0 if is_sft else 0.0) or 0.0)
    want_best_ckpt = bool(config.get("loadBestModelAtEnd", not is_full_ft)) and has_val and not is_full_ft
    est_total_steps = _estimate_total_optimizer_steps(
        max_steps=max_steps,
        epochs=epochs,
        train_dataset_size=train_dataset_size,
        batch_size=batch_size,
        grad_accum=grad_accum,
    )

    ta_kwargs: Dict[str, Any] = {
        "output_dir": str(work_dir),
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "lr_scheduler_type": scheduler,
        "weight_decay": weight_decay,
        "optim": optim,
        "logging_steps": logging_steps,
        "save_strategy": "steps" if want_best_ckpt else "no",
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

    if has_val:
        eval_key = "eval_strategy" if "eval_strategy" in ta_sig else "evaluation_strategy"
        ta_kwargs[eval_key] = "steps"
        ta_kwargs["eval_steps"] = eval_steps
        ta_kwargs["per_device_eval_batch_size"] = 1
        ta_kwargs["prediction_loss_only"] = True

    if want_best_ckpt:
        ta_kwargs["save_steps"] = eval_steps
        ta_kwargs["save_total_limit"] = 2
        ta_kwargs["load_best_model_at_end"] = True
        ta_kwargs["metric_for_best_model"] = "eval_loss"
        ta_kwargs["greater_is_better"] = False

    if neftune_alpha > 0 and "neftune_noise_alpha" in ta_sig:
        ta_kwargs["neftune_noise_alpha"] = neftune_alpha

    if is_dpo and "label_names" in ta_sig:
        ta_kwargs["label_names"] = ["chosen_labels", "rejected_labels"]

    if "gradient_checkpointing_kwargs" in ta_sig and grad_ckpt:
        ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    # Warmup compatibility across transformers 4.x (`warmup_ratio`), transitional 5.0/5.1
    # (deprecated/no-op `warmup_ratio`), and transformers 5.x (`warmup_steps` float ratio < 1.0 or int steps).
    warmup_mode = "disabled"
    ta: Optional[TrainingArguments] = None
    probe_total = est_total_steps if (est_total_steps and est_total_steps > 1) else 100

    if warmup_ratio <= 0:
        if "warmup_ratio" in ta_sig:
            ta_kwargs["warmup_ratio"] = 0.0
        if "warmup_steps" in ta_sig:
            ta_kwargs["warmup_steps"] = 0
        warmup_mode = "disabled"
        filtered = {k: v for k, v in ta_kwargs.items() if k in ta_sig}
        ta = TrainingArguments(**filtered)
    else:
        if "warmup_ratio" in ta_sig:
            try:
                ratio_kwargs = dict(ta_kwargs)
                ratio_kwargs["warmup_ratio"] = warmup_ratio
                filtered = {k: v for k, v in ratio_kwargs.items() if k in ta_sig}
                candidate_ta = TrainingArguments(**filtered)
                if hasattr(candidate_ta, "get_warmup_steps"):
                    probe_steps = int(candidate_ta.get_warmup_steps(probe_total))
                else:
                    probe_steps = _compute_int_warmup_steps(probe_total, warmup_ratio)
                if probe_steps > 0:
                    ta = candidate_ta
                    warmup_mode = "warmup_ratio"
            except (TypeError, ValueError):
                ta = None

        if ta is None and "warmup_steps" in ta_sig:
            # Prefer transformers 5.x native float ratio in [0, 1); verify it produces >0 warmup steps,
            # otherwise fall back to explicit integer warmup steps computed from estimated total steps.
            try:
                float_kwargs = dict(ta_kwargs)
                float_kwargs["warmup_steps"] = float(warmup_ratio)
                filtered = {k: v for k, v in float_kwargs.items() if k in ta_sig}
                candidate_ta = TrainingArguments(**filtered)
                if hasattr(candidate_ta, "get_warmup_steps"):
                    probe_steps = int(candidate_ta.get_warmup_steps(probe_total))
                else:
                    ws_val = getattr(candidate_ta, "warmup_steps", 0)
                    probe_steps = (
                        int(math.ceil(probe_total * ws_val))
                        if (isinstance(ws_val, float) and 0 < ws_val < 1)
                        else int(ws_val or 0)
                    )
                if probe_steps > 0:
                    ta = candidate_ta
                    warmup_mode = "warmup_steps_ratio"
            except (TypeError, ValueError):
                ta = None

            if ta is None:
                int_steps = _compute_int_warmup_steps(est_total_steps, warmup_ratio)
                ta_kwargs["warmup_steps"] = int_steps
                warmup_mode = "warmup_steps_int"
                filtered = {k: v for k, v in ta_kwargs.items() if k in ta_sig}
                ta = TrainingArguments(**filtered)

        if ta is None:
            filtered = {k: v for k, v in ta_kwargs.items() if k in ta_sig}
            ta = TrainingArguments(**filtered)

    if log_fn is not None:
        eff_steps = 0
        if est_total_steps and est_total_steps > 0:
            if hasattr(ta, "get_warmup_steps"):
                try:
                    eff_steps = int(ta.get_warmup_steps(est_total_steps))
                except Exception:
                    eff_steps = _compute_int_warmup_steps(est_total_steps, warmup_ratio)
            else:
                eff_steps = _compute_int_warmup_steps(est_total_steps, warmup_ratio)
        eff_batch = batch_size * grad_accum
        log_fn(
            f"[Warmup] mode={warmup_mode} | ratio={warmup_ratio:.3f} | "
            f"effective_warmup_steps={eff_steps}"
            + (f" / ~{est_total_steps} est_steps" if est_total_steps else "")
            + f" | lr={lr:.2e} | effective_batch={eff_batch} ({batch_size}x{grad_accum})"
        )

    return ta, want_best_ckpt


def _work_partitions(records, plan):
    if not plan:
        if any(isinstance(r, dict) and r.get("edda") for r in records):
            raise ValueError("缺少作品分组信息，不能退回普通切分")
        return None
    parts = {"train": [], "validation": []}
    assignments = {w["key"]: w["split"] for w in (plan.get("works") or [])}
    for r in records:
        meta = r.get("edda") or {}
        work, split = meta.get("work"), meta.get("split")
        if (not work or split not in parts or not plan.get("plan")
                or plan["plan"] != meta.get("plan") or plan["stage"] != meta.get("stage")):
            raise ValueError("工作集不一致或混入测试集，已停止训练")
        if plan.get("works") and work != "general" and work not in assignments:
            raise ValueError("训练样本不在分组清单中")
        if assignments.setdefault(work, split) != split or (work == "general" and split != "train"):
            raise ValueError("同一作品进入多个分区，已停止训练")
        parts[split].append(r)
    if not all(parts.values()):
        raise ValueError("作品划分缺少训练或验证样本")
    return parts


def _load_records(dataset_path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _execute_strategy_core(
    *,
    train_method: str,
    run_id: str,
    dataset_path: Path,
    dataset_format: str,
    base_model: str,
    config: Dict[str, Any],
    output_dir: Path,
    emit: Callable[[Dict[str, Any]], None],
    stop_event: threading.Event,
    discard_event: Optional[threading.Event] = None,
    resume_adapter_dir: Optional[Path] = None,
    resume_artifact_type: Optional[str] = None,
    resume_adapter_name: Optional[str] = None,
) -> Dict[str, Any]:
    def log(line: str):
        print(f"[Edda Train {run_id}] {line}", flush=True)
        emit({"type": "train_log", "runId": run_id, "line": line})

    def _should_discard() -> bool:
        return bool(discard_event is not None and discard_event.is_set())

    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_dir.parent / f"_{output_dir.name}_ckpt"
    work_dir.mkdir(parents=True, exist_ok=True)

    is_full_ft = train_method == "full_ft"
    is_dpo = train_method == "dpo_lora"
    default_artifact_type = "full" if is_full_ft else "lora"

    precision = str(config.get("precision", "bf16" if is_full_ft else "4bit"))
    if is_full_ft and precision == "4bit":
        log("[Config] Full-parameter fine-tuning cannot train 4-bit quantized weights; switching precision to BF16/FP16.")
        precision = "bf16"

    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    bf16_supported = torch.cuda.is_available() and cc_major >= 8
    use_4bit = (precision == "4bit") and not is_full_ft
    use_bf16 = (precision == "bf16" or (use_4bit and bf16_supported)) and bf16_supported
    use_fp16 = not use_bf16 and torch.cuda.is_available()

    cutoff_len = max(128, min(16384, int(config.get("cutoffLen", 4096))))
    grad_ckpt = bool(config.get("gradientCheckpoint", True))
    packing = bool(config.get("packing", False))
    qwen3_thinking = bool(config.get("qwen3Thinking", False))
    val_size = float(config.get("valSize", 0.0))
    seed = int(config.get("seed", 42))
    sample_prompt = str(config.get("samplePrompt", "") or "")
    sample_steps = int(config.get("sampleSteps", 0) or 0)

    resume_from_full = bool(resume_adapter_dir and resume_artifact_type == "full")
    resume_from_lora = bool(resume_adapter_dir and not resume_from_full and not is_full_ft)
    if is_full_ft and resume_adapter_dir and not resume_from_full:
        raise ValueError("全参数微调仅支持在全参权重上继续训练，不支持直接加载 LoRA 适配器。")

    log(
        f"[Config] method={train_method} | base={base_model} | format={dataset_format} | "
        f"precision={precision} (bf16={use_bf16}, fp16={use_fp16}) | len={cutoff_len}"
        + (f" | resume={resume_adapter_name or resume_adapter_dir.name} ({resume_artifact_type or 'lora'})" if resume_adapter_dir else "")
    )

    records = _load_records(dataset_path)
    log(f"[Dataset] Loaded {len(records)} raw records from {dataset_path.name}.")

    resolved_base_model = str(resume_adapter_dir) if resume_from_full else resolve_model_source(base_model)
    tokenizer = AutoTokenizer.from_pretrained(resolved_base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    raw_mode = str(config.get("trainMode", "auto"))
    effective_mode = "cpt" if train_method == "cpt_lora" or (
        is_full_ft and (raw_mode == "cpt" or (raw_mode == "auto" and dataset_format == "text_cpt"))
    ) else "sft"

    measured_models = {r["sftBudget"].get("targetModel") for r in records if r.get("sftBudget")}
    if measured_models and (measured_models != {base_model} or effective_mode != "sft" or is_dpo):
        raise ValueError("提炼数据的目标底座或训练任务不匹配，不能切换底座后直接续训")

    def encode_split(rows, proportion):
        if is_dpo:
            return _build_dpo_datasets(rows, tokenizer, cutoff_len, qwen3_thinking, proportion, seed)
        return _build_causal_datasets(rows, dataset_format, effective_mode, tokenizer, cutoff_len,
                                      packing, qwen3_thinking, proportion, seed)

    partitions = _work_partitions(records, config.get("_workPlan"))
    if partitions:
        # Split before packing or shuffling. No token from a validation work can enter a training block.
        train_ds, _, ds_stats = encode_split(partitions["train"], 0)
        val_ds, _, val_stats = encode_split(partitions["validation"], 0)
        log("[Dataset] 按作品分区，忽略行级 valSize。验证区统计")
        _log_dataset_stats(val_stats, cutoff_len, log)
        log("[Dataset] 训练区统计")
    else:
        log("[Dataset] 普通数据按行或打包块切分，未验证跨阶段作品隔离。")
        train_ds, val_ds, ds_stats = encode_split(records, val_size)

    del records, partitions
    train_ds.items.finalize()
    if val_ds is not None and val_ds.items is not train_ds.items:
        val_ds.items.finalize()
    _log_dataset_stats(ds_stats, cutoff_len, log)
    log(
        f"[Dataset] Prepared {len(train_ds)} train samples"
        + (f" and {len(val_ds)} validation samples." if val_ds else ".")
    )

    if stop_event.is_set() or _should_discard():
        log("[Train] Stop requested before base model loading; exiting immediately.")
        return {
            "stopped": True,
            "discarded": True,
            "finalLoss": None,
            "totalSteps": 0,
            "artifactType": default_artifact_type,
            "trainMethod": train_method,
        }

    model = None
    trainer = None
    try:
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
        load_kwargs: Dict[str, Any] = {
            "device_map": "auto",
            "low_cpu_mem_usage": True,
            "dtype": compute_dtype,
        }
        if torch.cuda.is_available():
            load_kwargs["attn_implementation"] = "sdpa"
        if use_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )

        log(f"[Model] Loading base weights {base_model} ({resolved_base_model})...")
        # Seed RNG deterministically BEFORE LoRA parameter initialization so runs are reproducible
        random.seed(seed)
        if hasattr(torch, "manual_seed"):
            torch.manual_seed(seed)
        if hasattr(torch, "cuda") and callable(getattr(torch.cuda, "is_available", None)) and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = load_pretrained_text_model(resolved_base_model, load_kwargs)
        model.config.use_cache = False

        if stop_event.is_set() or _should_discard():
            log("[Train] Stop requested right after base model load; releasing GPU without training.")
            return {
                "stopped": True,
                "discarded": True,
                "finalLoss": None,
                "totalSteps": 0,
                "artifactType": default_artifact_type,
                "trainMethod": train_method,
            }

        if not is_full_ft:
            if use_4bit:
                model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_ckpt)
                if use_bf16:
                    # On BF16 GPUs (CC>=8), prepare_model_for_kbit_training upcasts RMSNorm/q_norm/k_norm
                    # and embed_tokens to fp32, forcing PyTorch SDPA out of FlashAttention into O(S^2) math
                    # attention and doubling activation VRAM. Restoring frozen params to BF16 preserves full
                    # fp32 norm math inside RMSNorm while cutting 6K-8K VRAM in half (~31 GiB -> ~15 GiB).
                    cast_cnt = 0
                    for p in model.parameters():
                        if not p.requires_grad and p.dtype == torch.float32:
                            p.data = p.data.to(torch.bfloat16)
                            cast_cnt += 1
                    lm_head_mod = getattr(model, "lm_head", None)
                    if lm_head_mod is not None and hasattr(lm_head_mod, "_forward_hooks"):
                        lm_head_mod._forward_hooks.clear()
                    log(f"[VRAM] Restored {cast_cnt} frozen fp32 norm/embed params to BF16 (FlashAttention SDPA + chunked CE enabled).")
            elif grad_ckpt:
                model.gradient_checkpointing_enable()
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()

            if resume_from_lora and resume_adapter_dir is not None:
                log(f"[Resume] Loading existing LoRA weights from {resume_adapter_dir} (is_trainable=True)...")
                model = PeftModel.from_pretrained(model, str(resume_adapter_dir), is_trainable=True)
                # Keep trainable LoRA master weights in float32 (saved adapters are compact bf16/fp16)
                # so small learning rates (e.g. 2e-5~6e-5) do not underflow during AdamW updates.
                promoted = 0
                for p in model.parameters():
                    if p.requires_grad and p.dtype != torch.float32:
                        p.data = p.data.to(torch.float32)
                        promoted += 1
                trainable_params, all_params = model.get_nb_trainable_parameters()
                pct = 100.0 * trainable_params / max(1, all_params)
                log(
                    f"[Resume] Loaded parent LoRA '{resume_adapter_name or resume_adapter_dir.name}' "
                    f"(promoted {promoted} bf16/fp16 tensors -> fp32 master weights) | "
                    f"Trainable: {trainable_params:,} / {all_params:,} ({pct:.3f}%)"
                )
            else:
                lora_r = int(config.get("loraR", 16))
                lora_alpha = int(config.get("loraAlpha", 32))
                lora_dropout = float(config.get("loraDropout", 0.05))
                target_modules = resolve_safe_target_modules(model, config.get("targetModules", "all-linear"))
                lora_cfg = LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    target_modules=target_modules,
                    use_rslora=bool(config.get("useRslora", False)),
                    use_dora=bool(config.get("useDora", False)),
                    bias="none",
                    task_type=TaskType.CAUSAL_LM,
                )
                model = get_peft_model(model, lora_cfg)
                trainable_params, all_params = model.get_nb_trainable_parameters()
                pct = 100.0 * trainable_params / max(1, all_params)
                log(f"[LoRA] targets={target_modules} | Trainable: {trainable_params:,} / {all_params:,} ({pct:.3f}%)")
        else:
            if grad_ckpt:
                model.gradient_checkpointing_enable()
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
            total_params = sum(p.numel() for p in model.parameters())
            log(f"[Full-FT] Training all {total_params:,} parameters.")

        default_lr = 1e-5 if is_dpo else (2e-5 if is_full_ft else 2e-5)
        training_args, using_best_ckpt = _build_training_args(
            work_dir=work_dir,
            config=config,
            use_bf16=use_bf16,
            use_fp16=use_fp16,
            has_val=val_ds is not None,
            is_full_ft=is_full_ft,
            is_sft=(train_method == "sft_lora"),
            is_dpo=is_dpo,
            default_lr=default_lr,
            train_dataset_size=len(train_ds),
            log_fn=log,
        )

        callback = EddaTrainerCallback(
            run_id=run_id,
            emit=emit,
            stop_event=stop_event,
            discard_event=discard_event,
            tokenizer=tokenizer,
            sample_prompt=sample_prompt,
            sample_steps=sample_steps,
            method_label=train_method,
            sample_system_prompt=ds_stats.get("primary_system_prompt"),
            probe=config.get("_probe") if effective_mode == "sft" and not is_dpo else None,
        )
        callback.paired_probe = bool(config.get("pairedProbe", False))
        callback.probe_seed = seed
        if config.get("retainSnapshots") and not is_full_ft:
            callback.snapshot_interval = max(1, int(config.get("saveSteps", 10)))
            callback.snapshot_dir = output_dir.parent / "_snapshots" / output_dir.name
        callbacks_list: List[TrainerCallback] = [callback]
        early_stop_patience = int(config.get("earlyStoppingPatience", 3 if using_best_ckpt else 0) or 0)
        if using_best_ckpt and early_stop_patience > 0 and int(config.get("maxSteps", -1)) <= 0:
            callbacks_list.append(EarlyStoppingCallback(early_stopping_patience=early_stop_patience))
            log(f"[Regularization] 已启用最优验证权重回滚 (eval_loss) 与早停 (patience={early_stop_patience})。")
        elif using_best_ckpt:
            log("[Regularization] 已启用按 eval_loss 自动保存并回滚最优 LoRA 权重。")
        if getattr(training_args, "neftune_noise_alpha", None):
            log(f"[Regularization] 已启用 NEFTune 嵌入噪声 (alpha={training_args.neftune_noise_alpha}) 防复读过拟合。")

        trainer_cls = DpoLoraTrainer if is_dpo else ChunkedCausalLMTrainer
        trainer_sig = inspect.signature(Trainer.__init__).parameters
        collator = DpoCollator(pad_token_id=tokenizer.pad_token_id) if is_dpo else CausalLMCollator(pad_token_id=tokenizer.pad_token_id)

        if is_dpo and not _cache_reference_margins(
                model, (train_ds, val_ds), collator, lambda: stop_event.is_set() or _should_discard(), log):
            return {"stopped": True, "discarded": True, "finalLoss": None, "totalSteps": 0,
                    "artifactType": default_artifact_type, "trainMethod": train_method}
        trainer_kwargs: Dict[str, Any] = {
            "model": model,
            "args": training_args,
            "train_dataset": train_ds,
            "eval_dataset": val_ds,
            "data_collator": collator,
            "callbacks": callbacks_list,
        }
        if "processing_class" in trainer_sig:
            trainer_kwargs["processing_class"] = tokenizer
        elif "tokenizer" in trainer_sig:
            trainer_kwargs["tokenizer"] = tokenizer
        if is_dpo:
            trainer_kwargs["dpo_beta"] = float(config.get("dpoBeta", 0.1))

        trainer = trainer_cls(**trainer_kwargs)
        trainer.train()

        final_step = int(trainer.state.global_step or 0)
        stopped_now = bool(callback.stopped_by_user or stop_event.is_set() or _should_discard())
        if _should_discard() or (stopped_now and final_step == 0):
            log(
                "[Save] Discarding weights as requested (force delete / 0 steps completed); "
                "skipping export and releasing GPU immediately."
            )
            return {
                "stopped": True,
                "discarded": True,
                "finalLoss": callback.last_loss,
                "totalSteps": final_step,
                "artifactType": default_artifact_type,
                "trainMethod": train_method,
            }

        exported_weight_step = final_step
        best_ckpt_name = None
        if using_best_ckpt and getattr(trainer.state, "best_model_checkpoint", None):
            best_ckpt_name = Path(trainer.state.best_model_checkpoint).name
            m_step = re.search(r"checkpoint-(\d+)", best_ckpt_name)
            if m_step:
                exported_weight_step = int(m_step.group(1))
            log(
                f"[Save] 已自动回滚至验证集最优权重 {best_ckpt_name} "
                f"(exported_step={exported_weight_step}, final_step={final_step}, best eval_loss={trainer.state.best_metric:.4f})。"
            )

        # Always probe the actual exported weights when rollback changed steps or final step wasn't probed
        rolled_back_to_earlier = bool(best_ckpt_name and exported_weight_step != final_step)
        if (
            callback.sample_prompt
            and final_step > 0
            and not stopped_now
            and (rolled_back_to_earlier or sample_steps <= 0 or final_step % sample_steps != 0)
        ):
            probe_tag = f"exported_best@{exported_weight_step}" if rolled_back_to_earlier else f"exported_final@{exported_weight_step}"
            callback._generate_sample(model, exported_weight_step, tag=probe_tag)
        if callback.suite and callback.sample_prompt and not stopped_now and final_step > 0:
            callback.run_suite(model, exported_weight_step, main_sampled=True)

        if _should_discard():
            log("[Save] Force-discard received before export; releasing GPU immediately.")
            return {
                "stopped": True,
                "discarded": True,
                "finalLoss": callback.last_loss,
                "totalSteps": final_step,
                "artifactType": default_artifact_type,
                "trainMethod": train_method,
            }

        if is_full_ft:
            log(f"[Save] Exporting full HuggingFace checkpoint + tokenizer to {output_dir}...")
            model.save_pretrained(str(output_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(output_dir))
            artifact_type = "full"
        else:
            log(f"[Save] Exporting LoRA adapter weights to {output_dir}...")
            model.save_pretrained(str(output_dir), safe_serialization=True)
            artifact_type = "lora"
            # Normalize base_model_name_or_path to the canonical logical ID (e.g. 'Qwen/Qwen3-14B')
            # ONLY when not trained on top of a custom full-FT parent checkpoint.
            adapter_cfg_path = output_dir / "adapter_config.json"
            if adapter_cfg_path.is_file() and not (resume_adapter_dir is not None and not resume_from_lora):
                try:
                    cfg_data = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
                    if cfg_data.get("base_model_name_or_path") != base_model:
                        cfg_data["base_model_name_or_path"] = base_model
                        adapter_cfg_path.write_text(
                            json.dumps(cfg_data, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                except Exception as cfg_exc:
                    log(f"[Save] Kept original adapter_config base path ({cfg_exc}).")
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

        # Write immutable training provenance metadata alongside weights
        try:
            meta_payload = {
                "runId": run_id,
                "baseModel": base_model,
                "resolvedBaseModel": str(resolved_base_model),
                "trainMethod": train_method,
                "artifactType": artifact_type,
                "parentAdapterName": resume_adapter_name or None,
                "resumedFromFullFt": bool(resume_adapter_dir is not None and not resume_from_lora),
                "workPlan": config.get("_workPlan"),
                "finalStep": final_step,
                "exportedWeightStep": exported_weight_step,
                "bestCheckpoint": best_ckpt_name,
                "seed": seed,
            }
            (output_dir / "edda_meta.json").write_text(
                json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

        return {
            "stopped": stopped_now,
            "discarded": _should_discard(),
            "finalLoss": callback.last_loss,
            "totalSteps": final_step,
            "artifactType": artifact_type,
            "trainMethod": train_method,
        }
    finally:
        del trainer
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        try:
            import shutil

            shutil.rmtree(work_dir, ignore_errors=True)
        except Exception:
            pass


@register_training_strategy("sft_lora")
def _run_sft_lora(**kwargs) -> Dict[str, Any]:
    return _execute_strategy_core(train_method="sft_lora", **kwargs)


@register_training_strategy("cpt_lora")
def _run_cpt_lora(**kwargs) -> Dict[str, Any]:
    return _execute_strategy_core(train_method="cpt_lora", **kwargs)


@register_training_strategy("dpo_lora")
def _run_dpo_lora(**kwargs) -> Dict[str, Any]:
    return _execute_strategy_core(train_method="dpo_lora", **kwargs)


@register_training_strategy("full_ft")
def _run_full_ft(**kwargs) -> Dict[str, Any]:
    return _execute_strategy_core(train_method="full_ft", **kwargs)


def run_training(
    run_id: str,
    dataset_path: Path,
    dataset_format: str,
    base_model: str,
    config: Dict[str, Any],
    output_dir: Path,
    emit: Callable[[Dict[str, Any]], None],
    stop_event: threading.Event,
    discard_event: Optional[threading.Event] = None,
    train_method: Optional[str] = None,
    resume_adapter_dir: Optional[Path] = None,
    resume_artifact_type: Optional[str] = None,
    resume_adapter_name: Optional[str] = None,
) -> Dict[str, Any]:
    method = str(train_method or (config or {}).get("trainMethod") or "sft_lora").strip()
    if method not in TRAINING_STRATEGIES:
        raise ValueError(f"不支持的后训练方法 '{method}'，可用策略：{', '.join(list_training_strategies())}")
    return TRAINING_STRATEGIES[method](
        run_id=run_id,
        dataset_path=dataset_path,
        dataset_format=dataset_format,
        base_model=base_model,
        config=config,
        output_dir=output_dir,
        emit=emit,
        stop_event=stop_event,
        discard_event=discard_event,
        resume_adapter_dir=resume_adapter_dir,
        resume_artifact_type=resume_artifact_type,
        resume_adapter_name=resume_adapter_name,
    )


# Backward-compatible alias
run_lora_training = run_training
