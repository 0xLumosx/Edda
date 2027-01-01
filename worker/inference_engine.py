"""
Edda Inference Engines — Base-model agnostic inference with dual backends:
1. TransformersInferenceEngine (default): Native transformers + PEFT + bitsandbytes, zero extra deps,
   supports arbitrary HF base models (CausalLM + ImageTextToText fallback), dynamic LoRA hot-switching,
   and clean on-demand base/full model hot-reload.
2. VllmInferenceEngine (--engine vllm): Managed vLLM OpenAI API subprocess with Prefix Caching
   and runtime dynamic LoRA loading for fast 16K-32K multi-scene novel generation.
"""

import gc
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch

# Prevent transformers >= 5.x from fetching remote kernels from HF Hub on every local model load
# (causes HTTP 429 stalls on hf-mirror.com and breaks offline/domestic ModelScope deployments).
os.environ.setdefault("USE_HUB_KERNELS", "0")

EOS_MARKERS = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|im_start|>",
    "<|user|>",
    "<|assistant|>",
    "<|observation|>",
    "<end_of_turn>",
    "<start_of_turn>",
    "<|eot_id|>",
)


def _clean_chunk(txt: str) -> str:
    for marker in EOS_MARKERS:
        if marker in txt:
            txt = txt.replace(marker, "")
    return txt


DEFAULT_REPEAT_WINDOW = 384
DEFAULT_NGRAM_SIZE = 12
DEFAULT_NGRAM_WINDOW = 1024
DEFAULT_DRY_BASE = 1.75
DEFAULT_DRY_ALLOWED_LENGTH = 3
DEFAULT_DRY_WINDOW = 1024


def _apply_dry_repetition_scores(
    input_ids,
    scores,
    prompt_len: int,
    multiplier: float = 0.8,
    base: float = DEFAULT_DRY_BASE,
    allowed_length: int = DEFAULT_DRY_ALLOWED_LENGTH,
    window_size: int = DEFAULT_DRY_WINDOW,
    breaker_ids: Optional[set] = None,
    hard_exempt_ids: Optional[set] = None,
):
    """
    DRY (Don't Repeat Yourself) exponential n-gram continuation penalty applied ONLY to
    generated tokens (never penalizes prompt names, terms, or memory anchors).
    Kills both short phrase loops and verbatim paragraph loops while leaving natural
    Chinese punctuation, function words, and character names intact.
    """
    if multiplier <= 0.0 or input_ids.shape[1] <= prompt_len + allowed_length:
        return scores

    gen_ids = input_ids[:, prompt_len:]
    gen_len = gen_ids.shape[1]
    win = max(allowed_length * 4, int(window_size))
    breakers = breaker_ids or set()
    hard_exempt = hard_exempt_ids or set()
    eff_base = max(1.05, float(base))

    for b in range(gen_ids.shape[0]):
        seq = (gen_ids[b, -win:] if gen_len > win else gen_ids[b]).tolist()
        n = len(seq)
        if n <= allowed_length:
            continue
        last_tok = seq[-1]
        if last_tok in breakers:
            continue

        # Track longest matching suffix ending before each candidate next token
        max_match_for_next: Dict[int, int] = {}
        # Scan backwards through generated history (exclude the final position itself)
        for pos in range(n - 2, -1, -1):
            if seq[pos] != last_tok:
                continue
            nxt = seq[pos + 1]
            if nxt in hard_exempt or nxt in breakers:
                continue
            match_len = 1
            i_hist = pos - 1
            i_tail = n - 2
            while i_hist >= 0 and i_tail >= 0 and seq[i_hist] == seq[i_tail]:
                if seq[i_tail] in breakers:
                    break
                match_len += 1
                i_hist -= 1
                i_tail -= 1
                if match_len >= 16:
                    break
            if match_len >= allowed_length:
                prev_best = max_match_for_next.get(nxt, 0)
                if match_len > prev_best:
                    max_match_for_next[nxt] = match_len

        for tok_id, mlen in max_match_for_next.items():
            exponent = min(8, mlen - allowed_length)
            penalty = float(multiplier) * (eff_base ** exponent)
            scores[b, tok_id] = scores[b, tok_id] - penalty

    return scores


def _apply_generated_repetition_penalty(
    input_ids,
    scores,
    penalty: float,
    prompt_len: int,
    exempt_ids: Optional[set] = None,
    window_size: int = 512,
):
    """
    HuggingFace-style multiplicative repetition penalty restricted STRICTLY to recent
    generated tokens (never penalizes prompt character names, lore, or physics terms).
    """
    if penalty <= 1.0 or input_ids.shape[1] <= prompt_len:
        return scores
    gen_ids = input_ids[:, prompt_len:]
    gen_len = gen_ids.shape[1]
    win = max(64, int(window_size))
    exempt = exempt_ids or set()
    for b in range(gen_ids.shape[0]):
        recent = gen_ids[b, -win:] if gen_len > win else gen_ids[b]
        uniq = torch.unique(recent)
        if exempt:
            mask = torch.ones_like(uniq, dtype=torch.bool)
            for eid in exempt:
                mask &= uniq != eid
            uniq = uniq[mask]
        if uniq.numel() > 0:
            vals = scores[b, uniq]
            scores[b, uniq] = torch.where(vals < 0, vals * penalty, vals / penalty)
    return scores


def _apply_min_p_scores(scores, min_p: float):
    """Adaptive Min-P filter: keeps tokens with p >= min_p * max_p (always keeping top-1)."""
    if min_p <= 0.0 or min_p >= 1.0:
        return scores
    probs = torch.softmax(scores.float(), dim=-1)
    top_probs, _ = probs.max(dim=-1, keepdim=True)
    threshold = top_probs * float(min_p)
    remove_mask = probs < threshold
    # Never mask out the highest-probability token
    top_indices = probs.argmax(dim=-1, keepdim=True)
    remove_mask.scatter_(-1, top_indices, False)
    return scores.masked_fill(remove_mask, float("-inf"))


def _apply_anti_repetition_scores(
    input_ids,
    scores,
    penalty: float,
    prompt_len: int,
    exempt_ids: Optional[set] = None,
    hard_exempt_ids: Optional[set] = None,
    window_size: int = DEFAULT_REPEAT_WINDOW,
    ngram_size: int = DEFAULT_NGRAM_SIZE,
    ngram_window: int = DEFAULT_NGRAM_WINDOW,
):
    """
    Sliding-window presence penalty (with punctuation/function-word exemptions) + long-phrase
    N-gram repeat guard over generated tokens only.
    """
    if penalty <= 0.0 or input_ids.shape[1] <= prompt_len:
        return scores

    gen_ids = input_ids[:, prompt_len:]
    gen_len = gen_ids.shape[1]
    exempt_set = exempt_ids or set()
    hard_set = hard_exempt_ids or set()
    win = max(32, int(window_size))
    ng_size = int(ngram_size)
    ng_win = max(ng_size * 2, int(ngram_window)) if ng_size >= 4 else 0

    for b in range(gen_ids.shape[0]):
        recent = gen_ids[b, -win:] if gen_len > win else gen_ids[b]
        unique_ids = torch.unique(recent)
        if exempt_set:
            mask = torch.ones_like(unique_ids, dtype=torch.bool)
            for eid in exempt_set:
                mask &= unique_ids != eid
            unique_ids = unique_ids[mask]
        if unique_ids.numel() > 0:
            scores[b, unique_ids] = scores[b, unique_ids] - float(penalty)

        if ng_size >= 4 and gen_len >= ng_size:
            ng_slice = gen_ids[b, -ng_win:] if gen_len > ng_win else gen_ids[b]
            seq = ng_slice.tolist()
            prefix_len = ng_size - 1
            tail_prefix = seq[-prefix_len:]
            banned = set()
            limit = len(seq) - ng_size
            for i in range(limit + 1):
                if seq[i : i + prefix_len] == tail_prefix:
                    nxt = seq[i + prefix_len]
                    if nxt not in hard_set:
                        banned.add(nxt)
            for tok_id in banned:
                scores[b, tok_id] = float("-inf")

    return scores


# Backward-compatible alias for unit tests and callers
_apply_presence_penalty_scores = _apply_anti_repetition_scores


def estimate_param_billions(model_id: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", str(model_id or ""))
    return float(m.group(1)) if m else 14.0


def _is_complete_model_dir(path: Path) -> bool:
    if not (path / "config.json").is_file():
        return False
    index_file = path / "model.safetensors.index.json"
    if index_file.is_file():
        try:
            idx = json.loads(index_file.read_text(encoding="utf-8"))
            shards = set((idx.get("weight_map") or {}).values())
            if shards and all((path / s).is_file() for s in shards):
                return True
            return False
        except Exception:
            return False
    return any(path.glob("*.safetensors")) or any(path.glob("*.bin"))


def resolve_model_source(model_source: str) -> str:
    """
    Resolves a HuggingFace model ID to a local directory in priority order:
    1. Already a local filesystem path.
    2. Pre-mounted cloud model hub (e.g. CompShare /model/ModelScope/<id>, /model/HuggingFace/<id>).
    3. Local EDDA_MODELS_DIR cache / fast ModelScope download when EDDA_MODEL_SOURCE=modelscope.
    4. Fallback to HuggingFace / HF_ENDPOINT.
    Always keeps the logical baseModel ID (e.g. 'Qwen/Qwen3-14B') unchanged.
    """
    src = str(model_source or "").strip()
    if not src or Path(src).exists():
        return src

    # Check pre-mounted shared cloud model hubs first (0 download time, 0 system disk usage)
    extra_roots = [
        p.strip()
        for p in os.environ.get("EDDA_PREMOUNT_MODEL_DIRS", "").split(":")
        if p.strip()
    ]
    premount_roots = extra_roots + ["/model/ModelScope", "/model/HuggingFace", "/model"]
    for root in premount_roots:
        candidate = Path(root) / src
        if candidate.is_dir() and _is_complete_model_dir(candidate):
            print(f"[Edda Model] Using pre-mounted model hub: {candidate}", flush=True)
            return str(candidate)

    mode = os.environ.get("EDDA_MODEL_SOURCE", "hf").strip().lower()
    if mode not in ("modelscope", "auto"):
        return src

    models_root = Path(
        os.environ.get("EDDA_MODELS_DIR")
        or os.environ.get("HF_HOME")
        or "./edda_models"
    ).expanduser()
    safe_dir_name = src.replace("/", "__").replace("\\", "__")
    local_dir = models_root / safe_dir_name

    # Fast path only after a prior complete download marker is present
    complete_marker = local_dir / ".edda_complete"
    if complete_marker.is_file() and _is_complete_model_dir(local_dir):
        print(f"[Edda Model] Using cached local weights: {local_dir}", flush=True)
        return str(local_dir)

    try:
        from modelscope.hub.snapshot_download import snapshot_download as ms_snapshot_download

        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Edda Model] Downloading '{src}' via ModelScope -> {local_dir} ...", flush=True)
        resolved = ms_snapshot_download(model_id=src, local_dir=str(local_dir))
        resolved_path = Path(resolved)
        if (resolved_path / "config.json").is_file():
            (resolved_path / ".edda_complete").write_text(src, encoding="utf-8")
        print(f"[Edda Model] ModelScope download complete: {resolved}", flush=True)
        return str(resolved)
    except Exception as exc:
        print(
            f"[Edda Model] ModelScope fetch for '{src}' skipped ({exc}); falling back to HuggingFace/HF_ENDPOINT.",
            flush=True,
        )
        return src


def load_pretrained_text_model(model_source: str, load_kwargs: Dict[str, Any]):
    """
    Loads a HuggingFace text/multimodal checkpoint cleanly via AutoModelForCausalLM,
    falling back to AutoModelForImageTextToText for natively multimodal backbones
    (e.g. Qwen3.5, Gemma 3/4).
    """
    from transformers import AutoModelForCausalLM

    kwargs = dict(load_kwargs)
    kwargs.setdefault("trust_remote_code", True)

    def _attempt(cls, kw):
        try:
            return cls.from_pretrained(model_source, **kw)
        except TypeError as exc:
            kw2 = dict(kw)
            if "dtype" in kw2 and "dtype" in str(exc):
                kw2["torch_dtype"] = kw2.pop("dtype")
                return cls.from_pretrained(model_source, **kw2)
            if "attn_implementation" in kw2:
                kw2.pop("attn_implementation", None)
                return cls.from_pretrained(model_source, **kw2)
            raise

    try:
        return _attempt(AutoModelForCausalLM, kwargs)
    except ValueError:
        try:
            from transformers import AutoModelForImageTextToText

            return _attempt(AutoModelForImageTextToText, kwargs)
        except Exception:
            raise


class CreativeDecodingProcessor:
    def __init__(
        self,
        prompt_len: int,
        presence_pen: float,
        rep_pen: float,
        dry_mult: float,
        min_p_val: float,
        exempt_ids: set,
        hard_exempt_ids: set,
        breaker_ids: set,
    ):
        self.prompt_len = max(0, int(prompt_len))
        self.presence_pen = float(presence_pen)
        self.rep_pen = float(rep_pen)
        self.dry_mult = float(dry_mult)
        self.min_p_val = float(min_p_val)
        self.exempt_ids = exempt_ids
        self.hard_exempt_ids = hard_exempt_ids
        self.breaker_ids = breaker_ids

    def __call__(self, input_ids, scores):
        if self.rep_pen > 1.0:
            scores = _apply_generated_repetition_penalty(
                input_ids, scores, self.rep_pen, self.prompt_len, exempt_ids=self.exempt_ids
            )
        if self.presence_pen > 0.0:
            # Decouple hard 12-gram blocking when DRY is already active so repeated
            # sci-fi formulas/proper names are not unexpectedly killed by presence penalty.
            scores = _apply_anti_repetition_scores(
                input_ids,
                scores,
                self.presence_pen,
                self.prompt_len,
                exempt_ids=self.exempt_ids,
                hard_exempt_ids=self.hard_exempt_ids,
                ngram_size=0 if self.dry_mult > 0.0 else DEFAULT_NGRAM_SIZE,
            )
        if self.dry_mult > 0.0:
            scores = _apply_dry_repetition_scores(
                input_ids,
                scores,
                self.prompt_len,
                multiplier=self.dry_mult,
                breaker_ids=self.breaker_ids,
                hard_exempt_ids=self.hard_exempt_ids,
            )
        if self.min_p_val > 0.0:
            scores = _apply_min_p_scores(scores, self.min_p_val)
        return scores


class EddaInferenceEngine:
    """Native Transformers + PEFT + bitsandbytes engine (default)."""

    engine_name = "transformers"

    def __init__(self, base_model_id: str = "Qwen/Qwen3-14B", max_model_len: int = 24576):
        self.base_model_id = base_model_id
        self.active_model_path = base_model_id
        self.active_model_key: Optional[str] = None
        self.max_model_len = max_model_len
        self.tokenizer = None
        self.model = None
        self.has_peft_wrapper = False
        self.loaded_loras: Dict[str, str] = {}
        self.adapter_base_scalings: Dict[str, Dict[str, float]] = {}
        self.precision_mode = "unloaded"
        # A temporary plot engine restores previously mounted adapters under
        # the same device lock before handing the model back to writing.
        self.gpu_lock = threading.RLock()

    @staticmethod
    def hardware_info() -> Dict[str, Any]:
        if not torch.cuda.is_available():
            return {"gpuName": "CPU", "vramTotalMb": 0, "computeCap": "0.0"}
        props = torch.cuda.get_device_properties(0)
        cc_major, cc_minor = torch.cuda.get_device_capability(0)
        return {
            "gpuName": props.name,
            "vramTotalMb": int(round(props.total_memory / (1024 * 1024))),
            "computeCap": f"{cc_major}.{cc_minor}",
        }

    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def _load_unlocked(self) -> None:
        from transformers import AutoTokenizer, BitsAndBytesConfig

        info = self.hardware_info()
        vram_gb = info["vramTotalMb"] / 1024.0
        cc_major = int(str(info["computeCap"]).split(".")[0]) if info["computeCap"] else 0

        resolved_source = resolve_model_source(self.active_model_path)
        print(
            f"[Edda Infer:transformers] Loading {resolved_source} (base={self.base_model_id}) "
            f"on {info['gpuName']} ({vram_gb:.1f}GB, CC {info['computeCap']})...",
            flush=True,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(resolved_source, trust_remote_code=True)
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        param_b = estimate_param_billions(self.base_model_id)
        min_full_vram_gb = max(22.0, param_b * 2.4)
        quant_override = os.environ.get("EDDA_INFER_QUANT", "auto").strip().lower()
        if quant_override in ("bf16", "fp16", "none"):
            use_4bit = False
        elif quant_override == "4bit":
            use_4bit = torch.cuda.is_available()
        else:
            use_4bit = torch.cuda.is_available() and vram_gb < min_full_vram_gb
        compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16

        load_kwargs: Dict[str, Any] = {
            "device_map": {"": 0} if (torch.cuda.is_available() and (use_4bit or param_b <= 16.0)) else "auto",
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

        self.model = load_pretrained_text_model(resolved_source, load_kwargs)
        self.model.eval()
        self.has_peft_wrapper = False
        self.loaded_loras = {}
        self.adapter_base_scalings = {}
        dtype_name = str(compute_dtype).replace("torch.", "")
        self.precision_mode = f"4bit-nf4-{dtype_name}" if use_4bit else dtype_name
        print(f"[Edda Infer:transformers] Ready ({self.precision_mode}).", flush=True)

    def _unload_unlocked(self) -> None:
        if self.model is not None:
            print("[Edda Infer:transformers] Unloading model to free GPU VRAM...", flush=True)
            del self.model
            self.model = None
        self.tokenizer = None
        self.has_peft_wrapper = False
        self.loaded_loras = {}
        self.adapter_base_scalings = {}
        self.precision_mode = "unloaded"
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def load(self) -> None:
        with self.gpu_lock:
            if self.model is not None:
                return
            self._load_unlocked()

    def unload(self) -> None:
        with self.gpu_lock:
            self._unload_unlocked()

    def switch_model(
        self,
        target_base_model: str,
        local_full_dir: Optional[Path] = None,
        full_key: Optional[str] = None,
    ) -> None:
        with self.gpu_lock:
            self._unload_unlocked()
            self.base_model_id = target_base_model
            if local_full_dir is not None:
                self.active_model_path = str(local_full_dir)
                self.active_model_key = full_key
            else:
                self.active_model_path = target_base_model
                self.active_model_key = None
            self._load_unlocked()

    def mount_adapter(self, adapter_key: str, local_dir: Path) -> List[str]:
        with self.gpu_lock:
            if self.model is None:
                raise RuntimeError("Inference model is not loaded")
            from peft import PeftModel

            path_str = str(local_dir)
            if adapter_key in self.loaded_loras and self.loaded_loras[adapter_key] == path_str:
                return list(self.loaded_loras.keys())

            print(f"[Edda Infer:transformers] Hot-mounting LoRA '{adapter_key}' from {path_str}...", flush=True)
            if not self.has_peft_wrapper:
                self.model = PeftModel.from_pretrained(self.model, path_str, adapter_name=adapter_key)
                self.has_peft_wrapper = True
            else:
                if adapter_key in self.loaded_loras:
                    try:
                        self.model.delete_adapter(adapter_key)
                    except Exception:
                        pass
                self.model.load_adapter(path_str, adapter_name=adapter_key)
            self.model.eval()
            self.loaded_loras[adapter_key] = path_str
            base_scales: Dict[str, float] = {}
            for mod_name, mod in self.model.named_modules():
                sc = getattr(mod, "scaling", None)
                if isinstance(sc, dict) and adapter_key in sc:
                    base_scales[mod_name] = float(sc[adapter_key])
            self.adapter_base_scalings[adapter_key] = base_scales
            return list(self.loaded_loras.keys())

    def _apply_adapter_scale(self, adapter_key: str, scale: float) -> None:
        base_scales = self.adapter_base_scalings.get(adapter_key)
        if not base_scales or self.model is None:
            return
        for mod_name, mod in self.model.named_modules():
            if mod_name in base_scales:
                sc = getattr(mod, "scaling", None)
                if isinstance(sc, dict) and adapter_key in sc:
                    sc[adapter_key] = base_scales[mod_name] * scale

    def _collect_hard_exempt_ids(self) -> set:
        exempt = set()
        if self.tokenizer is None:
            return exempt
        raw_eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(raw_eos, int):
            exempt.add(raw_eos)
        elif isinstance(raw_eos, (list, tuple)):
            exempt.update(x for x in raw_eos if isinstance(x, int))
        for sid in getattr(self.tokenizer, "all_special_ids", []) or []:
            if isinstance(sid, int):
                exempt.add(sid)
        return exempt

    def _collect_presence_exempt_ids(self) -> set:
        exempt = self._collect_hard_exempt_ids()
        if self.tokenizer is None:
            return exempt
        # Never penalize newlines, core Chinese punctuation, or high-frequency grammatical particles.
        for sym in (
            "\n", "\n\n", "\r\n", " ", "。", "，", "、", "：", "；", "“", "”", "？", "！", "—", "……",
            "的", "了", "是", "在", "不", "着", "地", "得", "他", "她", "它", "我", "你", "一", "这", "那",
        ):
            try:
                ids = self.tokenizer.encode(sym, add_special_tokens=False)
                if len(ids) == 1:
                    exempt.add(ids[0])
            except Exception:
                pass
        return exempt

    def _collect_dry_breaker_ids(self) -> set:
        breakers = self._collect_hard_exempt_ids()
        if self.tokenizer is None:
            return breakers
        for sym in ("\n", "\n\n", "。", "！", "？", "”", "」"):
            try:
                ids = self.tokenizer.encode(sym, add_special_tokens=False)
                if len(ids) == 1:
                    breakers.add(ids[0])
            except Exception:
                pass
        return breakers

    def _encode_prompt_safely(self, prompt_text: str, reserve_output_tokens: int = 0) -> Dict[str, torch.Tensor]:
        """
        Encodes prompt within max_model_len while reserving space for output generation.
        If prompt overflows, trims from the middle so the top system constraints AND the
        bottom scene outline + assistant header stay intact.
        """
        full_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False, truncation=False)
        reserve = min(max(0, int(reserve_output_tokens or 0)), max(0, self.max_model_len // 2))
        prompt_budget = max(512, self.max_model_len - reserve)
        if len(full_ids) > prompt_budget:
            head_keep = int(prompt_budget * 0.35)
            tail_keep = prompt_budget - head_keep
            full_ids = full_ids[:head_keep] + full_ids[-tail_keep:]
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=self.model.device)
        attention_mask = torch.ones_like(input_ids)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def stream_chat(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        max_tokens: int,
        enable_thinking: bool,
        stop_event: threading.Event,
        on_chunk: Callable[[str], None],
        top_k: int = 0,
        min_p: float = 0.06,
        presence_penalty: float = 0.15,
        dry_multiplier: float = 0.8,
        lora_scale: float = 1.0,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        from transformers import (
            LogitsProcessorList,
            StoppingCriteria,
            StoppingCriteriaList,
            TextIteratorStreamer,
        )

        class _EventStop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                return stop_event.is_set()

        with self.gpu_lock:
            if self.model is None or self.tokenizer is None:
                raise RuntimeError("Inference model is not loaded")

            try:
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            eff_max_new_tokens = max(16, min(int(max_tokens), 8192))
            prefilled_think = prompt_text.rstrip().endswith("<think>")
            inputs = self._encode_prompt_safely(prompt_text, reserve_output_tokens=eff_max_new_tokens)
            prompt_len = int(inputs["input_ids"].shape[1])

            streamer = TextIteratorStreamer(
                self.tokenizer,
                skip_prompt=True,
                skip_special_tokens=False,
            )

            do_sample = temperature > 0.01
            gen_kwargs: Dict[str, Any] = {
                **inputs,
                "max_new_tokens": eff_max_new_tokens,
                "do_sample": do_sample,
                "streamer": streamer,
                "stopping_criteria": StoppingCriteriaList([_EventStop()]),
                "pad_token_id": self.tokenizer.eos_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = max(0.05, min(float(temperature), 2.0))
                gen_kwargs["top_p"] = max(0.1, min(float(top_p), 1.0))
                # Explicitly pass top_k=0 when disabled so HF never silently inherits Qwen3's default top_k=20
                gen_kwargs["top_k"] = max(1, min(int(top_k), 200)) if (top_k and int(top_k) > 0) else 0

            eff_presence = max(0.0, min(2.0, float(presence_penalty or 0.0)))
            eff_rep = max(1.0, min(1.5, float(repetition_penalty or 1.0)))
            eff_dry = max(0.0, min(3.0, float(dry_multiplier or 0.0)))
            eff_min_p = max(0.0, min(0.5, float(min_p or 0.0))) if do_sample else 0.0

            if eff_presence > 0.0 or eff_rep > 1.0 or eff_dry > 0.0 or eff_min_p > 0.0:
                exempt_ids = self._collect_presence_exempt_ids()
                hard_exempt_ids = self._collect_hard_exempt_ids()
                breaker_ids = self._collect_dry_breaker_ids()
                gen_kwargs["logits_processor"] = LogitsProcessorList(
                    [
                        CreativeDecodingProcessor(
                            prompt_len=prompt_len,
                            presence_pen=eff_presence,
                            rep_pen=eff_rep,
                            dry_mult=eff_dry,
                            min_p_val=eff_min_p,
                            exempt_ids=exempt_ids,
                            hard_exempt_ids=hard_exempt_ids,
                            breaker_ids=breaker_ids,
                        )
                    ]
                )

            eff_lora_scale = max(0.0, min(1.5, float(lora_scale if lora_scale is not None else 1.0)))
            gen_error: List[Exception] = []
            gen_meta: Dict[str, Any] = {
                "finishReason": "stop",
                "completionTokens": 0,
                "effectiveLoraScale": 0.0,
            }

            def run_gen():
                if seed is None:
                    generate()
                    return
                with torch.random.fork_rng():
                    torch.manual_seed(seed)
                    generate()

            def generate():
                scaled_adapter = None
                try:
                    if self.has_peft_wrapper:
                        if model_id in self.loaded_loras and eff_lora_scale > 0.001:
                            self.model.set_adapter(model_id)
                            self._apply_adapter_scale(model_id, eff_lora_scale)
                            scaled_adapter = model_id
                            gen_meta["effectiveLoraScale"] = eff_lora_scale
                            with torch.inference_mode():
                                out_ids = self.model.generate(**gen_kwargs)
                        else:
                            gen_meta["effectiveLoraScale"] = 0.0
                            with self.model.disable_adapter(), torch.inference_mode():
                                out_ids = self.model.generate(**gen_kwargs)
                    else:
                        gen_meta["effectiveLoraScale"] = 1.0
                        with torch.inference_mode():
                            out_ids = self.model.generate(**gen_kwargs)
                    if out_ids is not None and hasattr(out_ids, "shape") and out_ids.shape[1] >= prompt_len:
                        gen_tok_ids = out_ids[0][prompt_len:]
                        comp_toks = int(gen_tok_ids.shape[0])
                        gen_meta["completionTokens"] = comp_toks
                        if stop_event.is_set():
                            gen_meta["finishReason"] = "abort"
                        elif comp_toks >= eff_max_new_tokens:
                            eos_ids = set()
                            raw_eos = getattr(self.tokenizer, "eos_token_id", None)
                            if isinstance(raw_eos, int):
                                eos_ids.add(raw_eos)
                            elif isinstance(raw_eos, (list, tuple)):
                                eos_ids.update(int(x) for x in raw_eos if isinstance(x, int))
                            last_tok = int(gen_tok_ids[-1].item()) if comp_toks > 0 else -1
                            gen_meta["finishReason"] = "stop" if last_tok in eos_ids else "length"
                        else:
                            gen_meta["finishReason"] = "stop"
                except Exception as exc:
                    gen_error.append(exc)
                    streamer.end()
                finally:
                    if scaled_adapter is not None:
                        self._apply_adapter_scale(scaled_adapter, 1.0)

            thread = threading.Thread(target=run_gen, daemon=True)
            thread.start()

            if prefilled_think:
                on_chunk("<think>\n")

            for text in streamer:
                if stop_event.is_set():
                    gen_meta["finishReason"] = "abort"
                    break
                cleaned = _clean_chunk(text)
                if cleaned:
                    on_chunk(cleaned)

            thread.join(timeout=10)
            if gen_error:
                raise gen_error[0]
            return gen_meta


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class VllmInferenceEngine:
    """Managed vLLM OpenAI API subprocess engine with Prefix Caching and runtime LoRA hot-loading."""

    engine_name = "vllm"

    def __init__(self, base_model_id: str = "Qwen/Qwen3-14B", max_model_len: int = 24576):
        self.base_model_id = base_model_id
        self.active_model_path = base_model_id
        self.active_model_key: Optional[str] = None
        self.max_model_len = max_model_len
        self.proc: Optional[subprocess.Popen] = None
        self.gpu_memory_utilization = float(os.environ.get("EDDA_VLLM_GPU_UTIL", "0.88"))
        self.port: Optional[int] = None
        self.plot_python = None
        self.plot_slots = 4
        self.loaded_loras: Dict[str, str] = {}
        self.precision_mode = "unloaded"
        self.gpu_lock = threading.Lock()

    @staticmethod
    def hardware_info() -> Dict[str, Any]:
        return EddaInferenceEngine.hardware_info()

    def is_loaded(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and self.port is not None

    def _start_vllm_unlocked(self) -> None:
        info = self.hardware_info()
        vram_gb = info["vramTotalMb"] / 1024.0
        cc_major = int(str(info["computeCap"]).split(".")[0]) if info["computeCap"] else 0
        param_b = estimate_param_billions(self.base_model_id)
        min_full_vram_gb = max(22.0, param_b * 2.4)
        use_4bit = torch.cuda.is_available() and vram_gb < min_full_vram_gb

        resolved_source = resolve_model_source(self.active_model_path)
        self.port = _find_free_port()
        cmd = [
            self.plot_python or sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            resolved_source,
            "--served-model-name",
            self.active_model_key or self.base_model_id,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--max-model-len",
            str(self.max_model_len),
            "--enable-prefix-caching",
            "--trust-remote-code",
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
        ]

        if self.plot_python:
            cmd.extend(["--max-num-seqs", str(self.plot_slots), "--enforce-eager"])
        elif not self.active_model_key:
            cmd.extend(["--enable-lora", "--max-lora-rank", "128", "--max-loras", "8"])

        dtype_str = "bfloat16" if cc_major >= 8 else "float16"
        cmd.extend(["--dtype", dtype_str])

        vllm_quant = os.environ.get("EDDA_VLLM_QUANT", os.environ.get("EDDA_INFER_QUANT", "auto")).strip().lower()
        if vllm_quant == "fp8":
            cmd.extend(["--quantization", "fp8"])
            self.precision_mode = f"vllm-fp8-{dtype_str}"
        elif vllm_quant in ("bf16", "fp16", "none"):
            self.precision_mode = f"vllm-{dtype_str}"
        elif vllm_quant == "4bit" or use_4bit:
            cmd.extend(["--quantization", "bitsandbytes", "--load-format", "bitsandbytes"])
            self.precision_mode = f"vllm-4bit-{dtype_str}"
        else:
            self.precision_mode = f"vllm-{dtype_str}"

        env = os.environ.copy()
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "False" if self.plot_python else "True"
        if self.plot_python:
            env.pop("PYTHONPATH", None)
            env["PATH"] = str(Path(self.plot_python).parent) + os.pathsep + env.get("PATH", "")
            env["VIRTUAL_ENV"] = str(Path(self.plot_python).parent.parent)
            env["VLLM_NO_USAGE_STATS"] = "1"
            env["VLLM_LOGGING_LEVEL"] = "WARNING"
            env["HF_HUB_OFFLINE"] = "1"

        print(f"[Edda Infer:vllm] Launching vLLM server on 127.0.0.1:{self.port} ({self.active_model_path})...", flush=True)
        self.proc = subprocess.Popen(cmd, env=env)
        self.loaded_loras = {}

        # Wait up to 300s for vLLM /health
        deadline = time.time() + 300
        health_url = f"http://127.0.0.1:{self.port}/health"
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM 子进程启动失败（退出码 {self.proc.returncode}），请检查显存或改用 --engine transformers")
            try:
                with urllib.request.urlopen(health_url, timeout=3) as resp:
                    if resp.status == 200:
                        print(f"[Edda Infer:vllm] Ready ({self.precision_mode}, Prefix Caching ON).", flush=True)
                        return
            except Exception:
                time.sleep(2.0)
        self._stop_vllm_unlocked()
        raise TimeoutError("vLLM 服务启动超时（300s）")

    def _stop_vllm_unlocked(self) -> None:
        if self.proc is not None:
            print("[Edda Infer:vllm] Stopping vLLM subprocess to reclaim 100% GPU VRAM...", flush=True)
            try:
                self.proc.terminate()
                self.proc.wait(timeout=15)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
            self.proc = None
        self.port = None
        self.loaded_loras = {}
        self.precision_mode = "unloaded"

    def load(self) -> None:
        with self.gpu_lock:
            if self.is_loaded():
                return
            self._start_vllm_unlocked()

    def unload(self) -> None:
        with self.gpu_lock:
            self._stop_vllm_unlocked()

    def switch_model(
        self,
        target_base_model: str,
        local_full_dir: Optional[Path] = None,
        full_key: Optional[str] = None,
    ) -> None:
        with self.gpu_lock:
            self._stop_vllm_unlocked()
            self.base_model_id = target_base_model
            if local_full_dir is not None:
                self.active_model_path = str(local_full_dir)
                self.active_model_key = full_key
            else:
                self.active_model_path = target_base_model
                self.active_model_key = None
            self._start_vllm_unlocked()

    def mount_adapter(self, adapter_key: str, local_dir: Path) -> List[str]:
        with self.gpu_lock:
            if not self.is_loaded():
                raise RuntimeError("vLLM server is not running")
            path_str = str(local_dir)
            if adapter_key in self.loaded_loras and self.loaded_loras[adapter_key] == path_str:
                return list(self.loaded_loras.keys())

            url = f"http://127.0.0.1:{self.port}/v1/load_lora_adapter"
            payload = json.dumps({"lora_name": adapter_key, "lora_path": path_str}).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    resp.read()
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"vLLM 动态挂载 LoRA 失败 ({exc.code}): {err_body}") from exc

            self.loaded_loras[adapter_key] = path_str
            return list(self.loaded_loras.keys())

    def _ensure_scaled_lora_mounted(self, adapter_key: str, scale: float) -> str:
        """
        vLLM's OpenAI API does not accept per-request LoRA scaling, so when lora_scale != 1.0
        we materialize a lightweight symlinked wrapper directory whose adapter_config.json has
        lora_alpha = base_alpha * scale and mount it dynamically as `<adapter_key>__s<pct>`.
        """
        eff = max(0.05, min(1.5, float(scale)))
        if abs(eff - 1.0) <= 0.02:
            return adapter_key
        src_path_str = self.loaded_loras.get(adapter_key)
        if not src_path_str:
            return adapter_key
        pct = int(round(eff * 100))
        scaled_key = f"{adapter_key}__s{pct}"
        if scaled_key in self.loaded_loras:
            return scaled_key

        src_dir = Path(src_path_str)
        cfg_file = src_dir / "adapter_config.json"
        if not cfg_file.is_file():
            return adapter_key

        scaled_dir = src_dir.parent / "_scaled" / scaled_key
        scaled_dir.mkdir(parents=True, exist_ok=True)
        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            base_alpha = float(cfg.get("lora_alpha", cfg.get("r", 16)))
            cfg["lora_alpha"] = round(base_alpha * eff, 4)
            (scaled_dir / "adapter_config.json").write_text(
                json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            for child in src_dir.iterdir():
                if child.name == "adapter_config.json":
                    continue
                dest = scaled_dir / child.name
                if dest.exists() or dest.is_symlink():
                    dest.unlink()
                os.symlink(child.resolve(), dest)
            self.mount_adapter(scaled_key, scaled_dir)
            print(
                f"[Edda Infer:vllm] Mounted scaled LoRA '{scaled_key}' (scale={eff:.2f}, alpha={cfg['lora_alpha']}).",
                flush=True,
            )
            return scaled_key
        except Exception as exc:
            print(f"[Edda Infer:vllm] Scaled LoRA '{scaled_key}' fallback to 1.0 ({exc}).", flush=True)
            return adapter_key

    def stream_chat(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        max_tokens: int,
        enable_thinking: bool,
        stop_event: threading.Event,
        on_chunk: Callable[[str], None],
        top_k: int = 0,
        min_p: float = 0.06,
        presence_penalty: float = 0.15,
        dry_multiplier: float = 0.8,
        lora_scale: float = 1.0,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        del dry_multiplier  # vLLM OpenAI API does not expose DRY; guarded via min_p + gentle presence_penalty
        if not self.is_loaded():
            raise RuntimeError("vLLM server is not running")

        eff_lora_scale = max(0.0, min(1.5, float(lora_scale if lora_scale is not None else 1.0)))
        actual_lora_scale = 0.0
        if model_id in self.loaded_loras:
            if eff_lora_scale <= 0.01:
                served_model = self.active_model_key or self.base_model_id
                actual_lora_scale = 0.0
            else:
                served_model = self._ensure_scaled_lora_mounted(model_id, eff_lora_scale)
                actual_lora_scale = 1.0 if served_model == model_id else eff_lora_scale
        else:
            served_model = self.active_model_key or self.base_model_id
            actual_lora_scale = 1.0

        body: Dict[str, Any] = {
            "model": served_model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": max(0.0, min(float(temperature), 2.0)),
            "top_p": max(0.1, min(float(top_p), 1.0)),
            "max_tokens": max(16, min(int(max_tokens), 8192)),
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        if top_k and int(top_k) > 0:
            body["top_k"] = max(1, min(int(top_k), 200))
        else:
            body["top_k"] = -1
        if seed is not None:
            body["seed"] = seed
        if min_p and float(min_p) > 0.0:
            body["min_p"] = round(max(0.0, min(0.5, float(min_p))), 4)
        # Never inject unbounded frequency_penalty in vLLM (it destroys Chinese punctuation/names in 2K+ chapters)
        if presence_penalty and float(presence_penalty) > 0.0:
            body["presence_penalty"] = round(max(0.0, min(1.5, float(presence_penalty))), 3)
        if repetition_penalty and repetition_penalty > 1.0:
            body["repetition_penalty"] = float(repetition_penalty)

        url = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )

        in_think = False
        finish_reason = "stop"
        completion_tokens = 0
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw_line in resp:
                if stop_event.is_set():
                    finish_reason = "abort"
                    break
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    parsed = json.loads(data_str)
                except Exception:
                    continue
                usage = parsed.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                    completion_tokens = int(usage["completion_tokens"])
                choice = (parsed.get("choices") or [{}])[0]
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                content = delta.get("content") or ""
                if reasoning:
                    if not in_think:
                        in_think = True
                        on_chunk("<think>\n")
                    on_chunk(str(reasoning))
                if content:
                    if in_think:
                        in_think = False
                        on_chunk("\n</think>\n")
                    cleaned = _clean_chunk(str(content))
                    if cleaned:
                        on_chunk(cleaned)
        if in_think:
            on_chunk("\n</think>\n")
        return {
            "finishReason": finish_reason,
            "completionTokens": completion_tokens,
            "effectiveLoraScale": actual_lora_scale,
        }


def create_inference_engine(
    engine_type: str = "transformers",
    base_model_id: str = "Qwen/Qwen3-14B",
    max_model_len: int = 24576,
):
    clean = str(engine_type or "transformers").strip().lower()
    if clean == "vllm":
        return VllmInferenceEngine(base_model_id=base_model_id, max_model_len=max_model_len)
    return EddaInferenceEngine(base_model_id=base_model_id, max_model_len=max_model_len)
