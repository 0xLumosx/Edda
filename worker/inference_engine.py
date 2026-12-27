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
    Long-form anti-repetition processor for 2K-8K+ Chinese prose:
    1. Sliding-window presence + frequency compound penalty (last `window_size` generated tokens),
       preventing global vocabulary saturation at 2500-8000 chars while escalating penalty when a
       token repeats inside recent context.
    2. Sliding-window long-phrase N-gram repeat blocker (`ngram_size` tokens ≈ 16-22 Chinese chars
       within last `ngram_window` generated tokens), stopping verbatim dialogue/paragraph loops.
    """
    if penalty <= 0.0 or input_ids.shape[1] <= prompt_len:
        return scores

    gen_ids = input_ids[:, prompt_len:]
    gen_len = gen_ids.shape[1]
    freq_weight = penalty * 0.25
    exempt_set = exempt_ids or set()
    hard_set = hard_exempt_ids or set()
    win = max(32, int(window_size))
    ng_size = int(ngram_size)
    ng_win = max(ng_size * 2, int(ngram_window)) if ng_size >= 4 else 0

    for b in range(gen_ids.shape[0]):
        recent = gen_ids[b, -win:] if gen_len > win else gen_ids[b]
        unique_ids, counts = torch.unique(recent, return_counts=True)
        if exempt_set:
            mask = torch.ones_like(unique_ids, dtype=torch.bool)
            for eid in exempt_set:
                mask &= unique_ids != eid
            unique_ids = unique_ids[mask]
            counts = counts[mask]
        if unique_ids.numel() > 0:
            extra_repeats = torch.clamp(counts - 1, min=0, max=6).to(scores.dtype)
            delta = penalty + freq_weight * extra_repeats
            scores[b, unique_ids] = scores[b, unique_ids] - delta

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
        self.gpu_lock = threading.Lock()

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
        # Never penalize newlines or core Chinese punctuation so paragraph breaks and sentence endings stay natural.
        for sym in ("\n", "\n\n", "\r\n", "。", "，", "、", "：", "“", "”", "？", "！"):
            try:
                ids = self.tokenizer.encode(sym, add_special_tokens=False)
                if len(ids) == 1:
                    exempt.add(ids[0])
            except Exception:
                pass
        return exempt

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
        top_k: int = 20,
        presence_penalty: float = 0.6,
        lora_scale: float = 1.0,
    ) -> None:
        from transformers import (
            LogitsProcessor,
            LogitsProcessorList,
            StoppingCriteria,
            StoppingCriteriaList,
            TextIteratorStreamer,
        )

        class _EventStop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                return stop_event.is_set()

        class _PresencePenaltyProcessor(LogitsProcessor):
            def __init__(self, penalty: float, prompt_len: int, exempt_ids: set, hard_exempt_ids: set):
                self.penalty = float(penalty)
                self.prompt_len = max(0, int(prompt_len))
                self.exempt_ids = exempt_ids
                self.hard_exempt_ids = hard_exempt_ids

            def __call__(self, input_ids, scores):
                return _apply_anti_repetition_scores(
                    input_ids,
                    scores,
                    self.penalty,
                    self.prompt_len,
                    exempt_ids=self.exempt_ids,
                    hard_exempt_ids=self.hard_exempt_ids,
                )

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

            prefilled_think = prompt_text.rstrip().endswith("<think>")
            inputs = self.tokenizer(
                [prompt_text],
                return_tensors="pt",
                truncation=True,
                max_length=self.max_model_len,
            )
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            prompt_len = int(inputs["input_ids"].shape[1])

            streamer = TextIteratorStreamer(
                self.tokenizer,
                skip_prompt=True,
                skip_special_tokens=False,
            )

            do_sample = temperature > 0.01
            gen_kwargs: Dict[str, Any] = {
                **inputs,
                "max_new_tokens": max(16, min(int(max_tokens), 8192)),
                "do_sample": do_sample,
                "streamer": streamer,
                "stopping_criteria": StoppingCriteriaList([_EventStop()]),
                "pad_token_id": self.tokenizer.eos_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = max(0.05, min(float(temperature), 2.0))
                gen_kwargs["top_p"] = max(0.1, min(float(top_p), 1.0))
                if top_k and int(top_k) > 0:
                    gen_kwargs["top_k"] = max(1, min(int(top_k), 200))
            if repetition_penalty and repetition_penalty > 1.0:
                gen_kwargs["repetition_penalty"] = float(repetition_penalty)

            eff_presence = max(0.0, min(2.0, float(presence_penalty or 0.0)))
            if eff_presence > 0.0:
                exempt_ids = self._collect_presence_exempt_ids()
                hard_exempt_ids = self._collect_hard_exempt_ids()
                gen_kwargs["logits_processor"] = LogitsProcessorList(
                    [_PresencePenaltyProcessor(eff_presence, prompt_len, exempt_ids, hard_exempt_ids)]
                )

            eff_lora_scale = max(0.0, min(1.5, float(lora_scale if lora_scale is not None else 1.0)))
            gen_error: List[Exception] = []

            def run_gen():
                scaled_adapter = None
                try:
                    if self.has_peft_wrapper:
                        if model_id in self.loaded_loras and eff_lora_scale > 0.001:
                            self.model.set_adapter(model_id)
                            self._apply_adapter_scale(model_id, eff_lora_scale)
                            scaled_adapter = model_id
                            with torch.inference_mode():
                                self.model.generate(**gen_kwargs)
                        else:
                            with self.model.disable_adapter(), torch.inference_mode():
                                self.model.generate(**gen_kwargs)
                    else:
                        with torch.inference_mode():
                            self.model.generate(**gen_kwargs)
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
                    break
                cleaned = _clean_chunk(text)
                if cleaned:
                    on_chunk(cleaned)

            thread.join(timeout=10)
            if gen_error:
                raise gen_error[0]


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
        self.port: Optional[int] = None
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
            sys.executable,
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
            os.environ.get("EDDA_VLLM_GPU_UTIL", "0.88"),
        ]

        if not self.active_model_key:
            cmd.extend(["--enable-lora", "--max-lora-rank", "64", "--max-loras", "4"])

        dtype_str = "bfloat16" if cc_major >= 8 else "float16"
        cmd.extend(["--dtype", dtype_str])

        if use_4bit:
            cmd.extend(["--quantization", "bitsandbytes", "--load-format", "bitsandbytes"])
            self.precision_mode = f"vllm-4bit-{dtype_str}"
        else:
            self.precision_mode = f"vllm-{dtype_str}"

        env = os.environ.copy()
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"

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
        top_k: int = 20,
        presence_penalty: float = 0.6,
        lora_scale: float = 1.0,
    ) -> None:
        del lora_scale  # vLLM OpenAI API does not support per-request adapter alpha scaling
        if not self.is_loaded():
            raise RuntimeError("vLLM server is not running")

        served_model = model_id if model_id in self.loaded_loras else (self.active_model_key or self.base_model_id)
        body: Dict[str, Any] = {
            "model": served_model,
            "messages": messages,
            "stream": True,
            "temperature": max(0.0, min(float(temperature), 2.0)),
            "top_p": max(0.1, min(float(top_p), 1.0)),
            "max_tokens": max(16, min(int(max_tokens), 8192)),
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        if top_k and int(top_k) > 0:
            body["top_k"] = max(1, min(int(top_k), 200))
        if presence_penalty and float(presence_penalty) > 0.0:
            eff_p = max(0.0, min(2.0, float(presence_penalty)))
            body["presence_penalty"] = eff_p
            body["frequency_penalty"] = round(min(1.0, eff_p * 0.25), 3)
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
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw_line in resp:
                if stop_event.is_set():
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
                delta = (parsed.get("choices") or [{}])[0].get("delta") or {}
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


def create_inference_engine(
    engine_type: str = "transformers",
    base_model_id: str = "Qwen/Qwen3-14B",
    max_model_len: int = 24576,
):
    clean = str(engine_type or "transformers").strip().lower()
    if clean == "vllm":
        return VllmInferenceEngine(base_model_id=base_model_id, max_model_len=max_model_len)
    return EddaInferenceEngine(base_model_id=base_model_id, max_model_len=max_model_len)
