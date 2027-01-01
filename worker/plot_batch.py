"""Bounded, independent text generation for SFT extraction only."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import threading
import time
import urllib.request


def wait_for_gpu_memory(fraction, interrupted, timeout=10.0):
    """Check the visible device against the same memory budget vLLM will require."""
    import torch
    if not torch.cuda.is_available():
        return
    cuda = torch.cuda
    cuda.synchronize()
    deadline = time.monotonic() + timeout
    while not interrupted():
        gc.collect()
        cuda.empty_cache()
        free, total = cuda.mem_get_info()
        required = int(total * fraction)
        if free >= required:
            return
        if time.monotonic() >= deadline:
            raise MemoryError(f"free={free >> 20}MiB required={required >> 20}MiB")
        time.sleep(0.5)


def _sampling(msg):
    return (float(msg.get("temperature", 0.35)), float(msg.get("topP", 0.9)),
            float(msg.get("repetitionPenalty", 1.02)))


def _tokens(msg):
    return min(8192, max(16, int(msg.get("maxTokens", 1200))))


def native_generate(engine, items):
    """One left-padded forward pass per decoding step. Never join book texts."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    tokenizer = engine.tokenizer
    prompts = []
    for msg, stop in items:
        chat = tokenizer.apply_chat_template(msg["messages"], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        prompts.append(tokenizer.encode(chat, add_special_tokens=False, truncation=False))
    limits = [_tokens(msg) for msg, _ in items]
    width = max(map(len, prompts))
    if width + max(limits) > engine.max_model_len:
        raise ValueError("提炼提示与输出预算超过推理窗口，未截短原文")
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    device = engine.model.device
    inputs = torch.tensor([[pad] * (width-len(row)) + row for row in prompts], dtype=torch.long, device=device)
    masks = torch.tensor([[0] * (width-len(row)) + [1] * len(row) for row in prompts],
                         dtype=torch.long, device=device)

    class StopRows(StoppingCriteria):
        def __init__(self):
            self.flags = (False,) * len(items)
            self.mask = torch.zeros(len(items), dtype=torch.bool, device=device)

        def __call__(self, input_ids, scores, **kwargs):
            n = input_ids.shape[1] - width
            flags = tuple(event.is_set() or n >= limit for (_, event), limit in zip(items, limits))
            if flags != self.flags:
                self.flags = flags
                self.mask = torch.tensor(flags, dtype=torch.bool, device=device)
            return self.mask

    temperature, top_p, penalty = _sampling(items[0][0])
    options = dict(do_sample=temperature > 0, repetition_penalty=penalty)
    if temperature > 0:
        options.update(temperature=temperature, top_p=top_p, top_k=0)
    # No writing-only DRY pass, streaming callbacks or per-token CPU copies.
    scope = engine.model.disable_adapter() if engine.has_peft_wrapper else nullcontext()
    with scope, torch.inference_mode():
        output = engine.model.generate(input_ids=inputs, attention_mask=masks, max_new_tokens=max(limits),
                                       pad_token_id=pad, stopping_criteria=StoppingCriteriaList([StopRows()]),
                                       **options)
    ids = output[:, width:].tolist()
    if len(ids) != len(items):
        raise RuntimeError("提炼批次的返回数量不符")
    eos = getattr(engine.model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
    endings = set(eos if isinstance(eos, (list, tuple)) else [eos])
    result = []
    for row, limit in zip(ids, limits):
        end = next((k for k, v in enumerate(row[:limit]) if v in endings), None)
        content = tokenizer.decode(row[:end if end is not None else limit],
                                   skip_special_tokens=False, clean_up_tokenization_spaces=False)
        result.append((content, "stop" if end is not None else "length"))
    return result


def vllm_generate(engine, msg, stop):
    """Separate HTTP requests let the resident vLLM scheduler replace finished rows."""
    temperature, top_p, penalty = _sampling(msg)
    payload = dict(model=engine.active_model_key or engine.base_model_id, messages=msg["messages"],
                   stream=False, max_tokens=_tokens(msg), temperature=temperature, top_p=top_p,
                   top_k=-1, min_p=0, repetition_penalty=penalty, presence_penalty=0,
                   chat_template_kwargs={"enable_thinking": False}, response_format={"type": "json_object"})
    req = urllib.request.Request(f"http://127.0.0.1:{engine.port}/v1/chat/completions",
                                 data=json.dumps(payload, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    if stop.is_set():
        return "", "abort"
    with urllib.request.urlopen(req, timeout=160) as resp:
        choice = json.load(resp)["choices"][0]
    if stop.is_set():
        return "", "abort"
    return choice["message"]["content"], choice["finish_reason"]


class PlotBatcher:
    """Collect compatible native jobs, or stream independent work to a vLLM pool."""

    def __init__(self, agent):
        self.agent = agent
        self.engine = agent.infer_engine
        self.size = min(8, max(1, int(os.environ.get("EDDA_PLOT_BATCH", "4"))))
        self.python = os.environ.get("EDDA_PLOT_VLLM_PYTHON") if agent.role == "infer" and agent.engine == "transformers" else None
        self.sidecar = None
        self.cond = threading.Condition()
        self.queue = []
        self.thread = None
        self.cooldown = 0.0
        self.retry_at = 0.0
        self.failures = 0
        self.ready = False
        self.yield_requested = False
        self.running = 0
        self.closing = False

    @property
    def backend(self):
        # Capability at registration. Telemetry separately describes the live engine.
        return "vllm" if self.python and not self.retry_at else self.agent.engine

    def runtime(self):
        with self.cond:
            sidecar = self.sidecar
            if sidecar is not None:
                if self.ready and sidecar.is_loaded():
                    return "vllm", sidecar.precision_mode
                return "switching", "unloaded"
            return self.agent.engine, self.engine.precision_mode

    def _defer_retry(self, error):
        with self.cond:
            if self.retry_at:
                return
            self.failures = min(5, self.failures + 1)
            delay = min(300, 30 * (2 ** (self.failures - 1)))
            self.retry_at = time.monotonic() + delay
            details = f" {error}" if isinstance(error, MemoryError) else ""
            print(f"[Edda Plot] {time.strftime('%Y-%m-%d %H:%M:%S')} vLLM failed "
                  f"({type(error).__name__}){details}; retry on bulk work in {delay}s", flush=True)
            self.cond.notify_all()

    def submit(self, msg, event):
        if msg.get("adapterInfo") or msg.get("enableThinking"):
            raise ValueError("剧情提炼只接受关闭思考的独立请求")
        with self.cond:
            self.queue.append((msg, event))
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._serve, name="edda-plots", daemon=True)
                self.thread.start()
            self.cond.notify_all()

    def yield_to_writer(self, purpose="inference"):
        with self.cond:
            print(f"[Edda Plot] {time.strftime('%Y-%m-%d %H:%M:%S')} received {purpose}", flush=True)
            self.yield_requested = self.sidecar is not None
            self.cooldown = time.monotonic()+60
            self.cond.notify_all()

    def close(self):
        with self.cond:
            self.closing = True
            self.cond.notify_all()
        if self.sidecar:
            self.sidecar.unload()

    def _finish(self, item, result=None, error=None, engine="transformers", batch=1):
        msg, event = item
        rid = msg["requestId"]
        if not event.is_set():
            if error:
                self.agent.emit_threadsafe({"type":"infer_error", "requestId":rid, "error":str(error)[:240]})
            else:
                content, reason = result
                if reason == "stop":
                    self.agent.emit_threadsafe({"type":"infer_chunk", "requestId":rid, "content":content})
                self.agent.emit_threadsafe({"type":"infer_done", "requestId":rid, "finishReason":reason,
                                            "plotEngine":engine, "plotBatch":batch})
        self.agent.active_infer_stops.pop(rid, None)
        if not self.agent.active_infer_stops and not self.agent.active_run_id and not self.sidecar:
            self.agent.status = "idle" if self.engine.is_loaded() else "error"

    def _native(self, group):
        import torch
        live = []
        for item in group:
            if item[1].is_set():
                self._finish(item)
            else:
                live.append(item)
        if not live:
            return
        oom = False
        try:
            with self.engine.gpu_lock:
                if not self.engine.is_loaded():
                    self.engine._load_unlocked()
                results = native_generate(self.engine, live)
            for item, result in zip(live, results):
                self._finish(item, result, batch=len(live))
            return
        except (torch.cuda.OutOfMemoryError, ValueError) as exc:
            if len(live) == 1:
                self._finish(live[0], error=exc)
                return
            oom = isinstance(exc, torch.cuda.OutOfMemoryError)
        except Exception as exc:
            for item in live:
                self._finish(item, error=exc)
            return
        # Reclaim the failed generation's tensors outside the exception scope.
        if oom:
            gc.collect()
            torch.cuda.empty_cache()
            self.size = min(self.size, max(1, len(live)//2))
        cut = len(live)//2
        self._native(live[:cut])
        self._native(live[cut:])

    def _vllm_job(self, engine, item, concurrency):
        try:
            result = vllm_generate(engine, *item)
        except Exception as exc:
            if engine is self.sidecar and not self.closing and not item[1].is_set():
                # A service may pass /health but reject a generation. Drain
                # accepted jobs and replay only the failed row locally.
                with self.cond:
                    self._defer_retry(exc)
                    msg, event = item
                    # Even a long drain must not resend this request via vLLM.
                    item = (dict(msg, bulk=False), event)
                    self.queue.insert(0, item)
            else:
                self._finish(item, error=exc)
        else:
            with self.cond:
                if not self.retry_at:
                    self.failures = 0
            self._finish(item, result, engine="vllm", batch=concurrency)
        finally:
            with self.cond:
                self.running -= 1
                self.cond.notify_all()

    def _feed(self, engine):
        # A slot is recycled as soon as that individual response returns.
        slots = engine.plot_slots if engine is self.sidecar else self.size
        with ThreadPoolExecutor(max_workers=slots, thread_name_prefix="edda-vllm") as pool:
            with self.cond:
                while not self.closing:
                    if engine is self.sidecar and (self.retry_at or self.yield_requested):
                        break
                    if self.queue and self.running < slots:
                        self.running += 1
                        pool.submit(self._vllm_job, engine, self.queue.pop(0), self.running)
                    elif self.running:
                        self.cond.wait()
                    elif engine is not self.sidecar:
                        break
                    else:
                        # A book boundary or a slow reviewer must not unload the model.
                        if not self.agent.active_infer_stops:
                            self.agent.status = "idle"
                        self.cond.wait()

    def _bulk(self):
        # A 24 GB card cannot host two full KV caches. While the sidecar has
        # the GPU, a writing request wakes _feed and waits on this same lock.
        from inference_engine import VllmInferenceEngine
        engine = self.engine
        with engine.gpu_lock:
            mounts = engine.loaded_loras.copy()
            with self.cond:
                if self.closing or self.cooldown > time.monotonic():
                    return
                self.retry_at = 0.0
                self.yield_requested = False
                self.sidecar = VllmInferenceEngine(engine.base_model_id, min(8192, engine.max_model_len))
            self.sidecar.active_model_path = engine.active_model_path
            self.sidecar.active_model_key = engine.active_model_key
            self.sidecar.plot_python = self.python
            # The dedicated scheduler can admit both windows of the native
            # batch without padding them to the longest sequence.
            self.sidecar.plot_slots = min(8, 2*self.size)
            try:
                engine._unload_unlocked()
                wait_for_gpu_memory(self.sidecar.gpu_memory_utilization,
                                    lambda: self.closing or self.yield_requested)
                if self.closing or self.yield_requested:
                    return
                self.sidecar.load()
                self.ready = True
                self._feed(self.sidecar)
            except Exception as exc:
                # A failed local startup cannot redirect a manuscript to a hosted API.
                self._defer_retry(exc)
            finally:
                self.ready = False
                self.sidecar.unload()
                with self.cond:
                    self.sidecar = None
                    if self.yield_requested:
                        self.cooldown = time.monotonic()+60
                    self.yield_requested = False
                if not self.closing:
                    # The queue remains available during the return to writing.
                    self.agent.status = "inferring"
                    engine._load_unlocked()
                    for key, path in mounts.items():
                        engine.mount_adapter(key, Path(path))
                    self.agent.status = "inferring" if self.agent.active_infer_stops else "idle"
                    self.agent._emit_telemetry_now()

    def _serve(self):
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.queue or self.closing)
                if self.closing:
                    return
                first = self.queue[0]
            try:
                if self.agent.engine == "vllm":
                    self.engine.load()
                    self._feed(self.engine)
                elif (self.python and first[0].get("bulk") and not first[1].is_set()
                      and max(self.cooldown, self.retry_at) <= time.monotonic()):
                    self._bulk()
                else:
                    with self.cond:
                        self.cond.wait_for(lambda: len(self.queue)>=self.size, timeout=0.045)
                        # Group equal temperatures. Cap output separately for each row.
                        group = [item for item in self.queue if _sampling(item[0]) == _sampling(first[0])][:self.size]
                        for item in group:
                            self.queue.remove(item)
                    self._native(group)
            except Exception as exc:
                with self.cond:
                    failed, self.queue = self.queue, []
                for item in failed:
                    self._finish(item, error=exc)
