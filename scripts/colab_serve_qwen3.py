#!/usr/bin/env python3
"""
Bragi Remote Inference Server for Qwen/Qwen3-8B (+ PEFT LoRA hot-switching)
Runs on Google Colab GPU (auto-selects BF16 on >=22GB Ampere+ GPUs, or 4-bit NF4 on T4 15GB).
Exposes OpenAI-compatible endpoints:
  - GET  /v1/models
  - POST /v1/chat/completions (supports SSE stream=true, chat_template_kwargs.enable_thinking, LoRA selection)
"""

import argparse
import asyncio
import json
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)


class EventStoppingCriteria(StoppingCriteria):
    def __init__(self, stop_event: threading.Event):
        self.stop_event = stop_event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return self.stop_event.is_set()


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "Qwen/Qwen3-8B"
    messages: List[ChatMessage]
    stream: bool = False
    temperature: float = 0.8
    top_p: float = 0.9
    max_tokens: int = 2048
    repetition_penalty: Optional[float] = 1.05
    chat_template_kwargs: Optional[Dict[str, Any]] = None


class BragiEngine:
    def __init__(self, model_id: str, lora_specs: List[str], max_model_len: int = 8192):
        self.base_model_id = model_id
        self.max_model_len = max_model_len
        self.loaded_loras: Dict[str, str] = {}
        self.has_peft_wrapper = False
        self.gpu_lock = threading.Lock()

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
        print(f"[Bragi Engine] GPU={gpu_name} | VRAM={vram_gb:.1f}GB | CC={cc_major}.x", flush=True)
        print(f"[Bragi Engine] Loading tokenizer: {model_id}", flush=True)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        use_4bit = torch.cuda.is_available() and vram_gb < 22.0
        compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16

        load_kwargs: Dict[str, Any] = {
            "device_map": "auto",
            "low_cpu_mem_usage": True,
        }

        if use_4bit:
            print("[Bragi Engine] Using 4-bit NF4 quantization (bitsandbytes) for <=16GB GPU...", flush=True)
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            load_kwargs["dtype"] = compute_dtype
        else:
            print(f"[Bragi Engine] Using full precision {compute_dtype}...", flush=True)
            load_kwargs["dtype"] = compute_dtype

        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        except TypeError:
            # Fallback for older transformers expecting torch_dtype
            dt = load_kwargs.pop("dtype", compute_dtype)
            load_kwargs["torch_dtype"] = dt
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

        self.model.eval()
        self.precision_mode = "4bit-nf4-fp16" if use_4bit else str(compute_dtype).replace("torch.", "")

        if lora_specs:
            from peft import PeftModel

            for spec in lora_specs:
                if "=" not in spec:
                    continue
                name, path = spec.split("=", 1)
                name, path = name.strip(), path.strip()
                if not name or not path:
                    continue
                print(f"[Bragi Engine] Mounting LoRA adapter '{name}' from {path}...", flush=True)
                if not self.has_peft_wrapper:
                    self.model = PeftModel.from_pretrained(self.model, path, adapter_name=name)
                    self.has_peft_wrapper = True
                else:
                    self.model.load_adapter(path, adapter_name=name)
                self.loaded_loras[name] = path

        print(
            f"[Bragi Engine] Model READY ({self.precision_mode}). "
            f"Base='{self.base_model_id}', LoRAs={list(self.loaded_loras.keys())}",
            flush=True,
        )

    def list_models(self) -> List[Dict[str, Any]]:
        now = int(time.time())
        models = [
            {
                "id": self.base_model_id,
                "object": "model",
                "created": now,
                "owned_by": f"bragi-colab ({self.precision_mode})",
                "parent": None,
                "max_model_len": self.max_model_len,
            }
        ]
        for lora_name in self.loaded_loras:
            models.append(
                {
                    "id": lora_name,
                    "object": "model",
                    "created": now,
                    "owned_by": "bragi-peft-lora",
                    "parent": self.base_model_id,
                    "max_model_len": self.max_model_len,
                }
            )
        return models

    def prepare_inputs(self, req: ChatCompletionRequest) -> tuple[Dict[str, torch.Tensor], bool]:
        messages = [{"role": m.role, "content": m.content} for m in req.messages]
        enable_thinking = True
        if req.chat_template_kwargs and "enable_thinking" in req.chat_template_kwargs:
            enable_thinking = bool(req.chat_template_kwargs["enable_thinking"])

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
        return {k: v.to(self.model.device) for k, v in inputs.items()}, prefilled_think

    def _run_generate(
        self,
        req: ChatCompletionRequest,
        streamer: TextIteratorStreamer,
        stop_event: threading.Event,
        inputs: Dict[str, torch.Tensor],
    ):
        with self.gpu_lock:
            try:
                do_sample = req.temperature > 0.01
                gen_kwargs: Dict[str, Any] = {
                    **inputs,
                    "max_new_tokens": max(16, min(req.max_tokens, 6144)),
                    "do_sample": do_sample,
                    "streamer": streamer,
                    "stopping_criteria": StoppingCriteriaList([EventStoppingCriteria(stop_event)]),
                    "pad_token_id": self.tokenizer.eos_token_id,
                }
                if do_sample:
                    gen_kwargs["temperature"] = max(0.05, min(req.temperature, 2.0))
                    gen_kwargs["top_p"] = max(0.1, min(req.top_p, 1.0))
                if req.repetition_penalty and req.repetition_penalty > 1.0:
                    gen_kwargs["repetition_penalty"] = req.repetition_penalty

                if self.has_peft_wrapper:
                    if req.model in self.loaded_loras:
                        self.model.set_adapter(req.model)
                        with torch.inference_mode():
                            self.model.generate(**gen_kwargs)
                    else:
                        with self.model.disable_adapter(), torch.inference_mode():
                            self.model.generate(**gen_kwargs)
                else:
                    with torch.inference_mode():
                        self.model.generate(**gen_kwargs)
            except Exception as exc:
                print(f"[Bragi Engine] Generation error: {exc}", flush=True)
                streamer.end()


def create_app(engine: BragiEngine) -> FastAPI:
    app = FastAPI(title="Bragi Qwen3-8B OpenAI-Compatible API")

    @app.get("/health")
    async def health():
        return {"status": "ok", "model": engine.base_model_id, "precision": engine.precision_mode}

    @app.get("/v1/models")
    async def list_models():
        return {"object": "list", "data": engine.list_models()}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, request: Request):
        valid_ids = {engine.base_model_id, *engine.loaded_loras.keys()}
        if req.model not in valid_ids:
            raise HTTPException(
                status_code=404,
                detail=f"Model '{req.model}' is not mounted. Loaded models: {sorted(valid_ids)}",
            )

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        inputs, prefilled_think = engine.prepare_inputs(req)

        streamer = TextIteratorStreamer(
            engine.tokenizer,
            skip_prompt=True,
            skip_special_tokens=False,
        )
        eos_markers = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")

        def clean_chunk(txt: str) -> str:
            for marker in eos_markers:
                if marker in txt:
                    txt = txt.replace(marker, "")
            return txt

        stop_event = threading.Event()
        worker = threading.Thread(
            target=engine._run_generate,
            args=(req, streamer, stop_event, inputs),
            daemon=True,
        )
        worker.start()

        if not req.stream:
            chunks = ["<think>\n"] if prefilled_think else []
            for text in streamer:
                cleaned = clean_chunk(text)
                if cleaned:
                    chunks.append(cleaned)
            worker.join(timeout=5)
            full_text = "".join(chunks)
            return JSONResponse(
                {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": req.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": full_text},
                            "finish_reason": "stop",
                        }
                    ],
                }
            )

        async def event_stream():
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()
            if prefilled_think:
                queue.put_nowait("<think>\n")

            def pump():
                try:
                    for text in streamer:
                        if stop_event.is_set():
                            break
                        cleaned = clean_chunk(text)
                        if cleaned:
                            loop.call_soon_threadsafe(queue.put_nowait, cleaned)
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            threading.Thread(target=pump, daemon=True).start()

            try:
                while True:
                    if await request.is_disconnected():
                        stop_event.set()
                        break
                    try:
                        chunk = await asyncio.wait_for(queue.get(), timeout=0.4)
                    except asyncio.TimeoutError:
                        continue
                    if chunk is None:
                        break
                    payload = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": chunk},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

                end_payload = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(end_payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                stop_event.set()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def main():
    parser = argparse.ArgumentParser(description="Bragi Qwen3-8B Inference Server")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument(
        "--lora",
        action="append",
        default=[],
        help="Mount PEFT LoRA adapter as name=/path/to/lora (can repeat)",
    )
    args = parser.parse_args()

    engine = BragiEngine(
        model_id=args.model,
        lora_specs=args.lora,
        max_model_len=args.max_model_len,
    )
    app = create_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
