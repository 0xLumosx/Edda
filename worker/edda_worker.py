#!/usr/bin/env python3
"""
Edda Universal GPU Worker — Outbound reverse-WebSocket agent for Google Colab or any CUDA GPU node.

Features:
- Connects outbound to Edda Control Plane (ws:// or wss://) so no public Colab port is needed.
- Streams real-time GPU telemetry (VRAM, utilization, temp, power) every 2 seconds.
- Supports single-GPU mode (--role both): automatically unloads inference model before training
  to free 100% VRAM, trains LoRA, uploads weights, then reloads inference and hot-mounts the LoRA.
- Supports multi-GPU scaling (--role train or --role infer) when multiple Colab sessions connect.
"""

import argparse
import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

import websockets

from inference_engine import EddaInferenceEngine
from storage_client import download_adapter, download_dataset, upload_adapter

SUBPROC_EVENT_PREFIX = "@@EDDA_EVENT@@"


def ws_to_http_base(ws_url: str) -> str:
    clean = ws_url.split("?", 1)[0]
    if clean.endswith("/ws/worker"):
        clean = clean[: -len("/ws/worker")]
    if clean.startswith("wss://"):
        return "https://" + clean[len("wss://") :]
    if clean.startswith("ws://"):
        return "http://" + clean[len("ws://") :]
    return clean.rstrip("/")


def query_gpu_telemetry() -> Dict[str, Any]:
    """Reads live GPU metrics via nvidia-smi without fragile extra bindings."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).decode("utf-8").strip()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        def _num(val: str) -> Optional[float]:
            if not val or val.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]"):
                return None
            return round(float(val), 1)
        return {
            "gpuUtil": _num(parts[0]) or 0.0,
            "vramUsedMb": _num(parts[1]) or 0.0,
            "vramTotalMb": _num(parts[2]) or 0.0,
            "tempC": _num(parts[3]),
            "powerW": _num(parts[4]),
        }
    except Exception:
        return {"gpuUtil": 0.0, "vramUsedMb": 0.0, "vramTotalMb": 0.0, "tempC": None, "powerW": None}


class EddaWorkerAgent:
    def __init__(
        self,
        server_ws_url: str,
        worker_token: str,
        name: str,
        role: str,
        base_model: str,
        max_model_len: int,
        cache_dir: str,
    ):
        self.server_ws_url = server_ws_url
        self.server_http_url = ws_to_http_base(server_ws_url)
        self.worker_token = worker_token
        self.worker_id = f"wk_{name}_{socket.gethostname()[:12]}".replace(" ", "_")
        self.name = name
        self.role = role
        self.base_model = base_model
        self.cache_root = Path(cache_dir)
        self.cache_root.mkdir(parents=True, exist_ok=True)

        self.infer_engine = EddaInferenceEngine(base_model_id=base_model, max_model_len=max_model_len)
        self.hw = self.infer_engine.hardware_info()

        self.status = "loading_model" if role in ("both", "infer") else "idle"
        self.active_infer_stops: Dict[str, threading.Event] = {}
        self.active_train_stop_flag: Optional[Path] = None
        self.active_run_id: Optional[str] = None

        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.send_queue: Optional[asyncio.Queue] = None

    def emit_threadsafe(self, payload: Dict[str, Any]) -> None:
        if self.loop and self.send_queue:
            self.loop.call_soon_threadsafe(self.send_queue.put_nowait, payload)

    def _preload_inference_bg(self) -> None:
        if self.role not in ("both", "infer"):
            return
        try:
            self.status = "loading_model"
            self.infer_engine.load()
            self.status = "idle"
            self._emit_telemetry_now()
        except Exception as exc:
            print(f"[Edda Worker] Initial inference model load failed: {exc}", flush=True)
            traceback.print_exc()
            self.status = "error"

    def _emit_telemetry_now(self) -> None:
        stats = query_gpu_telemetry()
        self.emit_threadsafe(
            {
                "type": "telemetry",
                "status": self.status,
                "baseModel": self.base_model,
                "precision": self.infer_engine.precision_mode,
                "loadedLoras": list(self.infer_engine.loaded_loras.keys()),
                **stats,
            }
        )

    def _handle_infer_start(self, msg: Dict[str, Any]) -> None:
        req_id = str(msg["requestId"])
        stop_event = threading.Event()
        self.active_infer_stops[req_id] = stop_event

        def worker_fn():
            try:
                if not self.infer_engine.is_loaded():
                    self.status = "loading_model"
                    self.infer_engine.load()

                adapter_info = msg.get("adapterInfo")
                if adapter_info and adapter_info.get("adapterKey"):
                    key = str(adapter_info["adapterKey"])
                    if key not in self.infer_engine.loaded_loras:
                        local_dir = download_adapter(
                            adapter_key=key,
                            storage_type=str(adapter_info.get("storageType", "local")),
                            storage_uri=str(adapter_info.get("storageUri", "")),
                            storage_config=adapter_info.get("storageConfig") or {},
                            server_http_url=self.server_http_url,
                            worker_token=self.worker_token,
                            cache_root=self.cache_root,
                        )
                        self.infer_engine.mount_adapter(key, local_dir)

                self.status = "inferring"
                self.infer_engine.stream_chat(
                    model_id=str(msg.get("model", self.base_model)),
                    messages=msg.get("messages") or [],
                    temperature=float(msg.get("temperature", 0.8)),
                    top_p=float(msg.get("topP", 0.9)),
                    repetition_penalty=float(msg.get("repetitionPenalty", 1.05)),
                    max_tokens=int(msg.get("maxTokens", 2048)),
                    enable_thinking=bool(msg.get("enableThinking", True)),
                    stop_event=stop_event,
                    on_chunk=lambda chunk: self.emit_threadsafe(
                        {"type": "infer_chunk", "requestId": req_id, "content": chunk}
                    ),
                )
                self.emit_threadsafe({"type": "infer_done", "requestId": req_id})
            except Exception as exc:
                traceback.print_exc()
                self.emit_threadsafe(
                    {"type": "infer_error", "requestId": req_id, "error": str(exc)}
                )
            finally:
                self.active_infer_stops.pop(req_id, None)
                if self.active_run_id is None and self.infer_engine.is_loaded():
                    self.status = "idle"
                self._emit_telemetry_now()

        threading.Thread(target=worker_fn, daemon=True).start()

    def _handle_mount_lora(self, msg: Dict[str, Any]) -> None:
        def worker_fn():
            try:
                if not self.infer_engine.is_loaded():
                    return
                key = str(msg["adapterKey"])
                local_dir = download_adapter(
                    adapter_key=key,
                    storage_type=str(msg.get("storageType", "local")),
                    storage_uri=str(msg.get("storageUri", "")),
                    storage_config=msg.get("storageConfig") or {},
                    server_http_url=self.server_http_url,
                    worker_token=self.worker_token,
                    cache_root=self.cache_root,
                )
                self.infer_engine.mount_adapter(key, local_dir)
                self._emit_telemetry_now()
            except Exception as exc:
                print(f"[Edda Worker] mount_lora failed: {exc}", flush=True)

        threading.Thread(target=worker_fn, daemon=True).start()

    def _handle_train_start(self, msg: Dict[str, Any]) -> None:
        run_id = str(msg["runId"])
        dataset_id = str(msg["datasetId"])
        dataset_format = str(msg.get("datasetFormat", "alpaca"))
        base_model = str(msg.get("baseModel", self.base_model))
        adapter_key = str(msg["adapterKey"])
        config = msg.get("config") or {}
        storage_config = msg.get("storageConfig") or {}

        run_dir = self.cache_root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        stop_flag = run_dir / "stop.flag"
        if stop_flag.exists():
            stop_flag.unlink()
        self.active_train_stop_flag = stop_flag
        self.active_run_id = run_id
        self.status = "training"

        def log(line: str):
            print(f"[Edda Worker] {line}", flush=True)
            self.emit_threadsafe({"type": "train_log", "runId": run_id, "line": line})

        def worker_fn():
            adapter_out_dir = self.cache_root / "loras" / adapter_key
            try:
                # Abort any running inference and unload base model on shared GPU nodes
                for ev in list(self.active_infer_stops.values()):
                    ev.set()
                if self.role == "both" and self.infer_engine.is_loaded():
                    log("[Worker] Unloading inference model to reclaim 100% VRAM for LoRA training...")
                    self.infer_engine.unload()

                ds_path = run_dir / f"{dataset_id}.jsonl"
                log(f"[Worker] Downloading dataset {dataset_id} from Edda Control Plane...")
                download_dataset(dataset_id, self.server_http_url, self.worker_token, ds_path)

                if adapter_out_dir.exists():
                    shutil.rmtree(adapter_out_dir, ignore_errors=True)

                # Run LoRA training in an isolated child subprocess so OS kernel guarantees 100% VRAM release on exit
                job_spec_path = run_dir / "job.json"
                job_spec_path.write_text(
                    json.dumps(
                        {
                            "runId": run_id,
                            "datasetPath": str(ds_path),
                            "datasetFormat": dataset_format,
                            "baseModel": base_model,
                            "config": config,
                            "outputDir": str(adapter_out_dir),
                            "stopFlagPath": str(stop_flag),
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

                runner_path = Path(__file__).resolve().parent / "trainer_subprocess.py"
                proc = subprocess.Popen(
                    [sys.executable, "-u", str(runner_path), str(job_spec_path)],
                    cwd=str(Path(__file__).resolve().parent),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )

                subproc_result: Optional[Dict[str, Any]] = None
                subproc_error: Optional[str] = None
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    marker_idx = line.find(SUBPROC_EVENT_PREFIX)
                    if marker_idx != -1:
                        try:
                            ev_obj = json.loads(line[marker_idx + len(SUBPROC_EVENT_PREFIX) :])
                            if ev_obj.get("type") == "_subproc_result":
                                if ev_obj.get("ok"):
                                    subproc_result = ev_obj.get("result") or {}
                                else:
                                    subproc_error = str(ev_obj.get("error") or "Training failed")
                            else:
                                self.emit_threadsafe(ev_obj)
                        except Exception:
                            pass
                    elif line.strip():
                        print(f"[Train Subproc] {line}", flush=True)

                rc = proc.wait()
                if subproc_error or rc != 0 or subproc_result is None:
                    raise RuntimeError(subproc_error or f"Training subprocess exited with code {rc}")
                result = subproc_result

                def on_bg_synced(st_type: str, st_uri: str, sz_mb: float):
                    self.emit_threadsafe(
                        {
                            "type": "adapter_synced",
                            "adapterKey": adapter_key,
                            "storageType": st_type,
                            "storageUri": st_uri,
                            "sizeMb": sz_mb,
                        }
                    )

                storage_type, storage_uri, size_mb = upload_adapter(
                    adapter_dir=adapter_out_dir,
                    adapter_key=adapter_key,
                    storage_config=storage_config,
                    server_http_url=self.server_http_url,
                    worker_token=self.worker_token,
                    log_fn=log,
                    on_bg_synced=on_bg_synced,
                )
                log(f"[Storage] LoRA '{adapter_key}' ({size_mb} MB) ready -> {storage_uri}")

                # Reload inference engine (100% clean VRAM!) & immediately hot-mount the newly trained LoRA
                loaded_loras = []
                if self.role == "both":
                    log("[Worker] Reloading inference model & hot-mounting trained LoRA...")
                    self.status = "loading_model"
                    self._emit_telemetry_now()
                    self.infer_engine.load()
                    if base_model == self.base_model:
                        loaded_loras = self.infer_engine.mount_adapter(adapter_key, adapter_out_dir)
                    log(f"[Worker] Inference restored. Mounted LoRAs: {loaded_loras}")

                self.status = "idle"
                self.active_run_id = None
                self.active_train_stop_flag = None
                self.emit_threadsafe(
                    {
                        "type": "train_stopped" if result.get("stopped") else "train_complete",
                        "runId": run_id,
                        "adapterKey": adapter_key,
                        "storageType": storage_type,
                        "storageUri": storage_uri,
                        "finalLoss": result.get("finalLoss"),
                        "sizeMb": size_mb,
                        "loadedLoras": loaded_loras,
                    }
                )
                self._emit_telemetry_now()
            except Exception as exc:
                err_text = f"{type(exc).__name__}: {exc}"
                print(f"[Edda Worker] Training failed: {err_text}", flush=True)
                traceback.print_exc()
                log(f"[Error] {err_text}")

                if self.role == "both" and not self.infer_engine.is_loaded():
                    try:
                        self.status = "loading_model"
                        self.infer_engine.load()
                    except Exception:
                        pass

                self.status = "idle"
                self.active_run_id = None
                self.active_train_stop_flag = None
                self.emit_threadsafe(
                    {"type": "train_failed", "runId": run_id, "error": err_text}
                )
                self._emit_telemetry_now()

        threading.Thread(target=worker_fn, daemon=True).start()

    async def run_forever(self) -> None:
        self.loop = asyncio.get_running_loop()
        if self.role in ("both", "infer"):
            threading.Thread(target=self._preload_inference_bg, daemon=True).start()

        sep = "&" if "?" in self.server_ws_url else "?"
        connect_url = f"{self.server_ws_url}{sep}token={self.worker_token}"
        backoff = 2

        while True:
            try:
                print(f"[Edda Worker] Connecting to {self.server_ws_url} as '{self.name}' ({self.role})...", flush=True)
                async with websockets.connect(
                    connect_url,
                    ping_interval=30,
                    ping_timeout=90,
                    max_size=16 * 1024 * 1024,
                ) as ws:
                    backoff = 2
                    self.send_queue = asyncio.Queue()

                    await ws.send(
                        json.dumps(
                            {
                                "type": "register",
                                "workerId": self.worker_id,
                                "name": self.name,
                                "role": self.role,
                                "gpuName": self.hw["gpuName"],
                                "vramTotalMb": self.hw["vramTotalMb"],
                                "computeCap": self.hw["computeCap"],
                                "baseModel": self.base_model,
                                "precision": self.infer_engine.precision_mode,
                                "status": self.status,
                                "loadedLoras": list(self.infer_engine.loaded_loras.keys()),
                            },
                            ensure_ascii=False,
                        )
                    )
                    print(f"[Edda Worker] Registered on Control Plane ({self.hw['gpuName']}).", flush=True)

                    async def sender_loop():
                        while True:
                            item = await self.send_queue.get()
                            await ws.send(json.dumps(item, ensure_ascii=False))

                    async def telemetry_loop():
                        while True:
                            self._emit_telemetry_now()
                            await asyncio.sleep(2.0)

                    async def receiver_loop():
                        async for raw in ws:
                            msg = json.loads(raw)
                            mtype = msg.get("type")
                            if mtype == "infer_start":
                                self._handle_infer_start(msg)
                            elif mtype == "infer_abort":
                                ev = self.active_infer_stops.get(str(msg.get("requestId")))
                                if ev:
                                    ev.set()
                            elif mtype == "mount_lora":
                                self._handle_mount_lora(msg)
                            elif mtype == "train_start":
                                self._handle_train_start(msg)
                            elif mtype == "train_stop":
                                if self.active_train_stop_flag:
                                    self.active_train_stop_flag.write_text("stop", encoding="utf-8")

                    tasks = [
                        asyncio.create_task(sender_loop()),
                        asyncio.create_task(telemetry_loop()),
                        asyncio.create_task(receiver_loop()),
                    ]
                    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
                    for t in pending:
                        t.cancel()
                    for t in done:
                        if t.exception():
                            raise t.exception()
            except Exception as exc:
                print(f"[Edda Worker] Connection dropped ({exc}); retrying in {backoff}s...", flush=True)
                await asyncio.sleep(backoff)
                backoff = min(15, backoff * 2)


def main():
    parser = argparse.ArgumentParser(description="Edda GPU Worker")
    parser.add_argument("--server", required=True, help="Control Plane WS URL, e.g. wss://edda.example.com/ws/worker")
    parser.add_argument("--token", required=True, help="Worker authentication token from Edda Nodes & Access")
    parser.add_argument("--name", default="colab-gpu-1", help="Friendly node name")
    parser.add_argument("--role", choices=["both", "train", "infer"], default="both")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Base HuggingFace model ID")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--cache-dir", default="/content/edda_cache")
    args = parser.parse_args()

    agent = EddaWorkerAgent(
        server_ws_url=args.server,
        worker_token=args.token,
        name=args.name,
        role=args.role,
        base_model=args.model,
        max_model_len=args.max_model_len,
        cache_dir=args.cache_dir,
    )
    asyncio.run(agent.run_forever())


if __name__ == "__main__":
    main()
