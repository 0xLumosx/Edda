#!/usr/bin/env python3
"""
Edda Universal GPU Worker — Outbound reverse-WebSocket agent for any CUDA GPU host.

Features:
- Connects outbound to Edda Control Plane (ws:// or wss://); no public inbound GPU port needed.
- Supports dual inference backends: native transformers (default) and managed vLLM subprocess (--engine vllm).
- Supports dynamic on-demand base model / full-FT checkpoint hot-swapping when idle.
- Supports pluggable post-training methods (sft_lora, cpt_lora, dpo_lora, full_ft) in isolated subprocesses.
- Respects CUDA_VISIBLE_DEVICES for accurate per-GPU telemetry on multi-GPU hosts.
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
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import websockets

from inference_engine import create_inference_engine
from plot_batch import PlotBatcher
from storage_client import TransferAbortedError, configure_bridge, download_adapter, download_dataset, upload_adapter

SUBPROC_EVENT_PREFIX = "@@EDDA_EVENT@@"
RELIABLE_EVENT_TYPES = frozenset(
    {
        "train_started",
        "train_metric",
        "train_log",
        "train_sample",
        "train_complete",
        "train_stopped",
        "train_failed",
        "adapter_synced",
    }
)
MAX_RELIABLE_OUTBOX = 10000


def ws_to_http_base(ws_url: str) -> str:
    clean = ws_url.split("?", 1)[0]
    if clean.endswith("/ws/worker"):
        clean = clean[: -len("/ws/worker")]
    if clean.startswith("wss://"):
        return "https://" + clean[len("wss://") :]
    if clean.startswith("ws://"):
        return "http://" + clean[len("ws://") :]
    return clean.rstrip("/")


def resolve_nvidia_smi_index() -> Optional[str]:
    """Resolves the primary GPU index/UUID from CUDA_VISIBLE_DEVICES for accurate multi-GPU telemetry."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        return None
    first = raw.split(",")[0].strip()
    if not first or first in ("-1", "none", "NoDevFiles"):
        return None
    return first


def query_gpu_telemetry() -> Dict[str, Any]:
    """Reads live GPU metrics via nvidia-smi scoped to the worker's assigned GPU."""
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ]
        gpu_id = resolve_nvidia_smi_index()
        if gpu_id is not None:
            cmd.extend(["-i", gpu_id])
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=3).decode("utf-8").strip()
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
        engine: str,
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
        self.engine = engine
        self.base_model = base_model
        self.cache_root = Path(cache_dir).expanduser()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.bridge_ws_url = configure_bridge(self.cache_root, name, server_ws_url)

        self.infer_engine = create_inference_engine(
            engine_type=engine,
            base_model_id=base_model,
            max_model_len=max_model_len,
        )
        self.hw = self.infer_engine.hardware_info()

        self.status = "loading_model" if role in ("both", "infer") else "idle"
        self.active_infer_stops: Dict[str, threading.Event] = {}
        self.plots = PlotBatcher(self)
        self.active_train_stop_flag: Optional[Path] = None
        self.active_train_discard_flag: Optional[Path] = None
        self.active_run_id: Optional[str] = None
        self._train_lock = threading.Lock()
        self._flags_lock = threading.Lock()
        self._run_flags: Dict[str, Tuple[Path, Path]] = {}

        self.boot_id = f"boot_{uuid.uuid4().hex[:8]}"
        self._outbox_lock = threading.Lock()
        self._reliable_seq = 0
        self._reliable_outbox: List[Dict[str, Any]] = []
        self._outbox_wakeup: Optional[asyncio.Event] = None

        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.send_queue: Optional[asyncio.Queue] = None

    def emit_reliable_threadsafe(self, payload: Dict[str, Any]) -> int:
        with self._outbox_lock:
            self._reliable_seq += 1
            seq = self._reliable_seq
            item = dict(payload)
            item["eventSeq"] = seq
            item["bootId"] = self.boot_id
            item.setdefault("eventTs", int(time.time() * 1000))
            self._reliable_outbox.append(item)
            if len(self._reliable_outbox) > MAX_RELIABLE_OUTBOX:
                self._reliable_outbox = self._reliable_outbox[-MAX_RELIABLE_OUTBOX:]

        loop = self.loop
        wakeup = self._outbox_wakeup
        if loop and wakeup:
            try:
                loop.call_soon_threadsafe(wakeup.set)
            except RuntimeError:
                pass
        return seq

    def _ack_reliable_events(self, acked_seq: int) -> None:
        if acked_seq <= 0:
            return
        with self._outbox_lock:
            if self._reliable_outbox:
                self._reliable_outbox = [
                    ev for ev in self._reliable_outbox if int(ev.get("eventSeq", 0)) > acked_seq
                ]

    def _enqueue_ephemeral(self, payload: Dict[str, Any], drop_if_congested: bool = False) -> None:
        loop = self.loop
        queue = self.send_queue
        if not loop or not queue:
            return

        def _put():
            if drop_if_congested and queue.qsize() >= 16:
                return
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                pass

        try:
            loop.call_soon_threadsafe(_put)
        except RuntimeError:
            pass

    def emit_threadsafe(self, payload: Dict[str, Any]) -> None:
        if payload.get("type") in RELIABLE_EVENT_TYPES:
            self.emit_reliable_threadsafe(payload)
            return
        self._enqueue_ephemeral(payload, drop_if_congested=(payload.get("type") == "telemetry"))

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

    def _build_telemetry_payload(self, stats: Dict[str, Any]) -> Dict[str, Any]:
        engine, precision = self.plots.runtime()
        return {
            "type": "telemetry",
            "status": self.status,
            "activeRunId": self.active_run_id,
            "engine": engine,
            "baseModel": self.infer_engine.base_model_id,
            "activeModelKey": self.infer_engine.active_model_key,
            "precision": precision,
            "loadedLoras": list(self.infer_engine.loaded_loras.keys()),
            **stats,
        }

    def _emit_telemetry_now(self) -> None:
        stats = query_gpu_telemetry()
        self.emit_threadsafe(self._build_telemetry_payload(stats))

    def _handle_switch_model(self, msg: Dict[str, Any]) -> None:
        req_id = str(msg.get("requestId") or "")
        target_base = str(msg.get("baseModel") or self.base_model).strip()
        full_info = msg.get("fullModelInfo")
        pre_mount_lora = msg.get("preMountLora")

        def worker_fn():
            try:
                if self.active_infer_stops or self.active_run_id:
                    raise RuntimeError("节点当前正忙，无法切换模型")

                self.status = "loading_model"
                self._emit_telemetry_now()

                if full_info and full_info.get("adapterKey"):
                    full_key = str(full_info["adapterKey"])
                    local_dir = download_adapter(
                        adapter_key=full_key,
                        storage_type=str(full_info.get("storageType", "local")),
                        storage_uri=str(full_info.get("storageUri", "")),
                        storage_config=full_info.get("storageConfig") or {},
                        server_http_url=self.server_http_url,
                        worker_token=self.worker_token,
                        cache_root=self.cache_root,
                        artifact_type="full",
                    )
                    self.infer_engine.switch_model(
                        target_base_model=str(full_info.get("baseModel") or target_base),
                        local_full_dir=local_dir,
                        full_key=full_key,
                    )
                    self.base_model = self.infer_engine.base_model_id
                else:
                    self.infer_engine.switch_model(target_base_model=target_base)
                    self.base_model = target_base
                    if pre_mount_lora and pre_mount_lora.get("adapterKey"):
                        key = str(pre_mount_lora["adapterKey"])
                        local_dir = download_adapter(
                            adapter_key=key,
                            storage_type=str(pre_mount_lora.get("storageType", "local")),
                            storage_uri=str(pre_mount_lora.get("storageUri", "")),
                            storage_config=pre_mount_lora.get("storageConfig") or {},
                            server_http_url=self.server_http_url,
                            worker_token=self.worker_token,
                            cache_root=self.cache_root,
                            artifact_type="lora",
                        )
                        self.infer_engine.mount_adapter(key, local_dir)

                self.status = "idle"
                self.emit_threadsafe(
                    {
                        "type": "switch_model_done",
                        "requestId": req_id,
                        "ok": True,
                        "baseModel": self.infer_engine.base_model_id,
                        "activeModelKey": self.infer_engine.active_model_key,
                        "precision": self.infer_engine.precision_mode,
                        "loadedLoras": list(self.infer_engine.loaded_loras.keys()),
                    }
                )
                self._emit_telemetry_now()
            except Exception as exc:
                traceback.print_exc()
                self.status = "idle" if self.infer_engine.is_loaded() else "error"
                self.emit_threadsafe(
                    {
                        "type": "switch_model_done",
                        "requestId": req_id,
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                self._emit_telemetry_now()

        threading.Thread(target=worker_fn, daemon=True).start()

    def _handle_infer_start(self, msg: Dict[str, Any]) -> None:
        req_id = str(msg["requestId"])
        stop_event = threading.Event()
        self.active_infer_stops[req_id] = stop_event
        if msg.get("purpose") == "sft_plot":
            try:
                if self.role == "train" or self.active_run_id:
                    raise RuntimeError("当前节点不能提炼")
                self.status = "inferring"
                self.plots.submit(msg, stop_event)
            except Exception as exc:
                self.active_infer_stops.pop(req_id, None)
                self.emit_threadsafe({"type": "infer_error", "requestId": req_id, "error": str(exc)})
            return
        self.plots.yield_to_writer("chat" if req_id.startswith("inf_") else "internal_inference")

        def worker_fn():
            try:
                if not self.infer_engine.is_loaded():
                    self.status = "inferring" if self.plots.sidecar else "loading_model"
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
                            artifact_type="lora",
                        )
                        self.infer_engine.mount_adapter(key, local_dir)

                self.status = "inferring"
                infer_meta = self.infer_engine.stream_chat(
                    model_id=str(msg.get("model", self.infer_engine.base_model_id)),
                    messages=msg.get("messages") or [],
                    temperature=float(msg.get("temperature", 0.78)),
                    top_p=float(msg.get("topP", 0.9)),
                    top_k=int(msg.get("topK", 0)),
                    min_p=float(msg.get("minP", 0.06)),
                    repetition_penalty=float(msg.get("repetitionPenalty", 1.0)),
                    presence_penalty=float(msg.get("presencePenalty", 0.15)),
                    dry_multiplier=float(msg.get("dryMultiplier", 0.8)),
                    seed=msg.get("seed"),
                    lora_scale=float(msg.get("loraScale", 1.0)),
                    max_tokens=int(msg.get("maxTokens", 3200)),
                    enable_thinking=bool(msg.get("enableThinking", True)),
                    stop_event=stop_event,
                    on_chunk=lambda chunk: self.emit_threadsafe(
                        {"type": "infer_chunk", "requestId": req_id, "content": chunk}
                    ),
                ) or {}
                self.emit_threadsafe(
                    {
                        "type": "infer_done",
                        "requestId": req_id,
                        "finishReason": str(infer_meta.get("finishReason") or ("abort" if stop_event.is_set() else "stop")),
                        "completionTokens": int(infer_meta.get("completionTokens") or 0),
                        "effectiveLoraScale": infer_meta.get("effectiveLoraScale"),
                    }
                )
            except Exception as exc:
                traceback.print_exc()
                self.emit_threadsafe({"type": "infer_error", "requestId": req_id, "error": str(exc)})
            finally:
                self.active_infer_stops.pop(req_id, None)
                if not self.active_infer_stops and self.active_run_id is None and self.infer_engine.is_loaded():
                    self.status = "idle"
                self._emit_telemetry_now()

        threading.Thread(target=worker_fn, daemon=True).start()

    def _handle_mount_lora(self, msg: Dict[str, Any]) -> None:
        def worker_fn():
            try:
                if self.plots.sidecar and not self.infer_engine.is_loaded():
                    self.infer_engine.load()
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
                    artifact_type="lora",
                )
                self.infer_engine.mount_adapter(key, local_dir)
                self._emit_telemetry_now()
            except Exception as exc:
                print(f"[Edda Worker] mount_lora failed: {exc}", flush=True)

        threading.Thread(target=worker_fn, daemon=True).start()

    def _handle_train_stop(self, msg: Dict[str, Any]) -> None:
        req_run_id = str(msg.get("runId") or "").strip()
        discard = bool(msg.get("discard"))
        stop_flag: Optional[Path] = None
        discard_flag: Optional[Path] = None
        with self._flags_lock:
            if req_run_id and req_run_id in self._run_flags:
                stop_flag, discard_flag = self._run_flags[req_run_id]
            elif not req_run_id or (self.active_run_id and req_run_id == self.active_run_id):
                stop_flag = self.active_train_stop_flag
                discard_flag = self.active_train_discard_flag
            else:
                return
        if discard and discard_flag:
            discard_flag.write_text("discard", encoding="utf-8")
        if stop_flag:
            if discard:
                stop_flag.write_text("discard", encoding="utf-8")
            elif not stop_flag.exists():
                stop_flag.write_text("stop", encoding="utf-8")

    def _clear_active_run_state(self, run_id: str) -> None:
        with self._flags_lock:
            self._run_flags.pop(run_id, None)
            if self.active_run_id == run_id:
                self.active_run_id = None
                self.active_train_stop_flag = None
                self.active_train_discard_flag = None

    def _handle_train_start(self, msg: Dict[str, Any]) -> None:
        run_id = str(msg["runId"])
        dataset_id = str(msg["datasetId"])
        dataset_format = str(msg.get("datasetFormat", "alpaca"))
        base_model = str(msg.get("baseModel", self.base_model))
        train_method = str(msg.get("trainMethod") or (msg.get("config") or {}).get("trainMethod") or "sft_lora")
        adapter_key = str(msg["adapterKey"])
        resume_adapter = msg.get("resumeAdapter") if isinstance(msg.get("resumeAdapter"), dict) else None
        config = msg.get("config") or {}
        storage_config = msg.get("storageConfig") or {}

        run_dir = self.cache_root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        stop_flag = run_dir / "stop.flag"
        discard_flag = run_dir / "discard.flag"
        if stop_flag.exists():
            stop_flag.unlink()
        if discard_flag.exists():
            discard_flag.unlink()
        with self._flags_lock:
            self._run_flags[run_id] = (stop_flag, discard_flag)
            if not self._train_lock.locked():
                self.active_train_stop_flag = stop_flag
                self.active_train_discard_flag = discard_flag
                self.active_run_id = run_id
                self.status = "training"

        def _is_stop_requested() -> bool:
            return stop_flag.exists() or discard_flag.exists()

        def log(line: str):
            print(f"[Edda Worker] {line}", flush=True)
            self.emit_threadsafe({"type": "train_log", "runId": run_id, "line": line})

        def worker_fn():
            is_full = train_method == "full_ft"
            out_parent = self.cache_root / ("models" if is_full else "loras")
            adapter_out_dir = out_parent / adapter_key
            with self._train_lock:
                with self._flags_lock:
                    self.active_train_stop_flag = stop_flag
                    self.active_train_discard_flag = discard_flag
                    self.active_run_id = run_id
                self.status = "training"
                try:
                    for ev in list(self.active_infer_stops.values()):
                        ev.set()
                    if self.role == "both" and self.infer_engine.is_loaded():
                        log("[Worker] Unloading inference model to reclaim 100% VRAM for training...")
                        self.infer_engine.unload()

                    ds_path = run_dir / f"{dataset_id}.jsonl"
                    log(f"[Worker] Downloading dataset {dataset_id} from Edda Control Plane...")
                    download_dataset(
                        dataset_id,
                        self.server_http_url,
                        self.worker_token,
                        ds_path,
                        log_fn=log,
                        cache_root=self.cache_root,
                        stop_check=_is_stop_requested,
                    )
                    if _is_stop_requested():
                        raise TransferAbortedError("Training stopped before subprocess launch")

                    resume_adapter_dir: Optional[Path] = None
                    resume_artifact_type: Optional[str] = None
                    resume_adapter_name: Optional[str] = None
                    if resume_adapter and resume_adapter.get("adapterKey"):
                        parent_key = str(resume_adapter["adapterKey"])
                        resume_artifact_type = str(resume_adapter.get("artifactType") or "lora")
                        resume_adapter_name = str(resume_adapter.get("name") or parent_key)
                        log(f"[Worker] Preparing parent checkpoint '{resume_adapter_name}' ({parent_key}) for continued training...")
                        resume_adapter_dir = download_adapter(
                            adapter_key=parent_key,
                            storage_type=str(resume_adapter.get("storageType") or "local"),
                            storage_uri=str(resume_adapter.get("storageUri") or ""),
                            storage_config=storage_config,
                            server_http_url=self.server_http_url,
                            worker_token=self.worker_token,
                            cache_root=self.cache_root,
                            artifact_type=resume_artifact_type,
                            stop_check=_is_stop_requested,
                        )
                        log(f"[Worker] Parent checkpoint ready at {resume_adapter_dir}")
                        if _is_stop_requested():
                            raise TransferAbortedError("Training stopped before subprocess launch")

                    if adapter_out_dir.exists():
                        shutil.rmtree(adapter_out_dir, ignore_errors=True)

                    job_spec_path = run_dir / "job.json"
                    job_spec_path.write_text(
                        json.dumps(
                            {
                                "runId": run_id,
                                "datasetPath": str(ds_path),
                                "datasetFormat": dataset_format,
                                "baseModel": base_model,
                                "trainMethod": train_method,
                                "config": config,
                                "outputDir": str(adapter_out_dir),
                                "stopFlagPath": str(stop_flag),
                                "discardFlagPath": str(discard_flag),
                                "resumeAdapterDir": str(resume_adapter_dir) if resume_adapter_dir else None,
                                "resumeArtifactType": resume_artifact_type,
                                "resumeAdapterName": resume_adapter_name,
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

                    proc_done_ev = threading.Event()
                    force_killed = False

                    def _discard_watchdog() -> None:
                        nonlocal force_killed
                        grace = max(0.3, float(os.environ.get("EDDA_DISCARD_GRACE_SEC", "4.0")))
                        while not proc_done_ev.wait(0.2):
                            if discard_flag.exists():
                                if proc_done_ev.wait(grace):
                                    return
                                if proc.poll() is None:
                                    force_killed = True
                                    log(
                                        "[Worker] Force-discard grace elapsed; terminating training subprocess to reclaim GPU immediately..."
                                    )
                                    try:
                                        proc.terminate()
                                    except Exception:
                                        pass
                                    if proc_done_ev.wait(3.0):
                                        return
                                    if proc.poll() is None:
                                        try:
                                            proc.kill()
                                        except Exception:
                                            pass
                                return

                    watchdog_t = threading.Thread(target=_discard_watchdog, daemon=True)
                    watchdog_t.start()

                    subproc_result: Optional[Dict[str, Any]] = None
                    subproc_error: Optional[str] = None
                    try:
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
                    finally:
                        proc_done_ev.set()
                        watchdog_t.join(timeout=1.0)

                    if discard_flag.exists() and (force_killed or rc != 0 or subproc_result is None):
                        result = {
                            "stopped": True,
                            "discarded": True,
                            "finalLoss": None,
                            "totalSteps": 0,
                            "artifactType": "full" if is_full else "lora",
                            "trainMethod": train_method,
                        }
                    elif subproc_error or rc != 0 or subproc_result is None:
                        raise RuntimeError(subproc_error or f"Training subprocess exited with code {rc}")
                    else:
                        result = subproc_result
                    artifact_type = str(result.get("artifactType") or ("full" if is_full else "lora"))

                    if result.get("discarded") or discard_flag.exists():
                        log("[Worker] Run discarded as requested; skipping weight upload and releasing GPU.")
                        if adapter_out_dir.exists():
                            shutil.rmtree(adapter_out_dir, ignore_errors=True)
                        loaded_loras = []
                        if self.role == "both" and not self.infer_engine.is_loaded():
                            try:
                                self.status = "loading_model"
                                self._emit_telemetry_now()
                                self.infer_engine.load()
                                loaded_loras = list(self.infer_engine.loaded_loras.keys())
                            except Exception:
                                pass
                        self.status = "idle"
                        self._clear_active_run_state(run_id)
                        self.emit_threadsafe(
                            {
                                "type": "train_stopped",
                                "runId": run_id,
                                "adapterKey": adapter_key,
                                "discarded": True,
                                "loadedLoras": loaded_loras,
                            }
                        )
                        self._emit_telemetry_now()
                        return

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
                        artifact_type=artifact_type,
                        log_fn=log,
                        on_bg_synced=on_bg_synced,
                        stop_check=discard_flag.exists,
                    )
                    log(f"[Storage] Artifact '{adapter_key}' ({artifact_type}, {size_mb} MB) ready -> {storage_uri}")

                    loaded_loras = []
                    if self.role == "both":
                        log("[Worker] Reloading inference model...")
                        self.status = "loading_model"
                        self._emit_telemetry_now()
                        if artifact_type == "full":
                            self.infer_engine.switch_model(
                                target_base_model=base_model,
                                local_full_dir=adapter_out_dir,
                                full_key=adapter_key,
                            )
                        else:
                            self.infer_engine.load()
                            if base_model == self.infer_engine.base_model_id and not self.infer_engine.active_model_key:
                                loaded_loras = self.infer_engine.mount_adapter(adapter_key, adapter_out_dir)
                        log(f"[Worker] Inference restored. Mounted LoRAs: {loaded_loras}")

                    self.status = "idle"
                    self._clear_active_run_state(run_id)
                    self.emit_threadsafe(
                        {
                            "type": "train_stopped" if result.get("stopped") else "train_complete",
                            "runId": run_id,
                            "adapterKey": adapter_key,
                            "artifactType": artifact_type,
                            "trainMethod": train_method,
                            "storageType": storage_type,
                            "storageUri": storage_uri,
                            "finalLoss": result.get("finalLoss"),
                            "sizeMb": size_mb,
                            "loadedLoras": loaded_loras,
                        }
                    )
                    self._emit_telemetry_now()
                except TransferAbortedError as exc:
                    log(f"[Worker] Stopped cleanly: {exc}")
                    was_discarded = bool(discard_flag.exists() or getattr(exc, "http_410", False))
                    if adapter_out_dir.exists() and was_discarded:
                        shutil.rmtree(adapter_out_dir, ignore_errors=True)
                    loaded_loras = []
                    if self.role == "both" and not self.infer_engine.is_loaded():
                        try:
                            self.status = "loading_model"
                            self.infer_engine.load()
                            loaded_loras = list(self.infer_engine.loaded_loras.keys())
                        except Exception:
                            pass
                    self.status = "idle"
                    self._clear_active_run_state(run_id)
                    self.emit_threadsafe(
                        {
                            "type": "train_stopped",
                            "runId": run_id,
                            "adapterKey": adapter_key,
                            "discarded": was_discarded,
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
                    self._clear_active_run_state(run_id)
                    self.emit_threadsafe(
                        {"type": "train_failed", "runId": run_id, "adapterKey": adapter_key, "error": err_text}
                    )
                    self._emit_telemetry_now()

        threading.Thread(target=worker_fn, daemon=True).start()

    async def run_forever(self) -> None:
        self.loop = asyncio.get_running_loop()
        if self.role in ("both", "infer"):
            threading.Thread(target=self._preload_inference_bg, daemon=True).start()

        backoff = 2
        use_public = False

        while True:
            direct = bool(self.bridge_ws_url and not use_public)
            target = self.bridge_ws_url if direct else self.server_ws_url
            sep = "&" if "?" in target else "?"
            connect_url = f"{target}{sep}token={self.worker_token}"
            try:
                print(
                    f"[Edda Worker] Connecting via {'SSH' if direct else 'configured endpoint'} as '{self.name}' "
                    f"(role={self.role}, engine={self.engine}, model={self.base_model})...",
                    flush=True,
                )
                async with websockets.connect(
                    connect_url,
                    ping_interval=15,
                    ping_timeout=20,
                    max_size=16 * 1024 * 1024,
                ) as ws:
                    backoff = 2
                    use_public = False
                    self.send_queue = asyncio.Queue()
                    self._outbox_wakeup = asyncio.Event()
                    self._outbox_wakeup.set()
                    ws_send_lock = asyncio.Lock()

                    async def ws_send_json(obj: Dict[str, Any]) -> None:
                        data = json.dumps(obj, ensure_ascii=False)
                        async with ws_send_lock:
                            await ws.send(data)

                    live_engine, live_precision = self.plots.runtime()
                    await ws_send_json(
                        {
                            "type": "register",
                            "workCorpus": 1,
                            "rewriteProbe": 1,
                            "sceneTraining": 1,
                            "plotBatch": self.plots.size if self.role != "train" else 0,
                            "plotEngine": "vllm" if self.plots.python else self.engine,
                            "workerId": self.worker_id,
                            "bootId": self.boot_id,
                            "name": self.name,
                            "role": self.role,
                            "engine": live_engine,
                            "gpuName": self.hw["gpuName"],
                            "vramTotalMb": self.hw["vramTotalMb"],
                            "computeCap": self.hw["computeCap"],
                            "baseModel": self.infer_engine.base_model_id,
                            "activeModelKey": self.infer_engine.active_model_key,
                            "precision": live_precision,
                            "status": self.status,
                            "activeRunId": self.active_run_id,
                            "loadedLoras": list(self.infer_engine.loaded_loras.keys()),
                        }
                    )
                    with self._outbox_lock:
                        pending_cnt = len(self._reliable_outbox)
                    print(
                        f"[Edda Worker] Registered on Control Plane ({self.hw['gpuName']})"
                        + (f"; replaying {pending_cnt} buffered training events." if pending_cnt else "."),
                        flush=True,
                    )

                    async def reliable_sender_loop():
                        last_sent_seq = 0
                        while True:
                            with self._outbox_lock:
                                batch = [
                                    ev
                                    for ev in self._reliable_outbox
                                    if int(ev.get("eventSeq", 0)) > last_sent_seq
                                ]
                            if batch:
                                for ev in batch:
                                    await ws_send_json(ev)
                                    last_sent_seq = int(ev.get("eventSeq", last_sent_seq))
                                continue
                            self._outbox_wakeup.clear()
                            with self._outbox_lock:
                                has_more = any(
                                    int(ev.get("eventSeq", 0)) > last_sent_seq
                                    for ev in self._reliable_outbox
                                )
                            if has_more:
                                continue
                            await self._outbox_wakeup.wait()

                    async def sender_loop():
                        while True:
                            item = await self.send_queue.get()
                            await ws_send_json(item)

                    async def telemetry_loop():
                        while True:
                            stats = await asyncio.to_thread(query_gpu_telemetry)
                            self._enqueue_ephemeral(
                                self._build_telemetry_payload(stats),
                                drop_if_congested=True,
                            )
                            await asyncio.sleep(2.0)

                    async def receiver_loop():
                        async for raw in ws:
                            msg = json.loads(raw)
                            mtype = msg.get("type")
                            if mtype == "event_ack":
                                try:
                                    self._ack_reliable_events(int(msg.get("eventSeq") or 0))
                                except (TypeError, ValueError):
                                    pass
                            elif mtype == "infer_start":
                                self._handle_infer_start(msg)
                            elif mtype == "infer_abort":
                                ev = self.active_infer_stops.get(str(msg.get("requestId")))
                                if ev:
                                    ev.set()
                            elif mtype == "mount_lora":
                                self.plots.yield_to_writer("mount_lora")
                                self._handle_mount_lora(msg)
                            elif mtype == "switch_model":
                                self.plots.yield_to_writer("switch_model")
                                self._handle_switch_model(msg)
                            elif mtype == "train_start":
                                self._handle_train_start(msg)
                            elif mtype == "train_stop":
                                self._handle_train_stop(msg)

                    tasks = [
                        asyncio.create_task(reliable_sender_loop()),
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
                self.send_queue = None
                for event in list(self.active_infer_stops.values()):
                    event.set()
                self._outbox_wakeup = None
                use_public = direct
                print(f"[Edda Worker] Connection dropped ({type(exc).__name__}); retrying in {backoff}s...", flush=True)
                await asyncio.sleep(backoff)
                backoff = min(15, backoff * 2)


def main():
    parser = argparse.ArgumentParser(description="Edda Universal GPU Worker")
    parser.add_argument("--server", required=True, help="Control Plane WS URL, e.g. wss://edda.example.com/ws/worker")
    parser.add_argument("--token", required=True, help="Worker authentication token from Edda Nodes & Access")
    parser.add_argument("--name", default="gpu-node-1", help="Friendly node name")
    parser.add_argument("--role", choices=["both", "train", "infer"], default="both")
    parser.add_argument("--engine", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--model", default="Qwen/Qwen3-14B", help="Default HuggingFace base model ID or local path")
    parser.add_argument("--max-model-len", type=int, default=24576)
    parser.add_argument("--cache-dir", default="./edda_cache")
    args = parser.parse_args()

    agent = EddaWorkerAgent(
        server_ws_url=args.server,
        worker_token=args.token,
        name=args.name,
        role=args.role,
        engine=args.engine,
        base_model=args.model,
        max_model_len=args.max_model_len,
        cache_dir=args.cache_dir,
    )
    try:
        asyncio.run(agent.run_forever())
    finally:
        agent.plots.close()


if __name__ == "__main__":
    main()
