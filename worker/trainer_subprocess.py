#!/usr/bin/env python3
"""
Edda Trainer Subprocess Runner — Executes run_training() inside an isolated child process.
When this process exits (success, graceful stop, or failure), the OS kernel reclaims 100% of
CUDA VRAM, preventing PyTorch/bitsandbytes allocator fragmentation on tight GPUs.
"""

import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("USE_HUB_KERNELS", "0")

from trainer_engine import run_training

EVENT_PREFIX = "@@EDDA_EVENT@@"


def emit_event(payload: dict) -> None:
    print("\n" + EVENT_PREFIX + json.dumps(payload, ensure_ascii=False), flush=True)


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(2)
    job_file = Path(sys.argv[1])
    job = json.loads(job_file.read_text(encoding="utf-8"))

    stop_flag = Path(job["stopFlagPath"])
    discard_flag = Path(job.get("discardFlagPath") or (stop_flag.parent / "discard.flag"))
    stop_event = threading.Event()
    discard_event = threading.Event()

    def watch_stop():
        while not discard_event.is_set():
            if discard_flag.exists():
                discard_event.set()
                stop_event.set()
                return
            if stop_flag.exists():
                stop_event.set()
                try:
                    if stop_flag.read_text(encoding="utf-8").strip().lower() == "discard":
                        discard_event.set()
                        return
                except Exception:
                    pass
            time.sleep(0.2)

    threading.Thread(target=watch_stop, daemon=True).start()

    try:
        resume_dir_raw = job.get("resumeAdapterDir")
        result = run_training(
            run_id=str(job["runId"]),
            dataset_path=Path(job["datasetPath"]),
            dataset_format=str(job["datasetFormat"]),
            base_model=str(job["baseModel"]),
            train_method=str(job.get("trainMethod") or (job.get("config") or {}).get("trainMethod") or "sft_lora"),
            config=job.get("config") or {},
            output_dir=Path(job["outputDir"]),
            emit=emit_event,
            stop_event=stop_event,
            discard_event=discard_event,
            resume_adapter_dir=Path(resume_dir_raw) if resume_dir_raw else None,
            resume_artifact_type=str(job.get("resumeArtifactType") or "") or None,
            resume_adapter_name=str(job.get("resumeAdapterName") or "") or None,
        )
        emit_event({"type": "_subproc_result", "ok": True, "result": result})
    except Exception as exc:
        traceback.print_exc()
        emit_event(
            {
                "type": "_subproc_result",
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
