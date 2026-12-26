"""
Edda Storage Client — Handles dataset download and LoRA adapter persistence.
Supports Hugging Face Private Repo (default), S3-compatible storage (Cloudflare R2 / Aliyun OSS),
and automatic fallback to the Edda Control Plane local storage.
"""

import io
import json
import os
import shutil
import tarfile
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple


def _dir_size_mb(path: Path) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return round(total / (1024 * 1024), 2)


def _pack_dir_tar_gz(src_dir: Path, tar_path: Path) -> float:
    with tarfile.open(tar_path, "w:gz") as tar:
        for item in src_dir.iterdir():
            tar.add(item, arcname=item.name)
    return round(tar_path.stat().st_size / (1024 * 1024), 2)


def _safe_extract_tar_gz(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            target = (dest_dir / member.name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe path in archive: {member.name}")
        tar.extractall(dest_dir)


def download_dataset(
    dataset_id: str,
    server_http_url: str,
    worker_token: str,
    dest_path: Path,
) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    url = (
        f"{server_http_url.rstrip('/')}/api/worker/datasets/"
        f"{urllib.parse.quote(dataset_id)}?token={urllib.parse.quote(worker_token)}"
    )
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {worker_token}"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest_path, "wb") as out:
        shutil.copyfileobj(resp, out)
    return dest_path


def _upload_local_chunked(
    adapter_dir: Path,
    adapter_key: str,
    server_http_url: str,
    worker_token: str,
    log_fn: Optional[Callable[[str], None]] = None,
    sync_budget_sec: Optional[float] = None,
    on_complete_bg: Optional[Callable[[str, str, float], None]] = None,
) -> Tuple[str, str, float]:
    """
    Uploads LoRA tarball to Control Plane in idempotent 128 KB chunks.
    If sync_budget_sec is set and the tunnel is too slow to finish within the budget
    (e.g. a 15 KB/s Colab reverse SSH proxy), switches seamlessly to background sync so
    the worker can immediately reload inference and hot-mount the LoRA from its local cache.
    """
    import math
    import threading
    import time

    log = log_fn or (lambda msg: print(msg, flush=True))
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"edda_tar_{adapter_key}_"))
    tar_path = tmp_dir / f"{adapter_key}.tar.gz"
    size_mb = _pack_dir_tar_gz(adapter_dir, tar_path)
    data = tar_path.read_bytes()
    shutil.rmtree(tmp_dir, ignore_errors=True)

    chunk_size = 128 * 1024
    total_chunks = max(1, math.ceil(len(data) / chunk_size))
    started = time.time()

    def send_chunk(idx: int) -> Dict[str, Any]:
        chunk = data[idx * chunk_size : (idx + 1) * chunk_size]
        url = (
            f"{server_http_url.rstrip('/')}/api/worker/loras/"
            f"{urllib.parse.quote(adapter_key)}/upload-chunk"
            f"?index={idx}&total={total_chunks}&token={urllib.parse.quote(worker_token)}"
        )
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    url,
                    data=chunk,
                    method="POST",
                    headers={
                        "Authorization": f"Bearer {worker_token}",
                        "Content-Type": "application/octet-stream",
                    },
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return {}

    last_payload: Dict[str, Any] = {}
    for idx in range(total_chunks):
        last_payload = send_chunk(idx)
        elapsed = time.time() - started
        if (
            sync_budget_sec is not None
            and idx + 1 < total_chunks
            and (elapsed > sync_budget_sec or (idx >= 1 and (elapsed / (idx + 1)) * total_chunks > sync_budget_sec * 1.8))
        ):
            est_sec = int(round((elapsed / max(1, idx + 1)) * (total_chunks - idx - 1)))
            log(
                f"[Storage] Slow link detected (~{int(round((idx + 1) * 128 / max(0.1, elapsed)))} KB/s, "
                f"est {est_sec}s remaining). Continuing archive sync in background so Write is ready immediately "
                "(configure Hugging Face private repo or S3 in Nodes for instant datacenter upload)."
            )
            start_next = idx + 1

            def finish_bg():
                try:
                    payload_bg: Dict[str, Any] = {}
                    for j in range(start_next, total_chunks):
                        payload_bg = send_chunk(j)
                    if on_complete_bg:
                        on_complete_bg(
                            str(payload_bg.get("storageType", "local")),
                            str(payload_bg.get("storageUri", f"local://{adapter_key}.tar.gz")),
                            float(payload_bg.get("sizeMb", size_mb)),
                        )
                except Exception as bg_exc:
                    print(f"[Storage BG] Sync paused ({bg_exc})", flush=True)

            threading.Thread(target=finish_bg, daemon=True).start()
            return ("worker_cache", f"worker-cache://{adapter_key}", size_mb)

    return (
        str(last_payload.get("storageType", "local")),
        str(last_payload.get("storageUri", f"local://{adapter_key}.tar.gz")),
        float(last_payload.get("sizeMb", size_mb)),
    )


def upload_adapter(
    adapter_dir: Path,
    adapter_key: str,
    storage_config: Dict[str, Any],
    server_http_url: str,
    worker_token: str,
    log_fn: Optional[Callable[[str], None]] = None,
    on_bg_synced: Optional[Callable[[str, str, float], None]] = None,
) -> Tuple[str, str, float]:
    """
    Uploads LoRA weights according to storage_config ('hf' | 's3' | 'local').
    Automatically falls back to Control Plane archive (with background sync on slow tunnels)
    so trained weights are immediately usable and never lost.
    """
    mode = str((storage_config or {}).get("mode", "local"))
    log = log_fn or (lambda msg: print(msg, flush=True))

    if mode == "hf":
        hf_token = str(storage_config.get("hfToken") or "").strip()
        hf_repo = str(storage_config.get("hfRepoId") or "").strip()
        if hf_token and hf_repo:
            try:
                from huggingface_hub import HfApi

                log(f"[Storage] Uploading LoRA '{adapter_key}' to Hugging Face repo '{hf_repo}'...")
                api = HfApi(token=hf_token)
                api.create_repo(repo_id=hf_repo, repo_type="model", private=True, exist_ok=True)
                subpath = f"adapters/{adapter_key}"
                api.upload_folder(
                    folder_path=str(adapter_dir),
                    path_in_repo=subpath,
                    repo_id=hf_repo,
                    repo_type="model",
                    commit_message=f"Edda LoRA adapter: {adapter_key}",
                )
                return ("hf", f"hf://{hf_repo}/{subpath}", _dir_size_mb(adapter_dir))
            except Exception as exc:
                log(f"[Storage] HF upload failed ({exc}); falling back to Control Plane storage...")

    if mode == "s3":
        endpoint = str(storage_config.get("s3Endpoint") or "").strip()
        bucket = str(storage_config.get("s3Bucket") or "").strip()
        access_key = str(storage_config.get("s3AccessKey") or "").strip()
        secret_key = str(storage_config.get("s3SecretKey") or "").strip()
        if endpoint and bucket and access_key and secret_key:
            try:
                import boto3

                log(f"[Storage] Uploading LoRA '{adapter_key}' to S3 bucket '{bucket}'...")
                with tempfile.TemporaryDirectory() as tmpdir:
                    tar_path = Path(tmpdir) / f"{adapter_key}.tar.gz"
                    size_mb = _pack_dir_tar_gz(adapter_dir, tar_path)
                    client = boto3.client(
                        "s3",
                        endpoint_url=endpoint,
                        aws_access_key_id=access_key,
                        aws_secret_access_key=secret_key,
                    )
                    object_key = f"edda/adapters/{adapter_key}.tar.gz"
                    client.upload_file(str(tar_path), bucket, object_key)
                return ("s3", f"s3://{bucket}/{object_key}", size_mb)
            except Exception as exc:
                log(f"[Storage] S3 upload failed ({exc}); falling back to Control Plane storage...")

    log(f"[Storage] Archiving LoRA '{adapter_key}' to Edda Control Plane...")
    return _upload_local_chunked(
        adapter_dir,
        adapter_key,
        server_http_url,
        worker_token,
        log_fn=log,
        sync_budget_sec=20.0,
        on_complete_bg=on_bg_synced,
    )


def download_adapter(
    adapter_key: str,
    storage_type: str,
    storage_uri: str,
    storage_config: Dict[str, Any],
    server_http_url: str,
    worker_token: str,
    cache_root: Path,
) -> Path:
    """
    Ensures LoRA adapter files exist locally under cache_root/loras/<adapter_key>
    and returns the directory containing adapter_config.json.
    """
    dest_dir = cache_root / "loras" / adapter_key
    if (dest_dir / "adapter_config.json").is_file():
        return dest_dir

    dest_dir.mkdir(parents=True, exist_ok=True)

    if storage_type == "hf" and storage_uri.startswith("hf://"):
        from huggingface_hub import snapshot_download

        rest = storage_uri[len("hf://") :]
        parts = rest.split("/")
        repo_id = "/".join(parts[:2])
        subpath = "/".join(parts[2:])
        hf_token = str((storage_config or {}).get("hfToken") or "").strip() or None
        dl_root = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="model",
                allow_patterns=f"{subpath}/*" if subpath else None,
                token=hf_token,
            )
        )
        src = dl_root / subpath if subpath else dl_root
        shutil.copytree(src, dest_dir, dirs_exist_ok=True)
        return dest_dir

    if storage_type == "s3" and storage_uri.startswith("s3://"):
        import boto3

        rest = storage_uri[len("s3://") :]
        bucket, object_key = rest.split("/", 1)
        cfg = storage_config or {}
        client = boto3.client(
            "s3",
            endpoint_url=str(cfg.get("s3Endpoint") or ""),
            aws_access_key_id=str(cfg.get("s3AccessKey") or ""),
            aws_secret_access_key=str(cfg.get("s3SecretKey") or ""),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tar_path = Path(tmpdir) / f"{adapter_key}.tar.gz"
            client.download_file(bucket, object_key, str(tar_path))
            _safe_extract_tar_gz(tar_path, dest_dir)
        return dest_dir

    # Control Plane local archive
    url = (
        f"{server_http_url.rstrip('/')}/api/worker/loras/"
        f"{urllib.parse.quote(adapter_key)}/download?token={urllib.parse.quote(worker_token)}"
    )
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {worker_token}"})
    with tempfile.TemporaryDirectory() as tmpdir:
        tar_path = Path(tmpdir) / f"{adapter_key}.tar.gz"
        with urllib.request.urlopen(req, timeout=300) as resp, open(tar_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        _safe_extract_tar_gz(tar_path, dest_dir)
    return dest_dir
