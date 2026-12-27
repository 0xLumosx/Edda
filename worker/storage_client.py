"""
Edda Storage Client — Handles dataset download and trained artifact persistence (LoRA or Full-FT).
Supports Hugging Face Private Repo, S3-compatible storage (Aliyun OSS / Cloudflare R2),
shared filesystem (shared_fs:// for multi-GPU hosts or mounted network disks),
and automatic Control Plane archive fallback for lightweight LoRA adapters.
"""

import gzip
import hashlib
import json
import math
import os
import shutil
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

WORKER_USER_AGENT = "EddaWorker/2.1"


class TransferAbortedError(RuntimeError):
    """Raised when a dataset/artifact transfer is stopped by user request."""


def _sleep_interruptible(seconds: float, stop_check: Optional[Callable[[], bool]]) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if stop_check and stop_check():
            raise TransferAbortedError("Transfer stopped by user")
        time.sleep(min(0.4, max(0.05, deadline - time.time())))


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
    log_fn: Optional[Callable[[str], None]] = None,
    cache_root: Optional[Path] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Path:
    """
    Downloads a dataset from Edda Control Plane using gzip compression + 128 KB ranged chunks
    with disk-backed resumability, parallel chunk fetches, per-chunk retry, stop support, and SHA-256 verification.
    Falls back cleanly to legacy raw streaming if the server does not return chunk headers.
    """
    log = log_fn or (lambda msg: print(msg, flush=True))
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if stop_check and stop_check():
        raise TransferAbortedError("Dataset download stopped by user")

    chunk_size = 128 * 1024
    base_url = (
        f"{server_http_url.rstrip('/')}/api/worker/datasets/"
        f"{urllib.parse.quote(dataset_id)}"
    )
    headers = {
        "Authorization": f"Bearer {worker_token}",
        "User-Agent": WORKER_USER_AGENT,
    }

    def fetch_chunk(offset: int, length: int) -> Tuple[bytes, Dict[str, str]]:
        url = (
            f"{base_url}?encoding=gzip&offset={offset}&len={length}"
            f"&token={urllib.parse.quote(worker_token)}"
        )
        last_err: Optional[Exception] = None
        for attempt in range(6):
            if stop_check and stop_check():
                raise TransferAbortedError("Dataset download stopped by user")
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=25) as resp:
                    resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                    data = resp.read()
                if stop_check and stop_check():
                    raise TransferAbortedError("Dataset download stopped by user")
                expected_hdr = resp_headers.get("x-chunk-length")
                if expected_hdr is not None and len(data) != int(expected_hdr):
                    raise IOError(f"Short chunk read ({len(data)} != {expected_hdr})")
                return data, resp_headers
            except TransferAbortedError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt < 5:
                    _sleep_interruptible(min(8.0, 1.0 * (attempt + 1)), stop_check)
        raise RuntimeError(f"Dataset chunk download failed at offset={offset}: {last_err}") from last_err

    started = time.time()
    first_data, first_headers = fetch_chunk(0, chunk_size)

    # Legacy server fallback (no X-Total-Bytes header)
    if "x-total-bytes" not in first_headers:
        raw_url = f"{base_url}?token={urllib.parse.quote(worker_token)}"
        req = urllib.request.Request(raw_url, headers=headers)
        with urllib.request.urlopen(req, timeout=120) as resp, open(dest_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        return dest_path

    total_bytes = int(first_headers["x-total-bytes"])
    raw_bytes = int(first_headers.get("x-raw-bytes") or 0)
    expected_sha = str(first_headers.get("x-file-sha256") or "").strip().lower()
    encoding = str(first_headers.get("x-dataset-encoding") or "gzip").strip().lower()

    # Check shared dataset cache first (zero re-download on retries/re-runs with matching sha256)
    ds_cache_dir = (cache_root / "datasets") if cache_root else (dest_path.parent / "_ds_cache")
    ds_cache_dir.mkdir(parents=True, exist_ok=True)
    cached_gz = ds_cache_dir / f"{dataset_id}_{expected_sha[:12] or 'latest'}.jsonl.gz"

    if encoding == "gzip" and expected_sha and cached_gz.is_file() and cached_gz.stat().st_size == total_bytes:
        cached_bytes = cached_gz.read_bytes()
        if hashlib.sha256(cached_bytes).hexdigest() == expected_sha:
            raw_out = gzip.decompress(cached_bytes)
            tmp_dest = dest_path.with_suffix(".jsonl.tmp")
            tmp_dest.write_bytes(raw_out)
            tmp_dest.replace(dest_path)
            log(
                f"[Storage] Dataset {dataset_id} cache hit ({len(raw_out) / 1024:.1f} KB, sha256 ok)."
            )
            return dest_path

    total_chunks = max(1, math.ceil(total_bytes / chunk_size))
    part_dir = ds_cache_dir / f"{dataset_id}_{expected_sha[:12] or 'part'}.parts"
    part_dir.mkdir(parents=True, exist_ok=True)

    # Persist chunk 0 immediately for resumability
    p0 = part_dir / "0.bin"
    p0.write_bytes(first_data)

    missing_indices = []
    resumed_chunks = 0
    for idx in range(1, total_chunks):
        expected_len = min(chunk_size, total_bytes - idx * chunk_size)
        p_file = part_dir / f"{idx}.bin"
        if p_file.is_file() and p_file.stat().st_size == expected_len:
            resumed_chunks += 1
        else:
            missing_indices.append(idx)

    if total_chunks > 1:
        log(
            f"[Storage] Downloading gzipped dataset {dataset_id} "
            f"({total_bytes / 1024:.1f} KB gzip"
            + (f" / {raw_bytes / 1024:.1f} KB raw" if raw_bytes else "")
            + f", {total_chunks} chunks"
            + (f", resumed {resumed_chunks}" if resumed_chunks else "")
            + ")..."
        )

    if missing_indices:
        workers = min(3, len(missing_indices))

        def download_one(idx: int) -> int:
            if stop_check and stop_check():
                raise TransferAbortedError("Dataset download stopped by user")
            off = idx * chunk_size
            want = min(chunk_size, total_bytes - off)
            chunk_bytes, _ = fetch_chunk(off, want)
            if len(chunk_bytes) != want:
                raise IOError(f"Chunk {idx} length mismatch: {len(chunk_bytes)} != {want}")
            tmp_part = part_dir / f"{idx}.bin.tmp"
            tmp_part.write_bytes(chunk_bytes)
            tmp_part.replace(part_dir / f"{idx}.bin")
            return idx

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(download_one, idx) for idx in missing_indices]
            try:
                for fut in as_completed(futs):
                    fut.result()
            except TransferAbortedError:
                for f in futs:
                    f.cancel()
                raise

    # Assemble all chunks & verify SHA-256
    assembled = bytearray()
    for idx in range(total_chunks):
        assembled.extend((part_dir / f"{idx}.bin").read_bytes())

    gz_bytes = bytes(assembled)
    if len(gz_bytes) != total_bytes:
        shutil.rmtree(part_dir, ignore_errors=True)
        raise RuntimeError(f"Assembled dataset size mismatch ({len(gz_bytes)} != {total_bytes})")

    if expected_sha:
        actual_sha = hashlib.sha256(gz_bytes).hexdigest()
        if actual_sha != expected_sha:
            shutil.rmtree(part_dir, ignore_errors=True)
            raise RuntimeError(f"Dataset SHA-256 mismatch ({actual_sha[:12]} != {expected_sha[:12]})")

    if encoding == "gzip":
        tmp_gz = cached_gz.with_suffix(".gz.tmp")
        tmp_gz.write_bytes(gz_bytes)
        tmp_gz.replace(cached_gz)
        raw_out = gzip.decompress(gz_bytes)
    else:
        raw_out = gz_bytes

    tmp_dest = dest_path.with_suffix(".jsonl.tmp")
    tmp_dest.write_bytes(raw_out)
    tmp_dest.replace(dest_path)
    shutil.rmtree(part_dir, ignore_errors=True)

    elapsed = max(0.1, time.time() - started)
    kbps = (total_bytes / 1024.0) / elapsed
    log(
        f"[Storage] Dataset {dataset_id} ready ({len(raw_out) / 1024:.1f} KB raw <- "
        f"{total_bytes / 1024:.1f} KB gzip, {total_chunks} chunks in {elapsed:.1f}s, {kbps:.0f} KB/s)."
    )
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
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import math
    import time

    del sync_budget_sec, on_complete_bg  # Always complete LoRA upload synchronously for cross-node reliability

    log = log_fn or (lambda msg: print(msg, flush=True))
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"edda_tar_{adapter_key}_"))
    tar_path = tmp_dir / f"{adapter_key}.tar.gz"
    size_mb = _pack_dir_tar_gz(adapter_dir, tar_path)
    data = tar_path.read_bytes()
    shutil.rmtree(tmp_dir, ignore_errors=True)

    chunk_size = 2 * 1024 * 1024
    total_chunks = max(1, math.ceil(len(data) / chunk_size))
    started = time.time()
    workers = min(4, max(1, total_chunks - 1))
    log(
        f"[Storage] Uploading LoRA archive ({size_mb} MB in {total_chunks} chunk(s), "
        f"{workers}x parallel) to Control Plane..."
    )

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
                        "User-Agent": WORKER_USER_AGENT,
                    },
                )
                with urllib.request.urlopen(req, timeout=180) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return {}

    completed = 0
    report_every = max(1, total_chunks // 5)
    if total_chunks > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(send_chunk, idx) for idx in range(total_chunks - 1)]
            for fut in as_completed(futures):
                fut.result()
                completed += 1
                if completed % report_every == 0:
                    elapsed = time.time() - started
                    sent_mb = min(size_mb, round((completed * chunk_size) / (1024 * 1024), 1))
                    speed_mb = sent_mb / max(0.1, elapsed)
                    log(f"[Storage] Upload progress: {sent_mb}/{size_mb} MB ({completed}/{total_chunks}, {speed_mb:.2f} MB/s)")

    # Send final chunk strictly last so the server assembles all chunks cleanly
    last_payload = send_chunk(total_chunks - 1)
    elapsed = time.time() - started
    log(
        f"[Storage] Upload complete: {size_mb} MB in {elapsed:.1f}s "
        f"({size_mb / max(0.1, elapsed):.2f} MB/s)"
    )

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
    artifact_type: str = "lora",
    log_fn: Optional[Callable[[str], None]] = None,
    on_bg_synced: Optional[Callable[[str, str, float], None]] = None,
) -> Tuple[str, str, float]:
    """
    Uploads LoRA or Full-FT weights according to storage_config ('hf' | 's3' | 'shared_fs' | 'local').
    For Full-FT checkpoints, never streams tens of GB through the Control Plane HTTP archive.
    """
    mode = str((storage_config or {}).get("mode", "local"))
    log = log_fn or (lambda msg: print(msg, flush=True))
    is_full = artifact_type == "full"
    size_mb = _dir_size_mb(adapter_dir)

    if mode == "shared_fs":
        shared_root = str(storage_config.get("sharedFsDir") or "").strip()
        if shared_root:
            dest = Path(shared_root).expanduser() / ("models" if is_full else "adapters") / adapter_key
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.resolve() != adapter_dir.resolve():
                if dest.exists():
                    shutil.rmtree(dest, ignore_errors=True)
                shutil.copytree(adapter_dir, dest)
            rel = f"{'models' if is_full else 'adapters'}/{adapter_key}"
            log(f"[Storage] Saved artifact to shared directory: {dest} ({size_mb} MB)")
            return ("shared_fs", f"shared_fs://{rel}", size_mb)

    if mode == "hf":
        hf_token = str(storage_config.get("hfToken") or "").strip()
        hf_repo = str(storage_config.get("hfRepoId") or "").strip()
        if hf_token and hf_repo:
            try:
                from huggingface_hub import HfApi

                subpath = f"{'models' if is_full else 'adapters'}/{adapter_key}"
                log(f"[Storage] Uploading {'full model' if is_full else 'LoRA'} '{adapter_key}' ({size_mb} MB) to HF '{hf_repo}/{subpath}'...")
                api = HfApi(token=hf_token)
                api.create_repo(repo_id=hf_repo, repo_type="model", private=True, exist_ok=True)
                api.upload_folder(
                    folder_path=str(adapter_dir),
                    path_in_repo=subpath,
                    repo_id=hf_repo,
                    repo_type="model",
                    commit_message=f"Edda {'full model' if is_full else 'LoRA'}: {adapter_key}",
                )
                return ("hf", f"hf://{hf_repo}/{subpath}", size_mb)
            except Exception as exc:
                if is_full:
                    raise RuntimeError(f"全参模型上传 Hugging Face 失败（为保护控制面磁盘不回落本地归档）：{exc}") from exc
                log(f"[Storage] HF upload failed ({exc}); falling back to Control Plane storage...")

    if mode == "s3":
        endpoint = str(storage_config.get("s3Endpoint") or "").strip()
        bucket = str(storage_config.get("s3Bucket") or "").strip()
        access_key = str(storage_config.get("s3AccessKey") or "").strip()
        secret_key = str(storage_config.get("s3SecretKey") or "").strip()
        if endpoint and bucket and access_key and secret_key:
            try:
                import boto3

                client = boto3.client(
                    "s3",
                    endpoint_url=endpoint,
                    aws_access_key_id=access_key,
                    aws_secret_access_key=secret_key,
                )
                if is_full:
                    prefix = f"edda/models/{adapter_key}"
                    log(f"[Storage] Uploading full checkpoint directory ({size_mb} MB) to s3://{bucket}/{prefix}/...")
                    for root, _, files in os.walk(adapter_dir):
                        for fname in files:
                            full_path = Path(root) / fname
                            rel_path = full_path.relative_to(adapter_dir).as_posix()
                            client.upload_file(str(full_path), bucket, f"{prefix}/{rel_path}")
                    return ("s3", f"s3://{bucket}/{prefix}/", size_mb)

                log(f"[Storage] Uploading LoRA '{adapter_key}' to S3 bucket '{bucket}'...")
                with tempfile.TemporaryDirectory() as tmpdir:
                    tar_path = Path(tmpdir) / f"{adapter_key}.tar.gz"
                    tar_mb = _pack_dir_tar_gz(adapter_dir, tar_path)
                    object_key = f"edda/adapters/{adapter_key}.tar.gz"
                    client.upload_file(str(tar_path), bucket, object_key)
                return ("s3", f"s3://{bucket}/{object_key}", tar_mb)
            except Exception as exc:
                if is_full:
                    raise RuntimeError(f"全参模型上传 S3/OSS 失败（不回落控制面归档）：{exc}") from exc
                log(f"[Storage] S3 upload failed ({exc}); falling back to Control Plane storage...")

    if is_full:
        log(
            f"[Storage] Full checkpoint ({size_mb} MB) kept in local worker cache '{adapter_dir}' "
            "(configure S3/OSS, Hugging Face, or shared_fs for cross-node inference)."
        )
        return ("worker_cache", f"worker-cache://{adapter_key}", size_mb)

    log(f"[Storage] Archiving LoRA '{adapter_key}' to Edda Control Plane...")
    return _upload_local_chunked(
        adapter_dir,
        adapter_key,
        server_http_url,
        worker_token,
        log_fn=log,
        sync_budget_sec=None,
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
    artifact_type: str = "lora",
) -> Path:
    """
    Ensures LoRA adapter or Full-FT checkpoint files exist locally and returns the model directory.
    """
    is_full = artifact_type == "full"
    marker_file = "config.json" if is_full else "adapter_config.json"

    if storage_type == "shared_fs" and storage_uri.startswith("shared_fs://"):
        shared_root = str((storage_config or {}).get("sharedFsDir") or "").strip()
        if not shared_root:
            raise RuntimeError("未配置 sharedFsDir，无法读取 shared_fs:// 权重")
        rel = storage_uri[len("shared_fs://") :].lstrip("/")
        direct_dir = Path(shared_root).expanduser() / rel
        if (direct_dir / marker_file).is_file():
            return direct_dir
        raise FileNotFoundError(f"共享目录中未找到权重目录：{direct_dir}")

    sub_folder = "models" if is_full else "loras"
    dest_dir = cache_root / sub_folder / adapter_key
    if (dest_dir / marker_file).is_file():
        return dest_dir

    if storage_type == "worker_cache":
        raise FileNotFoundError(
            f"权重 '{adapter_key}' 仅缓存在原训练卡本地（worker_cache），当前节点无法跨机读取；请配置 S3/OSS、HF 或共享目录后重新同步。"
        )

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
        if object_key.endswith("/") or is_full:
            prefix = object_key.rstrip("/") + "/"
            paginator = client.get_paginator("list_objects_v2")
            found_any = False
            for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
                for item in page.get("Contents", []):
                    key = item["Key"]
                    rel = key[len(prefix) :]
                    if not rel or rel.endswith("/"):
                        continue
                    target = dest_dir / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    client.download_file(bucket, key, str(target))
                    found_any = True
            if not found_any:
                raise FileNotFoundError(f"S3 目录为空：{storage_uri}")
            return dest_dir

        with tempfile.TemporaryDirectory() as tmpdir:
            tar_path = Path(tmpdir) / f"{adapter_key}.tar.gz"
            client.download_file(bucket, object_key, str(tar_path))
            _safe_extract_tar_gz(tar_path, dest_dir)
        return dest_dir

    # Control Plane local archive (LoRA only)
    url = (
        f"{server_http_url.rstrip('/')}/api/worker/loras/"
        f"{urllib.parse.quote(adapter_key)}/download?token={urllib.parse.quote(worker_token)}"
    )
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {worker_token}",
            "User-Agent": WORKER_USER_AGENT,
        },
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tar_path = Path(tmpdir) / f"{adapter_key}.tar.gz"
        with urllib.request.urlopen(req, timeout=300) as resp, open(tar_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        _safe_extract_tar_gz(tar_path, dest_dir)
    return dest_dir
