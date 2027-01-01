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
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

WORKER_USER_AGENT = "EddaWorker/2.2"

_bridge = None


def configure_bridge(cache_root: Path, name: str, ws_url: str):
    """Opt in one worker and one origin. Only reverse SSH on loopback is supported."""
    global _bridge
    _bridge = None
    path = cache_root / "worker-bridge.json"
    if not path.is_file():
        return None
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        port = cfg["port"]
        parsed = urllib.parse.urlsplit(ws_url)
        if (cfg["node"] != name or cfg["server"] != ws_url or parsed.scheme != "wss"
                or parsed.path != "/ws/worker" or parsed.query or parsed.fragment
                or not isinstance(port, int) or not 1024 <= port <= 65535):
            return None
    except (OSError, ValueError, TypeError, KeyError):
        return None
    _bridge = ("https://" + parsed.netloc, "http://127.0.0.1:" + str(port))
    # WebSocket clients can inherit a cluster-wide HTTP proxy.
    bypass = os.getenv("no_proxy") or os.getenv("NO_PROXY", "")
    if "127.0.0.1" not in bypass.split(","):
        os.environ["no_proxy"] = os.environ["NO_PROXY"] = (bypass + ",127.0.0.1").strip(",")
    return f"ws://127.0.0.1:{port}/ws/worker"


class _BridgeSession:
    """Route only worker files over the tunnel. Retain normal chunk/retry semantics."""
    def __init__(self, public, direct, bridge):
        self.public = public
        self.direct = direct
        self.direct.trust_env = False
        self.origin, self.local = bridge
        self.unavailable = threading.Event()

    def _request(self, method, url, **kwargs):
        if not self.unavailable.is_set() and url.startswith((
            self.origin + "/api/worker/datasets/", self.origin + "/api/worker/loras/"
        )):
            try:
                return self.direct.request(method, self.local + url[len(self.origin):],
                                           allow_redirects=False, **kwargs)
            except OSError:
                self.unavailable.set()
                print("[Storage] SSH link unavailable; switching to HTTPS.", flush=True)
                # Lost upload acknowledgements must pass through send_chunk's
                # status check before replaying the final POST.
                if method == "POST":
                    raise
        return self.public.request(method, url, allow_redirects=False, **kwargs)

    def get(self, url, **kwargs):
        return self._request("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self._request("POST", url, **kwargs)

    def close(self):
        self.direct.close()
        self.public.close()


def _create_http_session(pool_size: int = 16):
    """Creates a requests.Session with HTTP Keep-Alive connection pooling when requests is available."""
    try:
        import requests
        from requests.adapters import HTTPAdapter

        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=0)
        sess.mount("http://", adapter)
        sess.mount("https://", adapter)
        sess.headers.update({"User-Agent": WORKER_USER_AGENT})
        if _bridge:
            direct = requests.Session()
            direct.mount("http://", HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=0))
            direct.headers.update({"User-Agent": WORKER_USER_AGENT})
            return _BridgeSession(sess, direct, _bridge)
        return sess
    except Exception:
        return None


def _build_s3_transfer_config():
    try:
        from boto3.s3.transfer import TransferConfig

        return TransferConfig(
            multipart_threshold=8 * 1024 * 1024,
            multipart_chunksize=8 * 1024 * 1024,
            max_concurrency=8,
            use_threads=True,
        )
    except Exception:
        return None


class TransferAbortedError(RuntimeError):
    """Raised when a dataset/artifact transfer is stopped by user request or HTTP 410 Gone."""

    def __init__(self, message: str = "Transfer aborted", *, http_410: bool = False):
        super().__init__(message)
        self.http_410 = bool(http_410)


def _is_http_410(exc: Exception) -> bool:
    if isinstance(exc, urllib.error.HTTPError) and exc.code == 410:
        return True
    resp = getattr(exc, "response", None)
    return getattr(resp, "status_code", None) == 410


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
    """
    Deterministically packs src_dir into a fast-compressed .tar.gz (level 1 gzip, mtime=0, sorted entries)
    so packing is 6-8x faster on BF16 safetensors and resumed chunk uploads always share an identical SHA-256.
    """
    def _norm_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.mtime = 0
        ti.uid = 0
        ti.gid = 0
        ti.uname = ""
        ti.gname = ""
        return ti

    with open(tar_path, "wb") as raw_f, gzip.GzipFile(
        filename="", mode="wb", fileobj=raw_f, compresslevel=1, mtime=0
    ) as gz_f:
        with tarfile.open(fileobj=gz_f, mode="w") as tar:
            for item in sorted(src_dir.iterdir(), key=lambda p: p.name):
                tar.add(item, arcname=item.name, filter=_norm_tarinfo)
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


def _fetch_ranged_bytes_resumable(
    base_url: str,
    extra_query: str,
    worker_token: str,
    headers: Dict[str, str],
    offset: int,
    length: int,
    session=None,
    stop_check: Optional[Callable[[], bool]] = None,
    min_subchunk: int = 16 * 1024,
    max_zero_progress_failures: int = 8,
    read_timeout: float = 30.0,
) -> Tuple[bytes, Dict[str, str]]:
    """
    Fetches [offset, offset + length) resiliently over lossy/reset-prone tunnels.
    Streams response pieces incrementally so mid-stream IncompleteRead / connection resets
    preserve already-received bytes, resume from the exact next byte offset, and adaptively
    shrink the requested sub-chunk size (e.g. 128KB -> 64KB -> 32KB -> 16KB).
    """
    collected = bytearray()
    first_headers: Dict[str, str] = {}
    cur_offset = offset
    remaining = length
    sub_len = length
    zero_progress_failures = 0
    last_err: Optional[Exception] = None
    sep = f"{extra_query}&" if extra_query else ""

    while remaining > 0:
        if stop_check and stop_check():
            raise TransferAbortedError("Transfer stopped by user")

        want = min(remaining, sub_len)
        url = (
            f"{base_url}?{sep}offset={cur_offset}&len={want}"
            f"&token={urllib.parse.quote(worker_token)}"
        )
        got_this_try = bytearray()
        resp_headers: Dict[str, str] = {}
        try:
            if session is not None:
                with session.get(url, headers=headers, timeout=(15, read_timeout), stream=True) as resp:
                    if resp.status_code == 410:
                        raise TransferAbortedError(
                            "Control Plane returned HTTP 410 Gone (transfer aborted)", http_410=True
                        )
                    resp.raise_for_status()
                    resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                    if not first_headers:
                        first_headers = resp_headers
                    if "x-total-bytes" not in resp_headers:
                        # Legacy server returned entire payload without range headers
                        for piece in resp.iter_content(chunk_size=16384):
                            if stop_check and stop_check():
                                raise TransferAbortedError("Transfer stopped by user")
                            if piece:
                                got_this_try.extend(piece)
                        return bytes(got_this_try), resp_headers
                    for piece in resp.iter_content(chunk_size=16384):
                        if stop_check and stop_check():
                            raise TransferAbortedError("Transfer stopped by user")
                        if piece:
                            got_this_try.extend(piece)
            else:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=read_timeout) as resp:
                    resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                    if not first_headers:
                        first_headers = resp_headers
                    if "x-total-bytes" not in resp_headers:
                        while True:
                            if stop_check and stop_check():
                                raise TransferAbortedError("Transfer stopped by user")
                            piece = resp.read(16384)
                            if not piece:
                                break
                            got_this_try.extend(piece)
                        return bytes(got_this_try), resp_headers
                    while True:
                        if stop_check and stop_check():
                            raise TransferAbortedError("Transfer stopped by user")
                        piece = resp.read(16384)
                        if not piece:
                            break
                        got_this_try.extend(piece)

            expected_hdr = resp_headers.get("x-chunk-length")
            expected_len = int(expected_hdr) if expected_hdr is not None else want
            if expected_len == 0:
                break
            if len(got_this_try) > expected_len:
                got_this_try = got_this_try[:expected_len]

            if got_this_try:
                collected.extend(got_this_try)
                cur_offset += len(got_this_try)
                remaining -= len(got_this_try)

            # Server reached EOF cleanly (final chunk shorter than requested chunk_size)
            if expected_len < want and len(got_this_try) == expected_len:
                break

            if len(got_this_try) == expected_len:
                zero_progress_failures = 0
                continue

            # Partial read without raising exception -> shrink sub-chunk & resume from next byte
            last_err = IOError(f"Short chunk read ({len(got_this_try)} != {expected_len})")
            if len(got_this_try) > 0:
                zero_progress_failures = 0
                sub_len = max(min_subchunk, min(sub_len // 2, max(min_subchunk, len(got_this_try))))
                _sleep_interruptible(0.5, stop_check)
                continue
            zero_progress_failures += 1
        except TransferAbortedError:
            raise
        except Exception as exc:
            if _is_http_410(exc):
                raise TransferAbortedError(
                    "Control Plane returned HTTP 410 Gone (transfer aborted)", http_410=True
                ) from exc
            last_err = exc
            if got_this_try:
                # Keep every byte received before IncompleteRead / TCP reset!
                take = min(len(got_this_try), want)
                collected.extend(got_this_try[:take])
                cur_offset += take
                remaining -= take
                zero_progress_failures = 0
                sub_len = max(min_subchunk, min(sub_len // 2, max(min_subchunk, take)))
                _sleep_interruptible(0.8, stop_check)
                continue
            zero_progress_failures += 1
            sub_len = max(min_subchunk, sub_len // 2)

        if zero_progress_failures >= max_zero_progress_failures:
            raise RuntimeError(
                f"Chunk download failed at offset={cur_offset} "
                f"(received {len(collected)}/{length} bytes): {last_err}"
            ) from last_err
        _sleep_interruptible(min(8.0, 1.0 * zero_progress_failures), stop_check)

    return bytes(collected), first_headers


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
    with disk-backed resumability, streaming byte-level resume on IncompleteRead, adaptive sub-chunking,
    parallel chunk fetches, stop support, and SHA-256 verification.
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
    session = _create_http_session(pool_size=12)

    def fetch_chunk(offset: int, length: int) -> Tuple[bytes, Dict[str, str]]:
        return _fetch_ranged_bytes_resumable(
            base_url=base_url,
            extra_query="encoding=gzip",
            worker_token=worker_token,
            headers=headers,
            offset=offset,
            length=length,
            session=session,
            stop_check=stop_check,
            min_subchunk=16 * 1024,
            max_zero_progress_failures=8,
            read_timeout=30.0,
        )

    started = time.time()
    try:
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
            ds_workers_cfg = max(1, min(8, int(os.environ.get("EDDA_DATASET_WORKERS", "4"))))
            workers = min(ds_workers_cfg, len(missing_indices))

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
    finally:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass


def _is_complete_artifact_dir(dir_path: Path, artifact_type: str = "lora") -> bool:
    """
    Verifies that a local/cached adapter or full-model directory contains BOTH
    its configuration file AND actual non-empty weight files (including all shards
    referenced by a safetensors/bin index if present). Never treat a lone config
    JSON file as a valid cache hit.
    """
    if not dir_path.is_dir():
        return False

    is_full = artifact_type == "full"
    marker_name = "config.json" if is_full else "adapter_config.json"
    marker = dir_path / marker_name
    try:
        if not marker.is_file() or marker.stat().st_size <= 2:
            return False
    except OSError:
        return False

    index_candidates = (
        ["model.safetensors.index.json", "pytorch_model.bin.index.json"]
        if is_full
        else ["adapter_model.safetensors.index.json", "adapter_model.bin.index.json"]
    )
    for idx_name in index_candidates:
        idx_path = dir_path / idx_name
        if idx_path.is_file():
            try:
                payload = json.loads(idx_path.read_text(encoding="utf-8"))
                weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
                if not isinstance(weight_map, dict) or not weight_map:
                    return False
                required_files = set(str(v) for v in weight_map.values() if v)
                if not required_files:
                    return False
                for rel_name in required_files:
                    shard = dir_path / rel_name
                    if not shard.is_file() or shard.stat().st_size <= 0:
                        return False
                return True
            except Exception:
                return False

    weight_patterns = (
        ("*.safetensors", "*.bin")
        if is_full
        else ("adapter_model*.safetensors", "adapter_model*.bin")
    )
    for pat in weight_patterns:
        for candidate in dir_path.glob(pat):
            try:
                if candidate.is_file() and candidate.stat().st_size > 0:
                    return True
            except OSError:
                continue
    return False


def _atomic_replace_dir(staging_dir: Path, dest_dir: Path) -> None:
    """Atomically publishes a validated staging directory into dest_dir."""
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir: Optional[Path] = None
    try:
        if dest_dir.exists():
            backup_dir = dest_dir.parent / f".{dest_dir.name}.old_{os.getpid()}_{int(time.time() * 1000)}"
            os.replace(dest_dir, backup_dir)
        os.replace(staging_dir, dest_dir)
        if backup_dir and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
    except Exception:
        if backup_dir and backup_dir.exists() and not dest_dir.exists():
            try:
                os.replace(backup_dir, dest_dir)
            except Exception:
                pass
        raise


def _upload_local_chunked(
    adapter_dir: Path,
    adapter_key: str,
    server_http_url: str,
    worker_token: str,
    log_fn: Optional[Callable[[str], None]] = None,
    sync_budget_sec: Optional[float] = None,
    on_complete_bg: Optional[Callable[[str, str, float], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Tuple[str, str, float]:
    del sync_budget_sec, on_complete_bg  # Always complete LoRA upload synchronously for cross-node reliability

    if stop_check and stop_check():
        raise TransferAbortedError("Adapter upload stopped before packing")

    log = log_fn or (lambda msg: print(msg, flush=True))
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"edda_tar_{adapter_key}_"))
    pack_t0 = time.time()
    tar_path = tmp_dir / f"{adapter_key}.tar.gz"
    try:
        size_mb = _pack_dir_tar_gz(adapter_dir, tar_path)
        data = tar_path.read_bytes()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if stop_check and stop_check():
        raise TransferAbortedError("Adapter upload stopped after packing")

    archive_sha = hashlib.sha256(data).hexdigest()

    chunk_mb = max(0.25, min(8.0, float(os.environ.get("EDDA_UPLOAD_CHUNK_MB", "1"))))
    chunk_size = int(chunk_mb * 1024 * 1024)
    total_chunks = max(1, math.ceil(len(data) / chunk_size))
    max_workers_cfg = max(1, min(16, int(os.environ.get("EDDA_UPLOAD_WORKERS", "8"))))
    workers = min(max_workers_cfg, max(1, total_chunks - 1))

    base_lora_url = f"{server_http_url.rstrip('/')}/api/worker/loras/{urllib.parse.quote(adapter_key)}"
    headers = {
        "Authorization": f"Bearer {worker_token}",
        "Content-Type": "application/octet-stream",
        "User-Agent": WORKER_USER_AGENT,
    }
    session = _create_http_session(pool_size=max(12, workers + 4))

    # Best-effort resume / idempotent-completion query
    def _query_upload_status() -> Dict[str, Any]:
        status_url = f"{base_lora_url}/upload-status?token={urllib.parse.quote(worker_token)}"
        if session is not None:
            r = session.get(status_url, headers={"Authorization": f"Bearer {worker_token}"}, timeout=(10, 15))
            if r.status_code == 410:
                raise TransferAbortedError(
                    "Control Plane returned HTTP 410 Gone (run deleted/aborted)", http_410=True
                )
            if r.ok:
                return r.json() or {}
            return {}
        req = urllib.request.Request(
            status_url,
            headers={"Authorization": f"Bearer {worker_token}", "User-Agent": WORKER_USER_AGENT},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8")) or {}

    existing_chunks: Dict[int, int] = {}
    try:
        status_payload = _query_upload_status()
        if status_payload.get("completed"):
            remote_sha = str(status_payload.get("sha256") or "").strip().lower()
            if not remote_sha or remote_sha == archive_sha:
                log(
                    f"[Storage] LoRA archive '{adapter_key}' already assembled on Control Plane "
                    "(sha256 verified); skipping redundant upload."
                )
                if session is not None:
                    try:
                        session.close()
                    except Exception:
                        pass
                return (
                    str(status_payload.get("storageType", "local")),
                    str(status_payload.get("storageUri", f"local://{adapter_key}.tar.gz")),
                    float(status_payload.get("sizeMb", size_mb)),
                )
        raw_existing = status_payload.get("existing") or {}
        existing_chunks = {int(k): int(v) for k, v in raw_existing.items()}
    except TransferAbortedError:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass
        raise
    except Exception as exc:
        if _is_http_410(exc):
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass
            raise TransferAbortedError(
                "Control Plane returned HTTP 410 Gone (run deleted/aborted)", http_410=True
            ) from exc
        existing_chunks = {}

    pending_indices = []
    skipped_chunks = 0
    for idx in range(total_chunks - 1):
        expected_len = min(chunk_size, len(data) - idx * chunk_size)
        if existing_chunks.get(idx) == expected_len:
            skipped_chunks += 1
        else:
            pending_indices.append(idx)

    started = time.time()
    log(
        f"[Storage] Uploading LoRA archive ({size_mb} MB packed in {started - pack_t0:.1f}s, "
        f"{total_chunks}x {chunk_mb:g}MB chunks, {workers}x parallel"
        + (", keep-alive" if session is not None else "")
        + (f", resumed {skipped_chunks}" if skipped_chunks else "")
        + ") to Control Plane..."
    )

    abort_ev = threading.Event()

    def _aborted() -> bool:
        return abort_ev.is_set() or bool(stop_check and stop_check())

    def send_chunk(idx: int, finalize: bool = False) -> Dict[str, Any]:
        chunk = b"" if finalize else data[idx * chunk_size : (idx + 1) * chunk_size]
        url = (
            f"{base_lora_url}/upload-chunk"
            f"?index={idx}&total={total_chunks}&token={urllib.parse.quote(worker_token)}"
            + (f"&sha256={archive_sha}" if (finalize or idx == total_chunks - 1) else "")
            + ("&finalize=1" if finalize else "")
        )
        last_err: Optional[Exception] = None
        is_final_call = bool(finalize or idx == total_chunks - 1)
        for attempt in range(6):
            if _aborted():
                raise TransferAbortedError("Adapter upload stopped by user")
            # If retrying the final chunk after a lost response, check whether the server
            # already assembled the archive and cleaned up .chunks so we never fail on missing chunk 0.
            if is_final_call and attempt > 0:
                try:
                    st = _query_upload_status()
                    if st.get("completed"):
                        remote_sha = str(st.get("sha256") or "").strip().lower()
                        if not remote_sha or remote_sha == archive_sha:
                            log(
                                f"[Storage] Final chunk response was lost, but archive '{adapter_key}' "
                                "is confirmed assembled on Control Plane."
                            )
                            return st
                except TransferAbortedError:
                    abort_ev.set()
                    raise
                except Exception:
                    pass
            try:
                if session is not None:
                    resp = session.post(url, data=chunk, headers=headers, timeout=(15, 45))
                    if resp.status_code == 410:
                        abort_ev.set()
                        raise TransferAbortedError(
                            "Control Plane returned HTTP 410 Gone (run deleted/aborted)", http_410=True
                        )
                    resp.raise_for_status()
                    return resp.json()
                req = urllib.request.Request(url, data=chunk, method="POST", headers=headers)
                with urllib.request.urlopen(req, timeout=45) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except TransferAbortedError:
                abort_ev.set()
                raise
            except Exception as exc:
                if _is_http_410(exc):
                    abort_ev.set()
                    raise TransferAbortedError(
                        "Control Plane returned HTTP 410 Gone (run deleted/aborted)", http_410=True
                    ) from exc
                last_err = exc
                if attempt < 5:
                    _sleep_interruptible(min(8.0, 1.0 * (attempt + 1)), _aborted)
        raise RuntimeError(f"LoRA chunk {idx}/{total_chunks} upload failed: {last_err}") from last_err

    completed = skipped_chunks
    report_every = max(1, total_chunks // 8)
    try:
        if pending_indices:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(send_chunk, idx) for idx in pending_indices]
                try:
                    for fut in as_completed(futures):
                        fut.result()
                        if _aborted():
                            abort_ev.set()
                            raise TransferAbortedError("Adapter upload stopped by user")
                        completed += 1
                        if completed % report_every == 0 or completed == total_chunks - 1:
                            elapsed = time.time() - started
                            sent_mb = min(size_mb, round((completed * chunk_size) / (1024 * 1024), 1))
                            uploaded_now_mb = max(0.0, ((completed - skipped_chunks) * chunk_size) / (1024 * 1024))
                            speed_mb = uploaded_now_mb / max(0.1, elapsed)
                            log(
                                f"[Storage] Upload progress: {sent_mb}/{size_mb} MB "
                                f"({completed}/{total_chunks}, {speed_mb:.2f} MB/s)"
                            )
                except TransferAbortedError:
                    abort_ev.set()
                    for f in futures:
                        f.cancel()
                    raise

        if _aborted():
            raise TransferAbortedError("Adapter upload stopped before finalize")

        # Send final chunk strictly last so the server verifies SHA-256 and assembles atomically
        last_idx = total_chunks - 1
        last_len = len(data) - last_idx * chunk_size
        if existing_chunks.get(last_idx) == last_len:
            last_payload = send_chunk(last_idx, finalize=True)
        else:
            last_payload = send_chunk(last_idx, finalize=False)
    finally:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass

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
    stop_check: Optional[Callable[[], bool]] = None,
) -> Tuple[str, str, float]:
    """
    Uploads LoRA or Full-FT weights according to storage_config ('hf' | 's3' | 'shared_fs' | 'local').
    For Full-FT checkpoints, never streams tens of GB through the Control Plane HTTP archive.
    """
    if stop_check and stop_check():
        raise TransferAbortedError("Adapter upload stopped by user")

    mode = str((storage_config or {}).get("mode", "local"))
    log = log_fn or (lambda msg: print(msg, flush=True))
    is_full = artifact_type == "full"
    size_mb = _dir_size_mb(adapter_dir)

    if mode == "shared_fs":
        shared_root = str(storage_config.get("sharedFsDir") or "").strip()
        if shared_root:
            if stop_check and stop_check():
                raise TransferAbortedError("Adapter upload stopped by user")
            dest = Path(shared_root).expanduser() / ("models" if is_full else "adapters") / adapter_key
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.resolve() != adapter_dir.resolve():
                staging = dest.parent / f".{adapter_key}.staging_{os.getpid()}_{int(time.time() * 1000)}"
                try:
                    shutil.copytree(adapter_dir, staging)
                    if not _is_complete_artifact_dir(staging, artifact_type):
                        raise RuntimeError(f"共享目录写入校验失败：权重目录不完整 ({adapter_key})")
                    _atomic_replace_dir(staging, dest)
                finally:
                    if staging.exists():
                        shutil.rmtree(staging, ignore_errors=True)
            rel = f"{'models' if is_full else 'adapters'}/{adapter_key}"
            log(f"[Storage] Saved artifact to shared directory: {dest} ({size_mb} MB)")
            return ("shared_fs", f"shared_fs://{rel}", size_mb)

    if mode == "hf":
        hf_token = str(storage_config.get("hfToken") or "").strip()
        hf_repo = str(storage_config.get("hfRepoId") or "").strip()
        if hf_token and hf_repo:
            if stop_check and stop_check():
                raise TransferAbortedError("Adapter upload stopped by user")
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
            except TransferAbortedError:
                raise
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
                tcfg = _build_s3_transfer_config()
                if is_full:
                    prefix = f"edda/models/{adapter_key}"
                    log(f"[Storage] Uploading full checkpoint directory ({size_mb} MB) to s3://{bucket}/{prefix}/...")
                    for root, _, files in os.walk(adapter_dir):
                        for fname in files:
                            if stop_check and stop_check():
                                raise TransferAbortedError("Adapter upload stopped by user")
                            full_path = Path(root) / fname
                            rel_path = full_path.relative_to(adapter_dir).as_posix()
                            client.upload_file(str(full_path), bucket, f"{prefix}/{rel_path}", Config=tcfg)
                    return ("s3", f"s3://{bucket}/{prefix}/", size_mb)

                if stop_check and stop_check():
                    raise TransferAbortedError("Adapter upload stopped by user")
                log(f"[Storage] Uploading LoRA '{adapter_key}' to S3 bucket '{bucket}'...")
                with tempfile.TemporaryDirectory() as tmpdir:
                    tar_path = Path(tmpdir) / f"{adapter_key}.tar.gz"
                    tar_mb = _pack_dir_tar_gz(adapter_dir, tar_path)
                    if stop_check and stop_check():
                        raise TransferAbortedError("Adapter upload stopped by user")
                    object_key = f"edda/adapters/{adapter_key}.tar.gz"
                    client.upload_file(str(tar_path), bucket, object_key, Config=tcfg)
                return ("s3", f"s3://{bucket}/{object_key}", tar_mb)
            except TransferAbortedError:
                raise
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
        stop_check=stop_check,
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
    stop_check: Optional[Callable[[], bool]] = None,
) -> Path:
    """
    Ensures LoRA adapter or Full-FT checkpoint files exist locally and returns the model directory.
    """
    if stop_check and stop_check():
        raise TransferAbortedError("Adapter download stopped by user")

    is_full = artifact_type == "full"

    if storage_type == "shared_fs" and storage_uri.startswith("shared_fs://"):
        shared_root = str((storage_config or {}).get("sharedFsDir") or "").strip()
        if not shared_root:
            raise RuntimeError("未配置 sharedFsDir，无法读取 shared_fs:// 权重")
        rel = storage_uri[len("shared_fs://") :].lstrip("/")
        direct_dir = Path(shared_root).expanduser() / rel
        if _is_complete_artifact_dir(direct_dir, artifact_type):
            return direct_dir
        raise FileNotFoundError(f"共享目录中未找到完整权重目录（缺少配置或权重文件）：{direct_dir}")

    sub_folder = "models" if is_full else "loras"
    dest_dir = cache_root / sub_folder / adapter_key
    if _is_complete_artifact_dir(dest_dir, artifact_type):
        return dest_dir

    if storage_type == "worker_cache":
        raise FileNotFoundError(
            f"权重 '{adapter_key}' 仅缓存在原训练卡本地（worker_cache），当前节点无法跨机读取；请配置 S3/OSS、HF 或共享目录后重新同步。"
        )

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = dest_dir.parent / f".{adapter_key}.dl_{os.getpid()}_{int(time.time() * 1000)}"
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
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
            shutil.copytree(src, staging_dir, dirs_exist_ok=True)
            if not _is_complete_artifact_dir(staging_dir, artifact_type):
                raise RuntimeError(f"HF 下载的权重目录不完整，缺少权重文件或分片：{storage_uri}")
            _atomic_replace_dir(staging_dir, dest_dir)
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
            tcfg = _build_s3_transfer_config()
            if object_key.endswith("/") or is_full:
                prefix = object_key.rstrip("/") + "/"
                paginator = client.get_paginator("list_objects_v2")
                found_any = False
                for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
                    for item in page.get("Contents", []):
                        if stop_check and stop_check():
                            raise TransferAbortedError("Adapter download stopped by user")
                        key = item["Key"]
                        rel = key[len(prefix) :]
                        if not rel or rel.endswith("/"):
                            continue
                        target = staging_dir / rel
                        target.parent.mkdir(parents=True, exist_ok=True)
                        client.download_file(bucket, key, str(target), Config=tcfg)
                        found_any = True
                if not found_any:
                    raise FileNotFoundError(f"S3 目录为空：{storage_uri}")
            else:
                with tempfile.TemporaryDirectory() as tmpdir:
                    tar_path = Path(tmpdir) / f"{adapter_key}.tar.gz"
                    client.download_file(bucket, object_key, str(tar_path), Config=tcfg)
                    if stop_check and stop_check():
                        raise TransferAbortedError("Adapter download stopped by user")
                    _safe_extract_tar_gz(tar_path, staging_dir)

            if not _is_complete_artifact_dir(staging_dir, artifact_type):
                raise RuntimeError(f"S3 下载的权重目录不完整，缺少权重文件或分片：{storage_uri}")
            _atomic_replace_dir(staging_dir, dest_dir)
            return dest_dir

        # Control Plane local archive (LoRA only): parallel Keep-Alive ranged chunks with fallback
        base_url = (
            f"{server_http_url.rstrip('/')}/api/worker/loras/"
            f"{urllib.parse.quote(adapter_key)}/download"
        )
        headers = {
            "Authorization": f"Bearer {worker_token}",
            "User-Agent": WORKER_USER_AGENT,
        }
        chunk_size = max(256 * 1024, min(8 * 1024 * 1024, int(float(os.environ.get("EDDA_DOWNLOAD_CHUNK_MB", "1")) * 1024 * 1024)))
        dl_workers = max(1, min(16, int(os.environ.get("EDDA_DOWNLOAD_WORKERS", "8"))))
        session = _create_http_session(pool_size=max(12, dl_workers + 4))

        dl_abort_ev = threading.Event()

        def _dl_aborted() -> bool:
            return dl_abort_ev.is_set() or bool(stop_check and stop_check())

        def fetch_lora_chunk(offset: int, length: int) -> Tuple[bytes, Dict[str, str]]:
            try:
                return _fetch_ranged_bytes_resumable(
                    base_url=base_url,
                    extra_query="",
                    worker_token=worker_token,
                    headers=headers,
                    offset=offset,
                    length=length,
                    session=session,
                    stop_check=_dl_aborted,
                    min_subchunk=64 * 1024,
                    max_zero_progress_failures=8,
                    read_timeout=45.0,
                )
            except TransferAbortedError:
                dl_abort_ev.set()
                raise

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tar_path = Path(tmpdir) / f"{adapter_key}.tar.gz"
                first_bytes, first_hdrs = fetch_lora_chunk(0, chunk_size)

                if "x-total-bytes" not in first_hdrs:
                    # Legacy server returned full archive in one response
                    tar_path.write_bytes(first_bytes)
                else:
                    total_bytes = int(first_hdrs["x-total-bytes"])
                    expected_sha = str(first_hdrs.get("x-file-sha256") or "").strip().lower()
                    total_chunks = max(1, math.ceil(total_bytes / chunk_size))
                    parts: Dict[int, bytes] = {0: first_bytes}

                    if total_chunks > 1:
                        def dl_one(idx: int) -> Tuple[int, bytes]:
                            if _dl_aborted():
                                raise TransferAbortedError("Adapter download stopped by user")
                            off = idx * chunk_size
                            want = min(chunk_size, total_bytes - off)
                            b, _ = fetch_lora_chunk(off, want)
                            if len(b) != want:
                                raise IOError(f"LoRA chunk {idx} mismatch ({len(b)} != {want})")
                            return idx, b

                        with ThreadPoolExecutor(max_workers=min(dl_workers, total_chunks - 1)) as pool:
                            futs = [pool.submit(dl_one, idx) for idx in range(1, total_chunks)]
                            try:
                                for fut in as_completed(futs):
                                    idx, b = fut.result()
                                    parts[idx] = b
                            except TransferAbortedError:
                                dl_abort_ev.set()
                                for f in futs:
                                    f.cancel()
                                raise

                    hasher = hashlib.sha256() if expected_sha else None
                    with open(tar_path, "wb") as out:
                        for idx in range(total_chunks):
                            chunk_b = parts[idx]
                            if hasher:
                                hasher.update(chunk_b)
                            out.write(chunk_b)

                    if hasher:
                        actual_sha = hasher.hexdigest()
                        if actual_sha != expected_sha:
                            raise RuntimeError(
                                f"LoRA download SHA-256 mismatch ({actual_sha[:12]} != {expected_sha[:12]})"
                            )

                _safe_extract_tar_gz(tar_path, staging_dir)
        finally:
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass

        if not _is_complete_artifact_dir(staging_dir, artifact_type):
            raise RuntimeError(f"解压后的权重目录不完整，缺少配置或权重文件：{adapter_key}")
        _atomic_replace_dir(staging_dir, dest_dir)
        return dest_dir
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
