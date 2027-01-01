#!/usr/bin/env bash
set -euo pipefail

# Edda — Universal Linux / Domestic Cloud GPU Worker Launcher (AutoDL / CompShare / Any CUDA Host)
# Usage:
#   ./scripts/start_linux_worker.sh <server_ws_url> <worker_token> [role: infer|train|both] [node_name] [base_model] [engine: transformers|vllm] [gpu_index]
# Example (Inference card on GPU 0 with vLLM Prefix Caching):
#   ./scripts/start_linux_worker.sh wss://edda.yourdomain.com/ws/worker edda_wk_xxx infer gpu-infer-1 Qwen/Qwen3-14B vllm 0
# Example (On-demand training card):
#   ./scripts/start_linux_worker.sh wss://edda.yourdomain.com/ws/worker edda_wk_xxx train gpu-train-1 Qwen/Qwen3-14B transformers 0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SERVER_WS_URL="${1:?Missing SERVER_WS_URL (e.g. wss://edda.yourdomain.com/ws/worker)}"
WORKER_TOKEN="${2:?Missing WORKER_TOKEN from Edda Nodes & Access}"
ROLE="${3:-both}"
NODE_NAME="${4:-gpu-${ROLE}-1}"
BASE_MODEL="${5:-Qwen/Qwen3-14B}"
ENGINE="${6:-transformers}"
GPU_INDEX="${7:-}"

# Prefer conda / PyTorch Python when present (common in AutoDL / CompShare / domestic GPU images)
if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python3" ]]; then
  export PATH="${CONDA_PREFIX}/bin:${PATH}"
else
  for candidate in \
    "/usr/local/miniconda3/envs/py312/bin/python3" \
    "/opt/conda/bin/python3" \
    "/root/miniconda3/bin/python3" \
    "/usr/local/miniconda3/bin/python3"; do
    if [[ -x "${candidate}" ]]; then
      cand_dir="$(dirname "${candidate}")"
      if [[ ":${PATH}:" != *":${cand_dir}:"* ]]; then
        export PATH="${cand_dir}:${PATH}"
      fi
      break
    fi
  done
fi
PYTHON_BIN="$(command -v python3)"

# Auto-detect common domestic cloud data disks (AutoDL / CompShare / general Linux)
if [[ -z "${EDDA_DATA_ROOT:-}" ]]; then
  if [[ -d "/root/autodl-tmp" ]]; then
    EDDA_DATA_ROOT="/root/autodl-tmp"
  elif [[ -d "/root/gpufree-data" ]]; then
    EDDA_DATA_ROOT="/root/gpufree-data"
  elif [[ -d "/data" && -w "/data" ]]; then
    EDDA_DATA_ROOT="/data"
  else
    EDDA_DATA_ROOT="${PROJECT_DIR}"
  fi
fi

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-${EDDA_DATA_ROOT}/hf_cache}"
export EDDA_MODEL_SOURCE="${EDDA_MODEL_SOURCE:-modelscope}"
export EDDA_MODELS_DIR="${EDDA_MODELS_DIR:-${EDDA_DATA_ROOT}/models}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"
CACHE_DIR="${EDDA_CACHE_DIR:-${EDDA_DATA_ROOT}/edda_cache}"
MAX_MODEL_LEN="${EDDA_MAX_MODEL_LEN:-24576}"
# Optional, separately provisioned environment for bulk extraction only.
# An explicit empty override keeps the normal batched Transformers backend.
if [[ -z "${EDDA_PLOT_VLLM_PYTHON+x}" && -x "${CACHE_DIR}/plot-vllm/bin/python" ]]; then
  export EDDA_PLOT_VLLM_PYTHON="${CACHE_DIR}/plot-vllm/bin/python"
fi

if [[ -n "${GPU_INDEX}" ]]; then
  export CUDA_VISIBLE_DEVICES="${GPU_INDEX}"
fi

mkdir -p "${HF_HOME}" "${EDDA_MODELS_DIR}" "${CACHE_DIR}"

echo "[Edda Linux Worker] Checking lightweight Python dependencies (${PYTHON_BIN})..."
"${PYTHON_BIN}" - <<'EOF'
import importlib.util, subprocess, sys

required = [
    ("transformers", "transformers"),
    ("peft", "peft"),
    ("accelerate", "accelerate"),
    ("safetensors", "safetensors"),
    ("websockets", "websockets>=13.0"),
    ("bitsandbytes", "bitsandbytes"),
    ("huggingface_hub", "huggingface_hub"),
    ("modelscope", "modelscope"),
    ("boto3", "boto3"),
]
missing = [pkg for mod, pkg in required if importlib.util.find_spec(mod) is None]

# Ensure Brotli >= 1.2.0 when httpx2 is present (avoids TypeError: process() takes no keyword arguments)
if importlib.util.find_spec("httpx2") is not None and importlib.util.find_spec("brotli") is not None:
    try:
        import brotli
        ver = tuple(int(p) for p in str(getattr(brotli, "__version__", "0")).split(".")[:2] if p.isdigit())
        if ver < (1, 2):
            missing.append("Brotli>=1.2.0")
    except Exception:
        missing.append("Brotli>=1.2.0")

if missing:
    print("Installing/upgrading packages:", missing, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", *missing])
else:
    print("All worker dependencies already present.", flush=True)
EOF

LOG_FILE="${CACHE_DIR}/worker_${NODE_NAME}.log"
CMD=(
  "${PYTHON_BIN}" -u "${PROJECT_DIR}/worker/edda_worker.py"
  --server "${SERVER_WS_URL}"
  --token "${WORKER_TOKEN}"
  --name "${NODE_NAME}"
  --role "${ROLE}"
  --engine "${ENGINE}"
  --model "${BASE_MODEL}"
  --max-model-len "${MAX_MODEL_LEN}"
  --cache-dir "${CACHE_DIR}"
)

echo "[Edda Linux Worker] Starting '${NODE_NAME}' (role=${ROLE}, engine=${ENGINE}, model=${BASE_MODEL}, cache=${CACHE_DIR})"
echo "[Edda Linux Worker] HF_ENDPOINT=${HF_ENDPOINT} | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-auto}"

if command -v tmux >/dev/null 2>&1; then
  TMUX_NAME="edda_${NODE_NAME//[^a-zA-Z0-9_-]/_}"
  tmux kill-session -t "${TMUX_NAME}" 2>/dev/null || true
  printf -v QUOTED_CMD '%q ' "${CMD[@]}"
  ENV_PREFIX="HF_ENDPOINT='${HF_ENDPOINT}' HF_HOME='${HF_HOME}' EDDA_MODEL_SOURCE='${EDDA_MODEL_SOURCE}' EDDA_MODELS_DIR='${EDDA_MODELS_DIR}' USE_HUB_KERNELS='${USE_HUB_KERNELS}'"
  # tmux may predate the caller's environment. Forward the plot-only settings.
  for setting in EDDA_PLOT_BATCH EDDA_PLOT_VLLM_PYTHON EDDA_VLLM_GPU_UTIL EDDA_VLLM_QUANT; do
    if [[ -n "${!setting+x}" ]]; then
      printf -v quoted_setting '%q' "${!setting}"
      ENV_PREFIX+=" ${setting}=${quoted_setting}"
    fi
  done
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    ENV_PREFIX="${ENV_PREFIX} CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'"
  fi
  tmux new-session -d -s "${TMUX_NAME}" \
    "${ENV_PREFIX} ${QUOTED_CMD} 2>&1 | tee '${LOG_FILE}'"
  echo "[Edda Linux Worker] Running inside tmux session '${TMUX_NAME}'."
  echo "  Attach: tmux attach -t ${TMUX_NAME}"
  echo "  Logs:   tail -f ${LOG_FILE}"
else
  nohup "${CMD[@]}" > "${LOG_FILE}" 2>&1 < /dev/null &
  echo "[Edda Linux Worker] Running in background (PID $!)."
  echo "  Logs:   tail -f ${LOG_FILE}"
fi
