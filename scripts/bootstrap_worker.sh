#!/usr/bin/env bash
set -euo pipefail

# Edda — One-command Colab GPU Worker Bootstrapper
# Usage:
#   ./scripts/bootstrap_worker.sh <session_name> <server_ws_url> <worker_token> [role: both|train|infer] [node_name] [base_model]
# Example (public server / Mac Mini via frp or Cloudflare Tunnel):
#   ./scripts/bootstrap_worker.sh edda wss://edda.yourdomain.com/ws/worker edda_wk_xxxx both colab-l4
# Example (local testing over reverse SSH bridge on remote port 13880):
#   ./scripts/bootstrap_worker.sh edda ws://127.0.0.1:13880/ws/worker edda_wk_xxxx both colab-gpu-1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SESSION_NAME="${1:-edda}"
SERVER_WS_URL="${2:?Missing SERVER_WS_URL (e.g. wss://edda.yourdomain.com/ws/worker or ws://127.0.0.1:13880/ws/worker)}"
WORKER_TOKEN="${3:?Missing WORKER_TOKEN from Edda Nodes & Access}"
ROLE="${4:-both}"
NODE_NAME="${5:-colab-${SESSION_NAME}}"
BASE_MODEL="${6:-Qwen/Qwen3-14B}"
COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"

if ! "${COLAB_BIN}" status -s "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "[Edda Worker Bootstrap] Colab session '${SESSION_NAME}' is not running."
  echo "Create one first, e.g.:"
  echo "  COLAB_CLI_ASSIGN_RETRIES=0 ${COLAB_BIN} new -s ${SESSION_NAME} --gpu L4   # or A100 / T4"
  exit 1
fi

echo "[Edda Worker Bootstrap] Uploading worker/*.py to Colab session '${SESSION_NAME}'..."
"${COLAB_BIN}" exec -s "${SESSION_NAME}" <<'EOF'
import os
os.makedirs('/content/edda_worker', exist_ok=True)
EOF
for f in storage_client.py inference_engine.py plot_batch.py trainer_engine.py trainer_subprocess.py edda_worker.py; do
  "${COLAB_BIN}" upload -s "${SESSION_NAME}" "${PROJECT_DIR}/worker/${f}" "/content/edda_worker/${f}"
done

echo "[Edda Worker Bootstrap] Ensuring lightweight Python dependencies (websockets, bitsandbytes, huggingface_hub, boto3)..."
"${COLAB_BIN}" exec -s "${SESSION_NAME}" <<'EOF'
import importlib, subprocess, sys

required = [
    ("websockets", "websockets>=13.0"),
    ("bitsandbytes", "bitsandbytes"),
    ("huggingface_hub", "huggingface_hub"),
    ("boto3", "boto3"),
]
missing = []
for mod, pkg in required:
    try:
        importlib.import_module(mod)
    except ImportError:
        missing.append(pkg)

if missing:
    print("Installing missing packages:", missing, flush=True)
    cmd = ["uv", "pip", "install", "--system", "--quiet", *missing]
    try:
        subprocess.check_call(cmd)
    except Exception:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
else:
    print("All worker dependencies already present.", flush=True)
EOF

echo "[Edda Worker Bootstrap] Starting edda_worker.py (role=${ROLE}, model=${BASE_MODEL})..."
"${COLAB_BIN}" exec -s "${SESSION_NAME}" <<EOF
import subprocess, time

subprocess.run(["pkill", "-f", "edda_worker.py"], check=False)
time.sleep(0.5)

cmd = [
    "python3", "-u", "/content/edda_worker/edda_worker.py",
    "--server", "${SERVER_WS_URL}",
    "--token", "${WORKER_TOKEN}",
    "--name", "${NODE_NAME}",
    "--role", "${ROLE}",
    "--model", "${BASE_MODEL}",
]
log_f = open("/content/edda_worker.log", "w")
proc = subprocess.Popen(
    cmd,
    cwd="/content/edda_worker",
    stdout=log_f,
    stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL,
    start_new_session=True,
)
time.sleep(3)
print("Worker PID:", proc.pid, "running:", proc.poll() is None)
with open("/content/edda_worker.log") as f:
    print(f.read()[-1500:])
EOF

echo "[Edda Worker Bootstrap] Worker launched. Tail logs anytime via:"
echo "  printf \"print(open('/content/edda_worker.log').read()[-2500:])\n\" | ${COLAB_BIN} exec -s ${SESSION_NAME}"
