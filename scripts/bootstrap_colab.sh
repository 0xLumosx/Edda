#!/usr/bin/env bash
set -euo pipefail

# Bragi — One-command Colab GPU bootstrapper for Qwen/Qwen3-8B (+ optional LoRA)
# Usage:
#   ./scripts/bootstrap_colab.sh [session_name] [GPU_TYPE] [lora_name=/path/to/lora]
# Examples:
#   ./scripts/bootstrap_colab.sh bragi A100
#   ./scripts/bootstrap_colab.sh bragi G4 bragi-novel-lora=/content/drive/MyDrive/bragi/lora_v1
#   ./scripts/bootstrap_colab.sh bragi L4

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION_NAME="${1:-bragi}"
GPU_TYPE="${2:-L4}"
LORA_SPEC="${3:-}"
COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"

if ! "${COLAB_BIN}" status -s "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "[Bragi Bootstrap] Creating Colab session '${SESSION_NAME}' on GPU ${GPU_TYPE}..."
  "${COLAB_BIN}" new -s "${SESSION_NAME}" --gpu "${GPU_TYPE}"
else
  echo "[Bragi Bootstrap] Reusing active Colab session '${SESSION_NAME}'."
fi

echo "[Bragi Bootstrap] Uploading remote inference server..."
"${COLAB_BIN}" upload -s "${SESSION_NAME}" "${SCRIPT_DIR}/colab_serve_qwen3.py" /content/colab_serve_qwen3.py

if [[ "${GPU_TYPE^^}" == "T4" ]]; then
  echo "[Bragi Bootstrap] Installing bitsandbytes for T4 4-bit NF4 quantization..."
  "${COLAB_BIN}" install -s "${SESSION_NAME}" bitsandbytes
fi

echo "[Bragi Bootstrap] Launching Qwen/Qwen3-8B server on remote port 8000..."
"${COLAB_BIN}" exec -s "${SESSION_NAME}" <<EOF
import subprocess, time

subprocess.run(["pkill", "-f", "colab_serve_qwen3.py"], check=False)
time.sleep(0.5)

cmd = [
    "python3", "-u", "/content/colab_serve_qwen3.py",
    "--model", "Qwen/Qwen3-8B",
    "--host", "127.0.0.1",
    "--port", "8000",
]
lora_spec = "${LORA_SPEC}".strip()
if lora_spec:
    cmd.extend(["--lora", lora_spec])

log_f = open("/content/bragi_server.log", "w")
proc = subprocess.Popen(
    cmd,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL,
    start_new_session=True,
)
time.sleep(3)
print("Server PID:", proc.pid, "running:", proc.poll() is None)
with open("/content/bragi_server.log") as f:
    print(f.read()[-1500:])
EOF

echo ""
echo "[Bragi Bootstrap] Model weights are loading on Colab (${SESSION_NAME})."
echo "[Bragi Bootstrap] Next, start the local auto-reconnecting tunnel + web studio:"
echo "  ${SCRIPT_DIR}/start_all.sh ${SESSION_NAME}"
