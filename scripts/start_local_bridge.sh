#!/usr/bin/env bash
set -euo pipefail

# Edda — Auto-reconnecting Reverse SSH Bridge for local Mac / Mac Mini testing
# Exposes your local Edda Control Plane (127.0.0.1:3880) inside Colab at 127.0.0.1:13880
# so edda_worker.py on Colab can connect to ws://127.0.0.1:13880/ws/worker without needing a public domain.

SESSION_NAME="${1:-edda}"
LOCAL_PORT="${2:-3880}"
REMOTE_PORT="${3:-13880}"
COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519_shared}"

trap 'echo "[Edda Bridge] Stopped."; exit 0' INT TERM

while true; do
  echo "[Edda Bridge] Exposing local Edda (:${LOCAL_PORT}) -> Colab '${SESSION_NAME}' (127.0.0.1:${REMOTE_PORT})"
  set +e
  ssh -N \
    -R "127.0.0.1:${REMOTE_PORT}:127.0.0.1:${LOCAL_PORT}" \
    -o "ProxyCommand=${COLAB_BIN} ssh --proxy-mode --force -s ${SESSION_NAME} -i ${SSH_KEY}" \
    -o "ServerAliveInterval=20" \
    -o "ServerAliveCountMax=3" \
    -o "ExitOnForwardFailure=yes" \
    -o "StrictHostKeyChecking=no" \
    -o "UserKnownHostsFile=/dev/null" \
    -i "${SSH_KEY}" \
    "root@colab-${SESSION_NAME}"
  EXIT_CODE=$?
  set -e

  if ! "${COLAB_BIN}" status -s "${SESSION_NAME}" >/dev/null 2>&1; then
    echo "[Edda Bridge] Colab session '${SESSION_NAME}' is no longer active. Exiting."
    exit 0
  fi

  echo "[Edda Bridge] Tunnel closed (exit=${EXIT_CODE}); reconnecting in 3s..."
  sleep 3
done
