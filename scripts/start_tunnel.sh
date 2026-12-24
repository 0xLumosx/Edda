#!/usr/bin/env bash
set -euo pipefail

# Bragi — Auto-reconnecting SSH Port-Forward Tunnel to Colab GPU API
# Bridges remote Colab 127.0.0.1:8000 -> local 127.0.0.1:18000

SESSION_NAME="${1:-bragi}"
LOCAL_PORT="${2:-18000}"
REMOTE_PORT="${3:-8000}"
COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519_shared}"

trap 'echo "[Bragi Tunnel] Stopped."; exit 0' INT TERM

while true; do
  echo "[Bragi Tunnel] Bridging Colab session '${SESSION_NAME}' (:${REMOTE_PORT}) -> http://127.0.0.1:${LOCAL_PORT}/v1"
  set +e
  ssh -N \
    -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" \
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

  # Stop retrying if the Colab session no longer exists
  if ! "${COLAB_BIN}" status -s "${SESSION_NAME}" >/dev/null 2>&1; then
    echo "[Bragi Tunnel] Colab session '${SESSION_NAME}' is no longer active. Exiting."
    exit 0
  fi

  echo "[Bragi Tunnel] Connection closed (exit=${EXIT_CODE}); reconnecting in 3s..."
  sleep 3
done
