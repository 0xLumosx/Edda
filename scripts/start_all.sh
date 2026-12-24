#!/usr/bin/env bash
set -euo pipefail

# One-command local launcher for Bragi Studio (SSH tunnel + Web Server)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
SESSION_NAME="${1:-bragi}"

echo "[Bragi] Starting Colab SSH tunnel (session=${SESSION_NAME}) -> http://127.0.0.1:18000/v1"
"$SCRIPT_DIR/start_tunnel.sh" "$SESSION_NAME" 18000 8000 &
TUNNEL_PID=$!

cleanup() {
  echo "[Bragi] Shutting down tunnel (PID $TUNNEL_PID)..."
  kill "$TUNNEL_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

sleep 2
cd "$PROJECT_DIR"
if [ ! -d "dist" ]; then
  npm run build
fi

echo "[Bragi] Launching Bragi Novel Workbench at http://127.0.0.1:3880"
node server/index.mjs
