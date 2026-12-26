#!/usr/bin/env bash
set -euo pipefail

# Edda — Mac Mini Always-On Server Build & Preflight Helper

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_DIR}"

NODE_VER="$(node -v || true)"
echo "[Edda Mac Mini] Detected Node: ${NODE_VER}"
NODE_MAJOR="$(printf '%s' "${NODE_VER}" | sed -E 's/^v([0-9]+).*/\1/')"
if [[ -z "${NODE_MAJOR}" || "${NODE_MAJOR}" -lt 22 ]]; then
  echo "[Edda Mac Mini] Node.js 22.5+ (recommended: Node 24 LTS) is required for built-in node:sqlite."
  echo "Install via Homebrew: brew install node@24"
  exit 1
fi

echo "[Edda Mac Mini] Installing dependencies and building frontend..."
npm ci
npm run build
mkdir -p "${PROJECT_DIR}/data"

echo ""
echo "[Edda Mac Mini] Build complete!"
echo "Start manually:  node server/index.mjs"
echo "Run 24/7 on boot: edit deploy/com.edda.server.plist.example and load via launchctl."
echo "Expose remotely:  use Cloudflare Tunnel (cloudflared) or frpc (deploy/frpc.toml.example)."
