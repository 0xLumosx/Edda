---
version: 2
slug: "src-app-tsx"
primary_target: "src/App.tsx"
related_targets:
  - "src/components/AuthView.tsx"
  - "src/components/WriteView.tsx"
  - "src/components/DatasetsView.tsx"
  - "src/components/TrainView.tsx"
  - "src/components/MonitorView.tsx"
  - "src/components/NodesView.tsx"
  - "src/components/LineChart.tsx"
---

# Surface Brief: Edda Multi-Collaborator Novel Training & Writing Platform

- **Scope:** Full multi-workspace web platform (`Auth`, `Write`, `Datasets`, `Train`, `Monitor`, `Nodes`)
- **Mode:** operate
- **Audience:** Chinese fiction writer and invited co-creators training custom `Qwen/Qwen3-8B` LoRA adapters on Google Colab GPUs and drafting serialized chapters from anywhere
- **Job:** Authenticate with invite codes, upload and validate novel datasets (JSONL/JSON or auto-chunked TXT/MD), configure and launch PEFT LoRA/QLoRA runs with full hyperparameter control, monitor real-time GPU/Loss/Sample curves, publish LoRAs to the team, and write chapters with Base vs LoRA hot-switching
- **Proof:** Live SSE telemetry from a real Colab GPU Worker, real QLoRA training curves + periodic novel sample excerpts, post-training adapter upload & hot-mount into `Write`, and strict per-user data isolation
- **Constraints:** Pure English `Edda` branding (zero Chinese brand alias); calm modern minimalist light/dark themes (≥4.5:1 AA contrast); zero native `<select>` dropdowns; zero fake GPU or training metrics

## Direction contract

- **THESIS:** Edda extends a quiet modern minimalist writing room into a full training and monitoring platform without losing clarity or restraint—every workspace shares the same neutral monochrome palette, hairline dividers, and calm typography.
- **OWN-WORLD:** Crisp white (`#FFFFFF`) and cool light gray (`#F7F8FA`) in daytime; grounded charcoal (`#141518` / `#101114`) at night; monochrome charcoal/ivory primary actions with muted semantic indicators (emerald online/eval, amber LoRA/grad-norm, cobalt LR) reserved strictly for live state and chart lines.
- **FIRST VIEWPORT:** A `54px` global top navigation bar (`Edda` wordmark, workspace tabs, live GPU status pill, theme toggle, user sign-out) framing the active workspace without visual clutter.
- **FORM:** `seed: none (pinned)` — continues the user-approved modern minimalist direction.
- **FINISH:** Verified live end-to-end against a connected Colab GPU across light and dark modes, desktop and mobile viewports, with zero console/network errors and updated `DESIGN.md`.
