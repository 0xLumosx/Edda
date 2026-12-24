---
version: 1
slug: "src-app-tsx"
primary_target: "src/App.tsx"
related_targets: []
---

# Surface Brief: Bragi（布拉吉）Novel Craft Workbench

- **Scope:** Main single-page serialized novel-writing workbench (`/`, `src/App.tsx`)
- **Mode:** operate
- **Audience:** Chinese serialized fiction writer testing self-hosted `Qwen/Qwen3-8B` on Colab GPU and preparing LoRA fine-tuning comparisons across daytime and night sessions
- **Job:** Maintain story continuity (Story Bible + chapters), switch between base Qwen3-8B and upcoming LoRA weights, configure literary craft parameters, stream readable Chinese prose, inspect optional Qwen3 thinking traces, and save/continue chapters
- **Proof:** Live SSE streaming from Colab-hosted `Qwen/Qwen3-8B`, live `/v1/models` discovery, honest reserved LoRA slot status, and on-demand telemetry/snapshot drawer
- **Constraints:** Light & dark themes calibrated independently (≥4.5:1 AA contrast); zero fake statuses; local persistence in `localStorage`; clean modern minimalist aesthetic requested directly by user

## Direction contract

- **THESIS:** Bragi provides a quiet, distraction-free modern minimalist writing room where generous whitespace puts serialized Chinese prose first and tucks secondary metadata into on-demand drawers.
- **OWN-WORLD:** Pure minimalist white (`#FFFFFF`) and whisper-light cool gray sidebar (`#F7F8FA`) with crisp charcoal primary controls (`#181A1F`), subtle `1px` dividers (`#EAEDF1`), soft `10px–16px` radii, and calm charcoal night mode (`#141518` canvas, `#101114` sidebar, `#ECEEF2` primary controls).
- **STORY:** The writer checks model & Colab readiness from the quiet top bar, manages chapters and Story Bible in the collapsible left sidebar, reads uninterrupted Chinese serif prose in a wide centered column with inline collapsible Qwen3 thinking, and composes prompts from a grounded minimalist card below.
- **FIRST VIEWPORT:** A serene 2-column layout (`264px` collapsible light sidebar + open centered reading stage) topped by a `54px` header (model pill switcher, Colab status dot, history/info drawer trigger, day/night toggle) and anchored by a centered floating prompt card (`720px` max-width) holding compact style/word-count/thinking chips and a crisp primary submit button.
- **FORM:** `seed: none (pinned)` — user explicitly requested `"web风格换成简约风"` to replace the previous ruled reference aesthetic.
- **FINISH:** "unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance"
