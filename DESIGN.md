# Edda Design System

## Identity & North Star

- **Name:** Edda — Minimalist Novel Training & Writing Platform
- **North Star:** "The Quiet Modern Writing Room, Extended to Training & Telemetry"
- **Mode:** Operate (multi-workspace studio: `Write`, `Datasets`, `Train`, `Monitor`, `Nodes`)

## Color Tokens (`src/styles/tokens.css`)

### Light Theme
- `--bg-canvas`: `#ffffff` (primary writing surface, global nav)
- `--bg-sidebar`: `#f7f8fa` (left chapter rail, secondary workspace ground, form subpanels)
- `--bg-surface`: `#ffffff` (elevated panels, floating composer, popovers)
- `--bg-subtle`: `#f2f4f7` (pills, segmented tracks, inactive chips)
- `--text-primary`: `#111318`
- `--text-secondary`: `#4e5460`
- `--text-muted`: `#68707e`
- `--border-subtle`: `#eaedf1`
- `--border-default`: `#dce0e6`
- `--border-strong`: `#c5cbd5`
- `--accent`: `#181a1f` (primary CTA, active indicators, progress fill)
- `--status-ok`: `#1b7352`, `--status-warn`: `#a15c07`, `--status-error`: `#c23030`
- Chart series: `--chart-1` `#181a1f`, `--chart-2` `#1b7352`, `--chart-3` `#b45309`, `--chart-4` `#2563eb`

### Dark Theme
- `--bg-canvas`: `#141518`
- `--bg-sidebar`: `#101114`
- `--bg-surface`: `#1b1d21`
- `--bg-subtle`: `#1e2025`
- `--text-primary`: `#eceef2`
- `--text-secondary`: `#a2a8b4`
- `--text-muted`: `#848b99`
- `--border-subtle`: `#22252b`
- `--border-default`: `#2d3139`
- `--accent`: `#eceef2` (with `--accent-on`: `#111318`)
- `--status-ok`: `#52c493`, `--status-warn`: `#e5a34b`, `--status-error`: `#f06d6d`
- Chart series: `--chart-1` `#eceef2`, `--chart-2` `#52c493`, `--chart-3` `#e5a34b`, `--chart-4` `#60a5fa`

## Typography

- **UI & Navigation (`--font-ui`):** `Inter`, `Noto Sans SC`, system sans-serif (`14px` base; `16px` brand; `22px` page title; `14.5px` panel title).
- **Literary Prose (`--font-prose`):** `Noto Serif SC`, Songti SC, Georgia (`28px` chapter title; `17.5px` / `1.98` line-height prose with `2em` Chinese paragraph indent; `15px` probe sample excerpts).
- **Technical Telemetry & Code (`--font-mono`):** `JetBrains Mono` strictly reserved for Loss/LR/GradNorm, VRAM/GPU metrics, `tok/s`, adapter keys, shell commands, and live logs. UI counters use `--font-ui` with `.tabular` (`font-variant-numeric: tabular-nums`).

## Layout & Spacing Rules

- **The Quiet Surface Rule:** Rely on subtle tonal separation (`#ffffff` vs `#f7f8fa` in light, `#141518` vs `#101114` in dark) and `1px` hairline dividers instead of heavy borders, gradients, or neon glows.
- **No Native `<select>` Elements:** All selectors use custom accessible `<button>` + popover menus or segmented pill controls so light and dark themes render identically across browsers.
- **Icons:** Strictly `@phosphor-icons/react` (no emojis or raw Unicode arrows as UI icons).
- **No Eyebrows / Kickers or Nested Card Grids:** Section headings stand cleanly without uppercase kickers; data is organized in hairline-separated rows and balanced 2-column splits.

## Core Components

1. **Global Top Nav (`src/App.tsx`):** `54px` persistent bar with `Edda` wordmark, 4–5 pill workspace tabs, live GPU status indicator pill, theme toggle, and user sign-out pill.
2. **Writing Room (`src/components/WriteView.tsx`):** Collapsible `264px` chapter + Story Bible rail, centered `720px` serif prose canvas, inline collapsible Qwen3 thinking card, grounded floating prompt composer, and slide-over snapshot drawer.
3. **Interactive SVG Telemetry Chart (`src/components/LineChart.tsx`):** Lightweight dual-series line chart with solid/dashed visual differentiation, hover crosshair readout, and responsive viewBox scaling.
4. **Dataset Vault (`src/components/DatasetsView.tsx`):** Drag-and-drop JSONL/JSON/TXT/MD uploader with raw novel chapter/length chunking controls and expandable 5-record sample previews.
5. **LoRA Training Launcher (`src/components/TrainView.tsx`):** GPU VRAM preset bar (`T4` / `L4` / `A100` / `6-step smoke`), visible core hyperparameters, collapsible expert LoRA/optimizer drawer, and fixed novel prose probe prompt.
6. **Live Monitor (`src/components/MonitorView.tsx`):** Per-worker 2s GPU VRAM/Util curves, run queue list, Train/Eval Loss + GradNorm/LR charts, periodic novel sample prose cards, live logs, and 1-click Load in Write / Publish to Shared controls.
