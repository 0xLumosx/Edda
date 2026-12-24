---
name: Bragi（布拉吉）Minimalist Fiction Studio
description: A serene, modern minimalist serialized novel workbench connected to self-hosted Qwen/Qwen3-8B and LoRA weights on Google Colab.
colors:
  canvas-light: "#ffffff"
  sidebar-light: "#f7f8fa"
  subtle-light: "#f2f4f7"
  ink-primary: "#111318"
  ink-secondary: "#4e5460"
  ink-muted: "#68707e"
  border-subtle: "#eaedf1"
  border-default: "#dce0e6"
  accent-charcoal: "#181a1f"
  accent-hover: "#2d313a"
  status-online: "#1b7352"
  status-reserved: "#a15c07"
  canvas-dark: "#141518"
  sidebar-dark: "#101114"
  surface-dark: "#1b1d21"
  ink-dark: "#eceef2"
typography:
  ui-brand:
    fontFamily: "Inter, Noto Sans SC, sans-serif"
    fontSize: "16px"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "0.06em"
  chapter-title:
    fontFamily: "Noto Serif SC, Songti SC, Georgia, serif"
    fontSize: "28px"
    fontWeight: 700
    lineHeight: 1.3
  prose:
    fontFamily: "Noto Serif SC, Songti SC, Georgia, serif"
    fontSize: "17.5px"
    fontWeight: 400
    lineHeight: 1.98
    letterSpacing: "0.012em"
  ui-body:
    fontFamily: "Inter, Noto Sans SC, -apple-system, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.5
  telemetry-mono:
    fontFamily: "JetBrains Mono, ui-monospace, monospace"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.5
    fontFeature: "'tnum' 1"
rounded:
  sm: "6px"
  md: "10px"
  lg: "16px"
  pill: "999px"
spacing:
  xs: "6px"
  sm: "10px"
  md: "16px"
  lg: "24px"
  xl: "36px"
components:
  button-primary:
    backgroundColor: "{colors.accent-charcoal}"
    textColor: "{colors.canvas-light}"
    rounded: "{rounded.pill}"
    padding: "0 16px"
    height: "34px"
  button-primary-hover:
    backgroundColor: "{colors.accent-hover}"
  model-pill:
    backgroundColor: "{colors.canvas-light}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.pill}"
    padding: "0 12px"
    height: "34px"
  composer-card:
    backgroundColor: "{colors.canvas-light}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.lg}"
    padding: "12px 14px 10px"
---

# Design System: Bragi（布拉吉）Minimalist Fiction Studio

## Overview

**Creative North Star: "The Quiet Modern Writing Room"**

Bragi is a distraction-free, modern minimalist workbench for serialized Chinese novel writing on self-hosted `Qwen/Qwen3-8B` and LoRA weights. Pure white daylight pages (`#ffffff`) and whisper-light cool gray sidebars (`#f7f8fa`) keep all visual weight on the manuscript itself, inverting effortlessly into a calm charcoal night studio (`#141518` / `#101114`). Secondary metadata (draft history, token telemetry) lives in an on-demand slide-over drawer while Qwen3 thinking traces fold cleanly above the prose.

**Key Characteristics:**
- Generous breathing room via a clean 2-column layout (`264px` collapsible sidebar + centered `720px` reading and writing stage).
- Restrained monochrome charcoal accent (`#181a1f` light / `#eceef2` dark) with soft `6px–16px` radii and pill triggers.
- Inline collapsible thinking trace directly above the prose so long-form reading stays wide and uninterrupted.
- Floating minimalist prompt composer card anchored at the bottom with compact pill controls for style, target length, thinking mode, and sampling.

## Colors

A pure neutral monochrome palette calibrated independently for daylight clarity and nocturnal eye comfort, using color strictly for semantic connection and model states.

### Primary
- **Accent Charcoal** (`#181a1f`, dark mode `#eceef2`): Primary submit pill (`开始写作` / `续写`), active checkboxes, focus rings, and selected highlights.

### Semantic
- **Status Online** (`#1b7352`, dark mode `#52c493`): Live Colab GPU connection dot and online model label.
- **Status Reserved** (`#a15c07`, dark mode `#e5a34b`): Reserved/unmounted LoRA adapter badge.
- **Status Error** (`#c23030`, dark mode `#f06d6d`): Actionable connection or generation error banner.

### Neutral
- **Canvas** (`#ffffff`, dark mode `#141518`): Main manuscript reading stage.
- **Sidebar** (`#f7f8fa`, dark mode `#101114`): Left chapter/Story Bible rail and slide-over inspector drawer.
- **Subtle Surface** (`#f2f4f7`, dark mode `#1e2025`): Compact parameter chips and status pills.
- **Primary Ink** (`#111318`, dark mode `#eceef2`): Headings and prose (≥13:1 contrast).
- **Secondary / Muted Ink** (`#4e5460` / `#68707e`, dark mode `#a2a8b4` / `#848b99`): Labels, metadata, and placeholders (all ≥4.5:1 AA).
- **Borders** (`#eaedf1` / `#dce0e6`, dark mode `#22252b` / `#2d3139`): Whisper-quiet structural hairlines.

**The Quiet Surface Rule.** Never add decorative borders, gradients, or saturated accents to static panels; let whitespace and subtle tonal contrast do the work.

## Typography

**UI / Prose / Telemetry Fonts:** `Inter` + `Noto Sans SC` for all interface controls, navigation, and chips; `Noto Serif SC` (`17.5px`, `1.98` line-height, `2em` indent) for comfortable long-form Chinese novel reading; `JetBrains Mono` with `tabular-nums` strictly for model IDs, latencies, and numeric counts.

## Layout

2-column full-viewport (`100dvh`) shell: `264px` collapsible left sidebar (book title, chapter list, collapsible Story Bible card) + open main stage (`54px` header, centered `720px` scrolling manuscript reader, centered `720px` floating prompt composer). Version history and live telemetry open on demand in a `320px` right slide-over drawer. Below `900px`, the sidebar slides in on demand.

## Elevation & Depth

Flat planar surfaces for sidebar and reading canvas, paired with soft ambient shadows exclusively on the floating composer card (`0 4px 20px rgba(17, 19, 24, 0.06)`) and floating popovers/drawers (`0 12px 32px rgba(17, 19, 24, 0.1)`).

## Shapes

Consistent modern soft radii: `6px` (`--radius-sm`) on sidebar rows and compact buttons, `10px` (`--radius-md`) on cards and popovers, `16px` (`--radius-lg`) on the floating composer card, and `999px` (`--radius-pill`) on model switchers, parameter chips, and the primary action button.

## Components

- **Model Switcher Pill (`model-pill`):** Top-bar `34px` pill showing live status dot, display name (`Bragi · 原典`), model ID, and `Base`/`LoRA` tag; opens a clean popover listing online weights, reserved LoRA slots, and custom adapter registration.
- **Inline Thinking Disclosure (`think-card`):** Soft rounded collapsible card above the manuscript streaming Qwen3 `<think>` reasoning without stealing horizontal reading space.
- **Floating Composer Card (`composer-card`):** `16px`-rounded centered card housing the borderless prompt textarea above a single-line control bar (style popover, target length popover, thinking toggle, sampling sliders, and charcoal pill CTA).
- **Version & Telemetry Drawer (`inspector-drawer`):** On-demand slide-over displaying current generation stats (`tok/s`, duration, model ID) and archived chapter snapshots for base-vs-LoRA comparison.

## Do's and Don'ts

### Do:
- **Do** keep the reading area wide, centered (`720px`), and free of permanent side panels on the right.
- **Do** maintain ≥4.5:1 AA contrast across both light (`#ffffff`) and dark (`#141518`) themes.
- **Do** use custom upward popovers rather than native `<select>` dropdowns for consistent cross-browser styling.

### Don't:
- **Don't** add ornate vintage frames, dense multi-rail chrome, gradients, or chat bubbles.
- **Don't** fabricate GPU or LoRA status; always reflect live `/api/health` responses.
