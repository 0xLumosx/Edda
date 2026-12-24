# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

delegated: Vite + React + TypeScript frontend paired with a lightweight local Node.js HTTP proxy bridge forwarding streaming OpenAI-compatible SSE requests and `/v1/models` checks to the remote Colab GPU vLLM server over SSH tunnel, avoiding CORS issues and working natively on macOS with Node 24.

## Users

A Chinese long-form fiction writer and AI experimenter working on a desktop browser (macOS) across both bright daytime desk sessions and late-night writing sessions, drafting serialized chapters continuously on a self-hosted `Qwen/Qwen3-8B` base model on Google Colab GPU and preparing to fine-tune custom LoRA weights for prose craft.

## Product Purpose

**Bragi（布拉吉）** is a serialized novel-writing workbench connected to a private Colab-hosted `Qwen/Qwen3-8B` inference server. It keeps story continuity front and center—world/character notes and prior chapter summaries travel alongside each new chapter prompt—while providing tailored writing parameters (literary style, target length, Qwen3 thinking-mode toggle), clean streaming reading typography, and seamless switching between the base `Qwen/Qwen3-8B` weights and future fine-tuned LoRA adapters.

## Positioning

Unlike generic chat interfaces or raw API playgrounds, Bragi is structured specifically for chapter-by-chapter serialized novel writing on self-hosted weights: a persistent story-continuity binder (characters, setting, prior-chapter recap) feeds directly into every generation alongside explicit base-vs-LoRA model selection and a book-grade reading surface built for sustained Chinese prose.

## Operating Context

- Local macOS workstation running the Bragi web workbench (`http://127.0.0.1:3880`) and a local SSH port-forward bridge via `google-colab-cli` (`colab ssh --proxy-mode`) to a Colab GPU running vLLM (`Qwen/Qwen3-8B`).
- Used across both bright daylight and low-light evening writing sessions, requiring genuine, separately calibrated light and dark reading themes with one-click switching.
- Serialized chapter workflow: define world/character lore and recap -> write chapter beat/prompt -> stream prose -> inspect optional `<think>` planning -> save as chapter & roll summary forward to continue the next chapter -> later compare base vs. LoRA weights on the same beats.

## Capabilities and Constraints

- Live OpenAI-compatible SSE streaming connected to `Qwen/Qwen3-8B` on Google Colab GPU (with stop/abort generation support).
- Model selector displaying live discovered models from `/v1/models` plus reserved slots for upcoming LoRA adapters (honestly showing live vs. pending-mount states, plus custom LoRA adapter ID input).
- Serialized novel continuity controls: persistent Story Bible (worldview, key characters, prior-chapter recap) that injects into generation context, chapter list with click-to-read and "continue from this chapter" flow, plus one-click copy/export.
- Prompt composer with practical writing parameters: literary style presets (plus custom style note), target word count, Qwen3 thinking-mode toggle (`enable_thinking`), and collapsible sampling controls (`temperature`, `top_p`).
- Comfortable streaming reading canvas with book-grade Chinese typography, collapsible `<think>` reasoning trace, live character count, generation speed/status indicator, and one-click day/night theme toggle.
- Connection health indicator reflecting actual live Colab vLLM reachability and GPU model status (never fabricated).
- Constraint: Colab runtimes are ephemeral; works, Story Bible notes, and chapters persist in browser `localStorage` so closing or restarting Colab never loses writing progress.

## Brand Commitments

- Name: **Bragi（布拉吉）** — named after the Norse god of poetry and eloquence, per user selection.
- Tone & temperament: calm, restrained, dignified, slightly cool/austere literary craft (matching Bragi's Nordic poetic gravitas rather than sugary or ornamental tropes).
- Base model display alias: `Bragi · 原典` (`Qwen/Qwen3-8B`).
- Reserved LoRA model display alias: `Bragi · 淬炼 LoRA` (reserved slot for upcoming fine-tuned novel LoRA).
- Primary interface language: Simplified Chinese, with crisp typographic English brand wordmark (`BRAGI`) and honest model IDs.

## Evidence on Hand

- Live `Qwen/Qwen3-8B` inference endpoint deployed on the user's Google Colab GPU via `google-colab-cli`.
- No trained LoRA checkpoint exists yet; LoRA slots honestly show their pending state and instructions/readiness for mounting via vLLM `--enable-lora`.

## Product Principles

1. **Continuity before chat**: Organize writing as a book with a Story Bible and ordered chapters, never as throwaway chat bubbles.
2. **Sustained reading comfort, day and night**: Provide two genuinely calibrated reading environments (daylight paper clarity and evening slate-ink calm) with generous Chinese prose line-height and optimal measure.
3. **Honest weights & live telemetry**: Always show which actual model/adapter served each chapter and reflect real Colab backend connectivity without fake states.
4. **Quiet power**: Keep frequent novel controls immediate; tuck technical sampling parameters behind progressive disclosure.

## Accessibility & Inclusion

- WCAG AA contrast (≥4.5:1 body text) verified independently in both light and dark modes, full keyboard navigation (`Cmd/Ctrl+Enter` to generate, `Esc` to abort/close), visible focus rings, `aria-live="polite"` streaming updates, and `prefers-reduced-motion` compliance.
