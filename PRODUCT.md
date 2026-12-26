# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Vite + React 19 + TypeScript frontend served by a self-contained Node.js 24 Control Plane (`node:sqlite` + `ws` reverse WebSocket hub + SSE live telemetry), connected to outbound Python GPU Workers (`worker/edda_worker.py` using PyTorch, Transformers, PEFT, and bitsandbytes) running on Google Colab or any CUDA GPU host.

## Users

A Chinese long-form fiction writer and invited co-creators working from different locations (including mainland China without requiring a VPN to access the web app), using desktop and mobile browsers across daytime and late-night sessions to prepare novel corpora, train custom LoRA adapters on `Qwen/Qwen3-8B`, monitor live GPU and training curves, and draft serialized chapters.

## Product Purpose

**Edda** is a multi-collaborator novel training, monitoring, and inference platform built around `Qwen/Qwen3-8B` and custom PEFT LoRA adapters. Each collaborator gets a strictly isolated workspace for datasets, training runs, and serialized novels, while sharing underlying Colab GPU compute via a sequential job queue and optionally publishing finished LoRA adapters to the team for prose comparison and collaborative writing.

## Evidence on Hand

- Control Plane backend (`server/{db,auth,datasets,workerHub,index}.mjs`) with invite-code auth, strict `user_id` tenant isolation, dataset ingestion/chunking, live SSE event streaming, and outbound reverse-WebSocket GPU orchestration.
- Universal Python GPU Worker (`worker/{edda_worker,inference_engine,trainer_engine,storage_client}.py`) supporting single-GPU automatic unload-for-training/reload-for-inference handoff and multi-GPU train/infer separation, plus Hugging Face private repo, S3-compatible (R2/OSS), and Control Plane local fallback LoRA storage.
- Deployment configs for an always-on Mac Mini (`deploy/com.edda.server.plist.example`, `deploy/frpc.toml.example`, `deploy/mac-mini-setup.sh`) and public VPS (`Dockerfile`, `docker-compose.yml`, `deploy/Caddyfile`).

## Brand Commitments

- Brand name is strictly English **Edda** everywhere across UI, code, titles, and documentation.
- Visual aesthetic is calm modern minimalism across both light and dark modes.
- Telemetry, GPU utilization, VRAM usage, Loss curves, and LoRA mount state must always reflect real backend/worker data without fabrication.
