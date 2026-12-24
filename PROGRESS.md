# Bragi（布拉吉）项目进度与交接记录

最后更新：2026-12-24

## 1. 已完成（阶段一：基座部署 + 创作工作台）

- **品牌与定位**：定名为 **Bragi（布拉吉）**，面向中文连续长篇续写的简约风本地创作工坊。
- **远端推理服务（`scripts/colab_serve_qwen3.py`）**：
  - 基于 Colab 预装的 `torch` + `transformers` + `accelerate` + `peft` + `fastapi` + `uvicorn` 构建，提供标准 OpenAI 兼容 `/v1/models` 与流式 SSE `/v1/chat/completions`。
  - **显存自适应**：在 T4（15 GB）上自动启用 `bitsandbytes` 4-bit NF4（fp16 计算，仅占 ~5.8 GB 显存）；换到 L4 / A100 / G4 / H100（≥ 22 GB）时自动加载全精度 BF16，无需改代码。
  - **Qwen3 思考模式支持**：原生透传 `chat_template_kwargs.enable_thinking`，自动识别模板预填 `<think>` 并流式切分思考过程与小说正文。
  - **PEFT LoRA 热切换预留**：启动时传入 `--lora bragi-novel-lora=/path/to/lora` 即可在同一模型实例上同时提供原版 `Qwen/Qwen3-8B` 与微调 LoRA 切换。
- **本地加密隧道与代理**：
  - `scripts/start_tunnel.sh`：基于 `colab ssh --proxy-mode` 建立 `127.0.0.1:18000 -> Colab:8000` 加密隧道，内置 **断线自动重连**（应对 Colab 每小时 proxy token 刷新），若远端会话已停止则自动退出。
  - `server/index.mjs`：本地 Node.js 代理与静态服务（`http://127.0.0.1:3880`），异步刷新 Colab 硬件状态、转发流式 SSE、支持客户端中止释放 GPU。
- **现代简约风前端（`src/`）**：
  - 纯白日间 / 柔和深炭夜间双主题，两栏大留白结构，支持专注模式与移动端响应。
  - 支持原版 `Bragi · 原典 (Qwen/Qwen3-8B)` 与预留/自定义 LoRA 切换、文风预设与自定义文风、目标字数、思考推演开关、采样参数折叠调节。
  - 支持多章节管理、可折叠「故事设定集」（世界观 / 核心人物 / 前情提要，含「由本章提炼」摘要功能）、正文上方可折叠思考卡片、右侧按需展开「版本与信息」抽屉（含 `tok/s` 遥测与同章历史快照对照）。
  - 所有作品、设定、章节与历史快照自动持久化在浏览器 `localStorage`，不因 Colab 会话重建丢失。
- **实测验证**：
  - 已在 Colab T4 (`bragi`) 实测跑通原版 `Qwen/Qwen3-8B`，直出模式与思考模式双轨流式输出均正常（T4 4-bit 实测约 10.3–10.6 tok/s，端到端零控制台报错）。

## 2. 换到下一张 GPU（A100 / G4 / L4）一键恢复步骤

以后在任意新 GPU 上无需重头搭建，执行两步即可恢复：

```bash
# 1. 在新 GPU 上拉起 Qwen3-8B（如 A100 / G4 / L4；可追加第 3 参数挂载 LoRA）
./scripts/bootstrap_colab.sh bragi A100

# 2. 本地一键启动自动重连隧道 + Bragi 网页端（http://127.0.0.1:3880）
./scripts/start_all.sh bragi
```

## 3. 下一阶段计划（阶段二～四：小说 LoRA 后训练）

1. **语料准备**：收集目标风格的小说文本（txt/epub），清洗并按 1000–3000 字切分，逆向提取「世界观 + 本章细纲 → 高质量正文」SFT 数据集（JSON），存入 Google Drive。
2. **LoRA 微调（建议在 A100 或 G4 96GB 上运行）**：
   - 使用 LLaMA-Factory 在全精度 BF16 下对 `Qwen/Qwen3-8B` 做 LoRA 训练（建议 `lora_target: all`, `lora_rank: 32~64`, `cutoff_len: 4096~8192`, `learning_rate: 5e-5`, `epochs: 2~3`）。
   - 将训练产物保存到 Google Drive（例如 `/content/drive/MyDrive/bragi/lora_v1`）。
3. **挂载与同章对照**：
   - 用 `./scripts/bootstrap_colab.sh bragi L4 bragi-novel-lora=/content/drive/MyDrive/bragi/lora_v1` 启动服务。
   - 在 Bragi 顶栏切换原版与 `bragi-novel-lora`，用同一细纲生成后在「版本与信息」抽屉中直接对照文风提升效果。
