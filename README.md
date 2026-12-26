# Edda

面向共同创作者的小说模型训练、监测与写作平台。基于 `Qwen/Qwen3-8B` 与 PEFT LoRA，采用「常驻控制面 + 反向接入 GPU 算力节点」架构，支持多人异地协作、账号数据隔离、单卡自动训推切换与多卡扩展。

## 架构概览

- **控制面（`server/` + `dist/`）**：轻量 Node.js 24 服务，内置 SQLite（`node:sqlite`）存储用户、邀请码、数据集、训练曲线/日志/试写样本和章节文稿；可常驻运行在 Mac Mini 或 1C1G 公网服务器上，不需要本地 GPU。
- **算力节点（`worker/`）**：运行在 Google Colab（T4 / L4 / A100 / G4）或任意 CUDA 机器上的 Python Agent，通过反向 WebSocket 主动连回控制面 `/ws/worker`，无需给 Colab 暴露公网端口。
  - **单卡模式（`--role both`）**：平时常驻推理；收到训练任务时自动卸载推理显存执行 QLoRA/LoRA 训练，训完后自动上传权重、恢复推理并热挂载新 LoRA。
  - **多卡分离（`--role train` / `--role infer`）**：同时连入多台 Colab GPU 时，训练与写作互不阻塞。
- **LoRA 权重持久化**：支持 Hugging Face 私有仓库（默认推荐）、S3 兼容存储（Cloudflare R2 / 阿里云 OSS），未填云端凭证时自动回落到控制面本机 `data/loras/` 归档。

## 核心模块

1. **写作（Write）**：多章节长篇工作台，附带世界观/人物/前情提要设定集、文风与字数控制、Qwen3 思考过程折叠展示、版本快照对比，以及 `Edda Base` / 个人私有 LoRA / 团队共享 LoRA 一键热切换。
2. **数据集（Datasets）**：按账号严格隔离。支持上传 `.jsonl` / `.json`（自动识别 Alpaca、ShareGPT、Messages、`text_cpt`）以及 `.txt` / `.md` 小说原文自动按章节或字数滑窗切分，内置 12 条中文小说示例语料方便快速试跑。
3. **训练（Train）**：原生 PEFT + Transformers + bitsandbytes 引擎，提供 T4 / L4 / A100 / 6 步快速验通预设，并开放完整专业超参数（Rank、Alpha、Dropout、Target Modules、rsLoRA、DoRA、Epochs/Max Steps、Batch/Grad Accum、Cutoff Length、LR/Scheduler/Warmup/Weight Decay、Optimizer、4-bit NF4/BF16/FP16、Qwen3 模板、Validation Split 与训练期固定试写题干）。
4. **监测（Monitor）**：每 2 秒刷新 GPU 显存、利用率、温度与功耗曲线；实时绘制 Train/Eval Loss、Grad Norm 与学习率曲线，展示训练日志和定期试写小说片段，支持优雅停止保存权重、一键载入写作台或公开给团队共享。
5. **节点与权限（Nodes，管理员可见）**：查看在线 GPU 节点、复制或轮换 Worker Token、生成一次性协作者邀请码、管理团队成员及 LoRA 存储配置。

## 本地快速启动

要求本机安装 Node.js 22.5+（推荐 Node 24 LTS）。

```bash
npm install
npm run build
npm start
```

访问 `http://127.0.0.1:3880`，首次打开直接创建首个管理员账号（无需邀请码）。

### 接入 Google Colab GPU（本地测试模式）

假设已配置 `google-colab-cli` 并创建了名为 `edda` 的 GPU 会话：

```bash
# 1. 建立反向 SSH 桥接，把本机 3880 暴露给 Colab 的 13880
./scripts/start_local_bridge.sh edda 3880 13880

# 2. 在另一终端启动 Colab GPU Worker（Token 在「节点与权限」页面复制）
./scripts/bootstrap_worker.sh edda ws://127.0.0.1:13880/ws/worker <WORKER_TOKEN> both colab-gpu-1
```

## 用常开机 Mac Mini 作为公网协作服务器

Mac Mini 很适合长期托管 Edda 控制面（常驻内存约 80–150MB，所有 SQLite 文稿、数据集与本地归档 LoRA 都存在自己硬盘里）。

1. **在 Mac Mini 上构建并配置开机自启**：
   ```bash
   ./deploy/mac-mini-setup.sh
   # 按注释修改路径后安装 LaunchAgent
   cp deploy/com.edda.server.plist.example ~/Library/LaunchAgents/com.edda.server.plist
   launchctl load -w ~/Library/LaunchAgents/com.edda.server.plist
   ```
2. **让各地协作者无 VPN 直连（二选一）**：
   - **国内直连推荐（Mac Mini + 轻量中转 VPS + `frp`）**：租一台便宜的国内或香港轻量服务器跑 `frps`（参考 [deploy/frps.toml.example](deploy/frps.toml.example)）配 Caddy 自动 HTTPS，Mac Mini 上常驻 `frpc`（参考 [deploy/frpc.toml.example](deploy/frpc.toml.example)）把 `127.0.0.1:3880` 映射出去。各地协作者直接浏览器打开 `https://edda.yourdomain.com`，无需翻墙；Colab GPU 直接连接 `wss://edda.yourdomain.com/ws/worker`。
   - **零成本公网方案（Cloudflare Tunnel）**：在 Mac Mini 上执行 `brew install cloudflared`，将域名指向 `http://127.0.0.1:3880`。配置简单且自带 HTTPS，Colab 节点也能直接连上；不过部分国内运营商晚高峰到 Cloudflare 节点延迟会高一些。

## Docker 部署（直接部署到公网 VPS）

```bash
# 仅启动控制面（监听 127.0.0.1:3880，配合现有 Nginx/Caddy）
docker compose up -d --build

# 或启用内置 Caddy 自动 HTTPS
EDDA_DOMAIN=edda.yourdomain.com docker compose --profile https up -d --build
```

## 目录结构

```text
server/     控制面后端（SQLite、鉴权、数据集解析、反向 WebSocket 调度、SSE 推流）
worker/     Colab / CUDA GPU 节点程序（推理、PEFT/QLoRA 训练、HF/S3/本地权重同步）
src/        React + TypeScript 极简前端（Write / Datasets / Train / Monitor / Nodes）
scripts/    Colab Worker 一键部署与本地 SSH 桥接脚本
deploy/     Mac Mini LaunchAgent、frp 穿透与 Caddy HTTPS 配置模板
```
