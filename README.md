# Bragi（布拉吉）— 长篇小说创作工坊

面向中文长篇续写的简约风本地 Web 工作台，通过 `google-colab-cli` 对接远程 Google Colab GPU 上的 `Qwen/Qwen3-8B`，支持流式生成、思考过程折叠查看、故事设定集自动注入，以及原版与微调 LoRA 权重切换对比。

## 目录结构

- `src/` — React + TypeScript 前端界面（日间纯白 / 夜间深炭双主题）
- `server/index.mjs` — 本地 Node.js HTTP 代理与静态服务（默认监听 `http://127.0.0.1:3880`）
- `scripts/colab_serve_qwen3.py` — 运行在 Colab GPU 上的 OpenAI 兼容流式推理服务（≥22GB 显存自动 BF16，T4 自动 4-bit NF4，支持 PEFT LoRA 热切换）
- `scripts/bootstrap_colab.sh` — 一键在指定 Colab GPU（A100 / G4 / L4 / T4）上部署并启动推理服务
- `scripts/start_tunnel.sh` — 通过 `colab ssh --proxy-mode` 建立本地 `127.0.0.1:18000` 到 Colab `8000` 端口的加密隧道（支持断线自动重连）
- `scripts/start_all.sh` — 一键启动本地隧道与 Web 工作台
- `PROGRESS.md` — 当前阶段进度、验证记录与下一阶段 LoRA 微调计划
- `PRODUCT.md` / `DESIGN.md` — 产品说明与界面设计规范

## 换新 GPU 一键部署与启动

1. 安装本地前端依赖（首次克隆后执行一次）：

```bash
npm install
npm run build
```

2. 在 Colab GPU 上部署并启动 `Qwen/Qwen3-8B`（支持 `A100` / `G4` / `L4` / `T4`）：

```bash
./scripts/bootstrap_colab.sh bragi A100
```

3. 启动本地自动重连隧道与网页端：

```bash
./scripts/start_all.sh bragi
```

浏览器打开 `http://127.0.0.1:3880` 即可开始写作。

4. 结束写作后释放 Colab GPU（避免空闲消耗计算单元）：

```bash
colab stop -s bragi
```

## 挂载微调后的小说 LoRA

完成小说语料 LoRA 微调后，直接通过第 3 个参数挂载：

```bash
./scripts/bootstrap_colab.sh bragi L4 bragi-novel-lora=/content/drive/MyDrive/bragi/lora_v1
```

重启服务后，在网页顶栏模型菜单点击「刷新」，`bragi-novel-lora` 会自动显示为在线状态，可与原版 `Qwen/Qwen3-8B` 随时切换，并在「版本与信息」抽屉中对照同一章的不同版本。
