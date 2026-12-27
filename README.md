# Edda

给小说合写团队用的模型训练、监测与长篇写作平台。默认底座为 `Qwen/Qwen3-14B`、默认后训练方式为 SFT LoRA，两者均不锁定，可以按需切换任意开源 Hugging Face 底座或本地权重。控制面和 GPU 算力分开跑：控制面放在普通轻量服务器上，CUDA 算力节点通过反向 WebSocket 主动连进来，不用给 GPU 机器暴露公网端口。

## 架构说明

控制面（`server/` + `dist/`）是一个 Node.js 24 服务，直接用内置 `node:sqlite` 存账号、邀请码、团队数据集、训练指标日志和个人作品文稿。它不需要本地 GPU，常驻内存大约 80–150MB。

算力节点（`worker/`）是跑在任意 CUDA 机器上的 Python 进程，启动后连回控制面的 `/ws/worker`：

- 推理引擎双后端：默认使用原生 `transformers` + PEFT + bitsandbytes，兼容绝大多数 PyTorch 镜像；也可以加 `--engine vllm` 拉起托管 vLLM 子进程，开启 Prefix Caching 与运行时动态 LoRA，适合 15K–24K 长上下文连续续写。
- 多底座按需热换：推理请求优先路由到同底座在线节点秒挂 LoRA；选中不同底座或全参模型时，只要推理卡空闲即可确认后自动卸载并重载目标权重，不会打断正在生成的请求。
- 单卡与双卡分离：单卡传 `--role both` 训推自动切换；两张及以上 GPU 分别传 `--role infer` 和 `--role train`，写稿和训练互不阻塞，训练卡可以平时关机、提交任务后再开机接单。

模型权重存储支持阿里云 OSS / S3 兼容存储、Hugging Face 私有库、同机/挂载盘共享目录（`shared_fs`），以及控制面本机归档（`data/loras/`，仅用于轻量 LoRA；全参数微调产物需走云端或共享目录）。

## 模块与功能

- 写作（Write）：个人私有分章工作台，内置四层长篇记忆——全书主旨锚点、结构化角色状态卡（性格底线、说话习惯、动态状态）、每章独立事件账本与伏笔（支持一键 AI 提炼并同步更新角色状态），以及跨章历史原文片段召回。支持 1800–2500 字/场分段续写拼成 6000–8000 字长章，可自由切换底座或调用团队任一协作者训出来的模型。
- 数据集（Datasets）：全员共享可见、标明上传者、可直接拿别人的语料发起训练，删除仅限上传者本人。支持 Alpaca / ShareGPT / Messages / DPO 偏好对（`prompt / chosen / rejected`）和纯文本 `.txt` / `.md` 自动切分，提供全文分页检索、原文件下载，以及内置的「AI 反向提炼为 SFT」工具（可调用编辑脑 API、在线推理节点或临时填写外部 OpenAI 兼容 API）。
- 训练（Train）：策略插件化后训练引擎，内置 SFT LoRA（默认）、CPT LoRA、DPO 偏好对齐 LoRA（复用底座无额外参考模型显存）和全参数微调（Full-FT）。底座模型自由填写，自带 4090 / 5090 / A800 / T4 常用显存预设与训练期固定试写观测。
- 监测（Monitor）：团队训练队列与历史记录全员只读可见（标明发起人与训练方法），每 2 秒采样 GPU 显存、利用率、温度与功耗（支持按 `CUDA_VISIBLE_DEVICES` 隔离多卡遥测），绘制 Train/Eval Loss、Grad Norm 与学习率曲线；停止任务限发起人或管理员，删除限发起人本人。
- 节点与权限（Nodes）：管理员页面。支持将协作者设为管理员（禁止自降和降级最后一位管理员），方便团队成员自行获取 Worker Token、生成国内 GPU 一键接入命令并配置权重存储。

## 本地启动

需要 Node.js 22.5+（推荐 Node 24 LTS）。

```bash
npm install
npm run build
npm start
```

打开 `http://127.0.0.1:3880`，首次访问直接创建首个管理员账号，不需要邀请码。

## 接入 GPU 算力节点

前提是 GPU 机器上已安装 PyTorch、Transformers 和 PEFT（如需 vLLM 后端则一并安装 `vllm`）。

在「节点与权限」页面复制 Worker Token 后，可以直接用内置的 Linux 启动脚本（自动配置 `HF_ENDPOINT=https://hf-mirror.com`、识别数据盘缓存目录并以 `tmux` 后台守护）：

```bash
# 推理节点（例：24GB 4090，vLLM 后端，默认 Qwen/Qwen3-14B）
./scripts/start_linux_worker.sh \
  wss://edda.yourdomain.com/ws/worker \
  <WORKER_TOKEN> infer gpu-infer-1 Qwen/Qwen3-14B vllm 0

# 训练节点（按需开机接单）
./scripts/start_linux_worker.sh \
  wss://edda.yourdomain.com/ws/worker \
  <WORKER_TOKEN> train gpu-train-1 Qwen/Qwen3-14B transformers 0
```

也可以直接运行 Python 进程：

```bash
pip install websockets bitsandbytes huggingface_hub boto3
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/path/to/data-disk/hf_cache

python3 -u worker/edda_worker.py \
  --server wss://edda.yourdomain.com/ws/worker \
  --token <WORKER_TOKEN> \
  --role both \
  --engine transformers \
  --name gpu-node-1 \
  --model Qwen/Qwen3-14B \
  --max-model-len 24576 \
  --cache-dir /path/to/data-disk/edda_cache
```

## Docker 部署

适合部署在带公网 IP 的 Linux 服务器上：

```bash
# 仅启动控制面（监听 127.0.0.1:3880，配合宿主机 Nginx 或 Caddy 反代）
docker compose up -d --build

# 启用内置 Caddy 自动申请 HTTPS 证书
EDDA_DOMAIN=edda.yourdomain.com docker compose --profile https up -d --build
```

自行配置反向代理时，对 `/api/events`、`/api/chat/stream` 和 `/api/datasets/*/synthesize-sft` 关闭响应缓冲（参考 [deploy/Caddyfile](deploy/Caddyfile)），避免流式输出和实时监控指标积压。

## 目录结构

```text
server/     控制面后端（SQLite、鉴权、数据集解析、四层记忆检索、反向提炼、WebSocket 调度）
worker/     CUDA GPU 节点程序（transformers/vLLM 双推理引擎、四合一后训练、多云/共享盘同步）
src/        React + TypeScript 前端（Write / Datasets / Train / Monitor / Nodes）
scripts/    Linux GPU 节点一键启动与辅助脚本
deploy/     Caddy HTTPS、反向代理与自启配置模板
```
