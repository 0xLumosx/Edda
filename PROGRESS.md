# Edda 开发进度

## 当前版本（v2.0.0）

- **品牌与界面重构**：统一更名为纯英文 `Edda`，延续现代极简白灰 / 炭黑双主题风格，扩展为 5 个完整协作模块（`写作`、`数据集`、`训练`、`监测`、`节点与权限`）。
- **多租户与账号隔离**：基于 `node:sqlite` 与 HTTP-only 会话 Cookie 实现首账号初始化管理员、邀请码注册与严格按 `user_id` 隔离的文稿、数据集、训练记录和私有 LoRA；支持一键将已完成的 LoRA 发布给团队共享。
- **通用 GPU 算力调度**：完成 `worker/` 反向 WebSocket Agent，支持单张 Colab GPU 自动卸载推理腾显存进行 QLoRA 训练并在完成后回挂推理，也支持多卡按 `train`/`infer` 角色并行接入。
- **原生训练与实时监测**：完成 PEFT + Transformers + bitsandbytes 训练引擎，兼容 Colab Python 3.13 / torch 2.14 / transformers 5.x，支持 SFT（Alpaca/ShareGPT/Messages）与纯文本 CPT，提供每 2 秒 GPU 遥测、Loss/Eval Loss/Grad Norm/LR 曲线、训练期固定试写样本对比及优雅停止保存权重。
- **Mac Mini 与公网部署支持**：补充 `Dockerfile`、`docker-compose.yml`、`deploy/Caddyfile`、`deploy/com.edda.server.plist.example` 与 `deploy/frpc.toml.example` / `frps.toml.example`。

## 后续扩展预留

- 在 `数据集` 模块接入「AI 反向提炼细纲」流水线，将长篇 TXT 原文自动生成（细纲 → 正文）指令微调对。
- 多人并行协作时按需扩展多张 Colab GPU（一张 `infer` 常驻写作，一张 `train` 专注微调）。
