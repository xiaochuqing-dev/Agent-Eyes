# OpenWebUI 接入说明

OpenWebUI 支持添加自定义 OpenAI-compatible API 端点，可接入 Agent Eyes 网关。

## 步骤

1. **启动 Agent Eyes 网关**
   - GUI：`python -m agent_eyes.gui.app`，配置后点"启动本地网关"。
   - CLI：`agent-eyes serve`。

2. **在 OpenWebUI 添加 OpenAI API 连接**
   - 进入 设置 → 连接 (Connections) → OpenAI API。
   - 开启"管理 OpenAI API 连接"。
   - Base URL 填：`http://127.0.0.1:8866/v1`
   - API Key 填：`agent-eyes-local`
   - 保存。OpenWebUI 应能拉取到模型 `agent-eyes-main-vision`（也可在 `/v1/models` 看到）。

3. **使用**
   - 选择模型 `agent-eyes-main-vision` 开始对话。
   - 纯文字：透明转发到主模型，不调用视觉模型。
   - 上传图片 + 提问：自动走视觉预处理。流式模式下会有 `[Agent Eyes] ...` 进度提示。

## 说明

- 如果 OpenWebUI 部署在 Docker 内，`127.0.0.1` 指向的是容器自身，需改用宿主机 IP（如 `http://host.docker.internal:8866/v1`），并确保 Agent Eyes 监听地址可达（Agent Eyes 默认只监听 `127.0.0.1`，容器化部署时需调整 host；出于安全考虑，非必要不要监听 `0.0.0.0`）。
- 本机直接运行 OpenWebUI 时用 `http://127.0.0.1:8866/v1` 即可。
- 主模型 reasoning 透传取决于 OpenWebUI 是否展示 `reasoning_content` 字段；Agent Eyes 会尽量原样透传。
