# 故障排查

## 一键自检

```bash
agent-eyes test --target full
```

会依次测试：视觉模型连接 → 主模型连接 → 本地网关在线状态，并给出排查提示。

## 常见问题

### 1. 本地端口被占用
- 现象：`serve` 启动报 `Address already in use` / 端口占用。
- 解决：换端口（`agent-eyes serve --port 8867`，或 GUI 首页改 Base URL 后保存），或关闭占用 8866 端口的程序。

### 2. 本地网关连不上
排查清单：
1. Agent Eyes 是否已启动？（`agent-eyes serve` 或 GUI 点了"启动"）
2. Base URL 是否为 `http://127.0.0.1:8866/v1`？（不要用 `localhost`，避免代理/解析问题）
3. 防火墙是否拦截了 8866 端口？
4. 代理软件（Clash / v2ray 等）是否错误代理了 `127.0.0.1` / `localhost`？把本地地址加入代理软件的直连/绕过列表。

### 3. API Key 未配置 / 无权限 (auth_error)
- 检查视觉模型与主模型的 API Key 是否填对。
- 检查 Key 是否有对应模型的调用权限。
- 检查 Key 是否有余额。

### 4. 接口或模型不存在 (HTTP 404 / not_found)
- 检查 Base URL 是否正确（DeepSeek 是 `https://api.deepseek.com`，GLM 是 `https://open.bigmodel.cn/api/paas/v4`，MiniMax 是 `https://api.minimaxi.com/v1`）。
- 检查 Model 名是否拼写正确。

### 5. 余额/额度不足 (insufficient_quota)
- 视觉或主模型供应商账户余额不足，请充值。

### 6. 视觉模型超时
- 默认视觉超时 30s，可在 GUI「行为 / 隐私」页调大。
- 复杂图片 + 高精度模式会较慢，可改用标准/低成本模式。
- 检查到视觉供应商的网络（国内 MiniMax 建议直连）。

### 7. 主模型超时
- 默认主模型超时 120s，可调大。
- 长 reasoning 输出可能需要更久。

### 8. 图片格式不支持 / 图片过大
- 支持常见格式（PNG/JPEG/GIF/WebP 等）。
- 远程图片超过 20MB 会拒绝；超大图会自动压缩到长边 2048px。

### 9. 请求没拿到真实图片
- 检查客户端是否真的以 `image_url` 块发送了图片（data URL 或 http/https URL）。
- data URL 形如 `data:image/png;base64,...`。

### 10. 视觉模型输出不是合法 JSON
- Agent Eyes 会检测并最多重试一次（加强约束），仍失败则**拦截并不注入主模型**，返回明确错误。
- 多见于视觉模型能力较弱或被诱导越权。可尝试切换视觉模型或降低/提高强度。

### 11. 视觉模型越权直接回答了用户问题
- 已实现越权检测：保留客观视觉证据字段，丢弃结论性内容，必要时重试一次。
- 越权内容**不会**直接注入主模型上下文。
- GUI 调试日志（debug 模式）可查看「视觉模型越权已拦截」记录。

### 12. reasoning / thinking 看不到
- 确认主模型页勾选了"启用 thinking / reasoning 透传"。
- 确认主模型本身支持 `reasoning_content`（DeepSeek）或 `thinking`（部分模型）。
- 流式模式下 Agent Eyes 会转发 `delta.reasoning_content`。

### 13. stream 处理失败
- 检查主模型供应商是否支持 SSE 流式。
- 查看日志中的 `stream_error`。
- Codex 出现 `stream closed before response.completed` 时，先确认 Base URL 以 `/v1` 结尾，并直接检查 `/v1/health` 与 `/v1/models`。
- 开启 `AGENT_EYES_DEBUG_RESPONSES=1` 后复现，可查看 `~/.agent-eyes/data/responses_debug.log` 中的脱敏请求摘要和 SSE 事件顺序；排查后关闭该变量。
- 正常 Responses 流应依次包含 `response.created`、至少一个 `response.output_text.delta`、`response.completed`，随后连接结束。
- 出现 `tools[0]: missing field function` 表示客户端的 Responses 工具定义未转换为上游 Chat Completions 结构；请确认运行的是包含 Codex 工具转换修复的版本。
- 默认不会保存完整 Codex 请求体；不要通过记录原始 prompt、图片数据或 Authorization header 来排查。

### 14. 视觉识别强度配置错配
- V1.0 不允许 `low detail + rich prompt` 这类错配——强度选项已强绑定底层参数。
- 若用 CLI `--vision-level`，只接受 `low/standard/high` 或 `compact/balanced/rich`。

### 15. 高精度视觉调用被阻止
- 累计成本超过硬预算时会阻止高精度（high）视觉调用。
- 在 GUI 调高硬预算，或改用低成本/标准模式，或清除成本统计后继续。

## 获取帮助信息

```bash
agent-eyes config      # 当前配置（Key 已脱敏）
agent-eyes cost        # 成本与最近日志
```

排查兼容性问题时，可临时把日志模式切到 `debug`（不含图、不含 Key），复现后查看 `~/.agent-eyes/data/usage.jsonl`。排查完请切回 `safe`。
