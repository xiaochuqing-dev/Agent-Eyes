# ZCode 接入说明

ZCode 支持自定义 OpenAI-compatible Provider，可直接接入 Agent Eyes 网关。

## 步骤

1. **启动 Agent Eyes 网关**
   - GUI：打开 `python -m agent_eyes.gui.app`，配置好视觉/主模型后点"启动本地网关"。
   - CLI：`agent-eyes serve`（需先配置好）。

2. **在 ZCode 中配置自定义模型 / Provider**

   填入：
   ```
   Base URL: http://127.0.0.1:8866/v1
   API Key:  agent-eyes-local
   Model:    agent-eyes-main-vision
   ```

   GUI 首页"一键复制"按钮可直接粘贴这段。

3. **使用**
   - 纯文字对话：透明转发到你配置的主模型（DeepSeek / GLM / Custom），延迟接近直连，**不调用视觉模型**。
   - 发图片 + 文字：Agent Eyes 自动调用视觉模型生成视觉上下文，注入主模型做最终分析。流式模式下会先看到进度提示：
     ```
     [Agent Eyes] 已检测到图片，正在生成视觉上下文……
     [Agent Eyes] 视觉上下文已生成，正在交给主模型分析……
     ```
   - 主模型的 `reasoning_content` / `thinking` 会尽量透传（前提是主模型页勾选了"启用 thinking / reasoning 透传"）。

## 注意

- Base URL 用 `127.0.0.1` 而非 `localhost`，避免代理软件解析问题。
- 确保代理软件没有把 `127.0.0.1` 也代理出去（加入直连/绕过列表）。
- 视觉识别强度在 Agent Eyes GUI 里设置（低成本/标准/高精度），ZCode 侧不需要也无法单独配置 detail/prompt。
