# cc-switch 接入说明

[cc-switch](https://github.com/farion1231/cc-switch) 是一个第三方模型供应商切换工具。Agent Eyes 不依赖 cc-switch，但推荐搭配使用——你可以把 Agent Eyes 作为其中一个 Provider 配置进去，再由 cc-switch 同步到支持的 Agent。

> 注意：cc-switch 是独立第三方项目，Agent Eyes 不对其负责。请以 cc-switch 自身文档为准。

## 接入信息

先启动 Agent Eyes 网关（GUI 点"启动本地网关"，或 `agent-eyes serve`），然后在 cc-switch 中新增一个自定义 Provider：

```
Base URL: http://127.0.0.1:8866/v1
API Key:  agent-eyes-local
Model:    agent-eyes-main-vision
```

GUI 首页有"一键复制 cc-switch / ZCode 配置"按钮，可直接粘贴。

## 说明

1. cc-switch 是第三方工具，Agent Eyes 不依赖它，但推荐搭配。
2. 适用于支持自定义 API Base URL 的 Agent（Claude Code、Codex 等，具体以 cc-switch 支持列表为准）。
3. 如果某个 Agent **不支持**自定义 API，则 Agent Eyes 网关模式无法接入。
4. 切换到 Agent Eyes 这个 Provider 后，该 Agent 的图文请求会自动走 Agent Eyes 的视觉预处理链路；纯文字请求透明转发到你配置的主模型。

## 验证

配置后，在 Agent 里发一条纯文字消息，应能正常回复；再发一张图片 + 问题，应先看到类似 `[Agent Eyes] 已检测到图片，正在生成视觉上下文……` 的进度提示（流式模式下），随后得到基于视觉上下文的主模型回答。
