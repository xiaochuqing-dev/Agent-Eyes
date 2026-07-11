# Agent Eyes

> Agent Eyes is a local AI vision gateway that lets text-based agents understand images through pluggable vision models.
>
> Agent Eyes 是一个本地 AI 视觉网关，通过可插拔视觉模型，为文本 Agent 提供图片理解能力。

---

## 1. 项目简介

Agent Eyes 运行在**你自己的电脑上**，对外模拟一个 **OpenAI-compatible 模型 API 服务**，对内把"视觉模型"和"主文本模型"串起来。它的目标是让**原本没有视觉能力的文本 Agent / 文本模型**，通过外部视觉模型获得图片理解能力。

你仍然在原来的 Agent（ZCode / Codex / Cherry Studio / OpenWebUI / cc-switch / 任何支持自定义 API Base URL 的客户端）里工作，不需要在 Agent Eyes 里聊天，不需要手动上传图片，不需要复制 OCR 结果。Agent Eyes 只是在本地作为"模型网关"工作。

### 工作原理

```
你的客户端 (ZCode / cc-switch / Cherry Studio / OpenWebUI / ...)
        │  (OpenAI-compatible 请求)
        ▼
Agent Eyes 本地网关  (http://127.0.0.1:8866/v1)
        │
        ├── 纯文字请求 ───────────────────► 直接转发给主模型 (DeepSeek / GLM / Custom)
        │                                          │
        │                                          ▼
        │                                     返回给客户端
        │
        └── 图文请求 ──► 视觉模型 (MiniMax-M3 / Custom) 生成"视觉上下文包"
                              │
                              ▼
                        把图片替换为视觉上下文，注入主模型
                              │
                              ▼
                        主模型基于 用户问题 + 视觉上下文 做最终分析
                              │
                              ▼
                        返回给客户端
```

关键点：
- 视觉模型**只生成视觉上下文**（Visual Context Packet），**不回答用户问题**。
- 主模型负责**最终分析**。
- 纯文字请求**不调用视觉模型**，透明转发，延迟接近直连。
- 主模型的 `reasoning_content` / `thinking` 会尽量透传。

## 2. 适合谁使用

- 用 ZCode / Codex / Cherry Studio / OpenWebUI / cc-switch 等客户端，但主模型（DeepSeek / GLM 等）本身没有视觉能力的人。
- 想用 MiniMax-M3 等视觉模型给自己的文本 Agent "装上眼睛"，又不想换主力模型的人。
- 注重隐私、希望所有数据只在自己电脑和自配供应商之间流转的人。

## 3. 不适合谁使用

- 想要云端服务、公共中转站、共享 API Key 的人（Agent Eyes 不提供）。
- 想要一个聊天界面的人（Agent Eyes 是网关，不是聊天客户端）。
- 客户端不支持自定义 API Base URL 的人（无法接入网关模式）。
- 需要 Anthropic 原生协议、MCP、Hook 的人（V1.0 暂不做）。

## 4. 隐私说明

详见 [docs/privacy.md](docs/privacy.md)。要点：

- Agent Eyes **不是公共中转站**。它运行在你自己的电脑上。
- 你使用**自己的 API Key**。
- 默认只监听 `127.0.0.1`，不监听 `0.0.0.0`。
- 图片只会发送给**你自己配置的视觉模型供应商**。
- 文本和视觉上下文只会发送给**你自己配置的主模型供应商**。
- 默认**不保存图片、不保存完整 prompt、不保存完整模型响应**。
- API Key 只保存在本地 `config.toml`，日志永不打印 Key，错误信息绝不包含 Key。
- 不内置作者 API Key，不收集遥测。
- 项目作者**不会接触**你的 Key、图片或请求内容。

诚实说明：Agent Eyes 不会额外增加项目作者这个第三方，但你仍然需要信任你自己配置的模型供应商。

## 5. 安装方式

需要 **Python 3.11+**（推荐 3.12）。

```bash
# 1. 克隆 / 解压项目
git clone https://github.com/xiaochuqing-dev/Agent-Eyes.git
cd Agent-Eyes

# 2. 安装运行时依赖
python -m pip install -r requirements.txt
# 或可编辑安装（同时注册 agent-eyes 命令）
python -m pip install -e .

# 3.（可选）安装开发依赖：打包 exe / 跑测试时需要
python -m pip install -r requirements-dev.txt
```

依赖：`fastapi`、`uvicorn`、`httpx`、`Pillow`。GUI 使用 Python 自带的 `tkinter`（通常已随 Python 安装）。开发依赖（`requirements-dev.txt`）：`pyinstaller`（仅打包 exe 时需要）。

## 6. 快速开始

Agent Eyes 提供**三层入口**，普通用户只需第一层。

### 第一层：普通用户推荐（双击 exe）

1. 双击 `dist\AgentEyes.exe`（或从发布包取出该 exe 双击）。
2. 在 GUI 中配置视觉模型 / 主模型的 API Key。
3. 在 GUI 中点"启动本地网关"。
4. 把下面这组信息填入 ZCode / cc-switch / Cherry Studio / OpenWebUI 等支持 OpenAI-compatible 的客户端：

   ```
   Base URL: http://127.0.0.1:8866/v1
   API Key:  agent-eyes-local
   Model:    agent-eyes-main-vision
   ```

5. 在 GUI 中点"停止网关"即可关闭。

> `AgentEyes.exe` **不包含任何用户 API Key**；配置 / 日志 / 缓存写入用户目录 `%USERPROFILE%\.agent-eyes`，与 exe 所在位置无关。用户仍需在 GUI 中填写自己的 MiniMax / DeepSeek / GLM Key。

### 第二层：源码运行

已安装 Python 3.11+ 与依赖时：

```bash
agent-eyes gui                  # 启动 GUI 配置中心
agent-eyes serve                # 启动本地网关
agent-eyes test --target full   # 一键自检
python -m agent_eyes.gui.app    # 等价于 gui
```

### 第三层：开发调试

| 入口 | 作用 |
|---|---|
| `scripts/start-gui.bat` | 源码方式启动 GUI（调试用） |
| `scripts/start-gateway.bat` | 源码方式启动网关（调试用） |
| `scripts/build-exe.bat` | 一键打包 `dist\AgentEyes.exe`（开发者构建工具） |

> ⚠ bat 脚本只是**源码运行 / 开发调试**的便利入口，**不是普通用户的主要使用方式**。普通用户使用 `AgentEyes.exe` 即可。

### GUI 内的操作流程

1. 配置**视觉模型**（Provider / API Key / Base URL / Model / 视觉识别强度 / 网络）。
2. 配置**主模型**（Provider / API Key / Base URL / Model / 网络）。
3. 点"测试视觉模型""测试主模型"。
4. 点"启动本地网关"——GUI 会自动通过 `/v1/health` 校验是否启动成功。
5. 把接入信息复制到你的客户端。
6. 用完点"停止网关"。

GUI 网关状态：未启动 / 启动中 / 运行中 / 停止中 / 启动失败。端口被占用时会给出清晰提示而非崩溃。关闭 GUI 时若网关仍在运行，会询问"停止并退出 / 保持运行并退出 / 取消"。

## 7. GUI 使用说明

GUI 是**配置中心**，不是聊天窗口。包含 5 个标签页：

- **首页 / 接入**：网关状态、启动/停止、OpenAI-compatible 接入信息（Base URL / API Key / Model）、一键复制、测试按钮、当前配置概览。
- **视觉模型**：Provider(minimax/custom)、API Key、Base URL、Model、网络模式、视觉识别强度（**唯一**面向用户的强度选项）。
- **主模型**：Provider(deepseek/glm/custom)、API Key、Base URL、Model、是否启用 reasoning 透传、网络模式。
- **行为 / 隐私**：进度提示模式、日志模式(safe/debug/full)、隐私开关、成本预算、超时与缓存。
- **日志 / 成本**：今日/累计成本、最近调用日志、清空日志。

GUI 只暴露"视觉识别强度"一个选项，**不暴露** detail 和 prompt preset 的错配组合。底层 detail / prompt preset / max output 由强度自动绑定，只读展示。

## 8. CLI 使用说明

```bash
agent-eyes gui                                         # 启动 GUI 配置中心
agent-eyes serve [--host 127.0.0.1] [--port 8866]      # 启动本地网关
agent-eyes config                                      # 查看配置摘要（不显示完整 Key）
agent-eyes test [--target vision|main|full]            # 测试连接
agent-eyes cost                                        # 查看成本统计
agent-eyes extract <image> [<image> ...]               # 单独对图片生成视觉上下文（调试）
              [--vision-level low|standard|high]
```

CLI 与 GUI 调用**同一套 Core 逻辑**。`extract` 支持 `--vision-level low/standard/high` 或 `compact/balanced/rich`，但不允许 `detail=high + prompt=compact` 这种错配组合。

## 8.1 Windows GUI exe 打包

普通用户使用 `dist\AgentEyes.exe`（双击即开 GUI）。开发者可用以下方式自行打包：

```bash
# 方式一：双击脚本
scripts\build-exe.bat

# 方式二：命令行
python -m pip install -r requirements-dev.txt   # 安装 pyinstaller
python -m PyInstaller AgentEyes.spec --noconfirm
```

产物：`dist\AgentEyes.exe`（约 25 MB，windowed 模式，**无命令行黑窗口**）。

打包说明：
- 使用 `AgentEyes.spec`（PyInstaller），`console=False`，双击直接打开 GUI。
- exe **不包含**任何用户 API Key、`config.toml`、`logs/`、`cache/`。
- 运行时配置 / 日志 / 缓存写入用户目录 `%USERPROFILE%\.agent-eyes`，与 exe 所在位置无关——可把 exe 拷到任意目录双击运行。
- `build/` 与 `dist/` 已被 `.gitignore` 排除，不进入 Git。
- `AgentEyes.spec` 不含敏感信息与本机绝对路径，已提交以便复现打包。

## 9. cc-switch 接入说明

详见 [examples/cc-switch.md](examples/cc-switch.md)。要点：

```
Base URL: http://127.0.0.1:8866/v1
API Key:  agent-eyes-local
Model:    agent-eyes-main-vision
```

把这组信息作为自定义 Provider 填入 cc-switch，再由 cc-switch 同步到支持的 Agent。注意：cc-switch 是第三方工具，Agent Eyes 不依赖它但推荐搭配使用；只适用于支持自定义 API Base URL 的 Agent。

## 10. ZCode / OpenAI-compatible 客户端接入说明

详见 [examples/zcode.md](examples/zcode.md) 和 [examples/openwebui.md](examples/openwebui.md)。通用步骤：

1. 启动 Agent Eyes 网关（GUI 或 `agent-eyes serve`）。
2. 在客户端的"自定义模型 / 自定义 Provider / OpenAI-compatible"配置里填入上面的 Base URL / API Key / Model。
3. 照常发文字、发图片、发图文请求。纯文字透明转发；图文自动走视觉预处理。

默认 `progress_mode = "compact"`：普通纯文本、工具结果回传和 Agent 内部续跑不会输出 Agent Eyes 状态；新图片处理与图片缓存复用只显示必要提示。调试时可改为 `verbose`，完全静默正常状态可用 `silent`。

当前轮只要包含图片附件，就会按图片 hash 调用视觉模型或复用该图片绑定的视觉上下文；缓存命中不会被误判为纯文本。无图时仅在用户明确追问上一张图片时复用旧视觉上下文。

### 协议与稳定状态

| 客户端 | 协议 | Endpoint | 当前状态 |
|---|---|---|---|
| ZCode | OpenAI Chat Completions | `/v1/chat/completions` | 稳定基线 `zcode-chat-stable-v0.1` |
| Codex | OpenAI Responses | `/v1/responses` | 真实 Agent 工具工作流 beta，已通过 Codex CLI 实测 |

`zcode-chat-stable-v0.1` 是开始 Codex 和后续协议开发前的 ZCode 回滚点，不应移动或覆盖。

### Codex 接入说明（V1.1）

Codex 自定义模型使用 **Responses API**（`POST /v1/responses`），而非 Chat Completions。先启动 Agent Eyes，再在 Codex 的 `config.toml` 中配置自定义 provider：

```toml
model_provider = "agent_eyes"
model = "agent-eyes-main-vision"

[model_providers.agent_eyes]
name = "Agent Eyes"
base_url = "http://127.0.0.1:8866/v1"
wire_api = "responses"
requires_openai_auth = true
```

本地网关接入信息仍为 Base URL `http://127.0.0.1:8866/v1`、API Key `agent-eyes-local`、模型 `agent-eyes-main-vision` 或 `agent-eyes-vision-direct`。Codex 自定义 provider 需要可用的认证状态，但 Agent Eyes 不会把 Codex 的认证信息转发给主模型供应商。

当前已验证：

- 非流式与流式纯文本、明确的 `response.completed`、连续请求隔离和长流完整结束。
- Codex CLI 0.142.4 经 Agent Eyes 调用真实 DeepSeek 上游；本轮未认证 Codex Desktop。
- 基础 PNG 图文请求进入现有视觉核心，并经 MiniMax + DeepSeek 返回结果。
- Responses function 工具已完成定义输入、结构化调用输出、参数分片合并、call ID 对应、工具结果回传、并行调用合并和 DeepSeek reasoning 续接。
- 已验证目录列举、文件读取、文本搜索、文件写入、命令执行、测试失败后修复重跑、工具失败恢复、8 轮连续会话与下一轮状态恢复。
- `/v1/chat/completions`、`/v1/models`、`/v1/health` 和 ZCode 回归保持通过。

当前限制：仅支持 function tools；hosted tools、namespace tools 和 web search 不支持。Codex Desktop、GLM、`previous_response_id`、超长会话和多图压力测试仍未认证。当前是 Agent 工作流 beta，不是完整 Responses API 或广泛生产就绪支持。工具失败优先查看 `%USERPROFILE%\.agent-eyes\responses_errors.log`，需要事件序列时设置 `AGENT_EYES_DEBUG_RESPONSES=1` 后查看 `responses_debug.log`。

## 11. Provider 配置说明

### 视觉 Provider

| Provider | 默认 Base URL | 默认 Model | 协议 |
|---|---|---|---|
| MiniMax-M3 | `https://api.minimaxi.com/v1` | `MiniMax-M3` | OpenAI-compatible vision chat |
| Custom | 用户填写 | 用户填写 | OpenAI-compatible |

### 主模型 Provider

| Provider | 默认 Base URL | Model |
|---|---|---|
| DeepSeek | `https://api.deepseek.com` | 用户填写（如 `deepseek-chat`） |
| GLM | `https://open.bigmodel.cn/api/paas/v4` | 用户填写 |
| Custom | 用户填写 | 用户填写 |

Provider 层接收统一的 `vision_level`，内部映射到 `provider_detail` / `prompt_preset` / `max_vision_output`，上层 UI 不自行拼凑底层参数。

> **已测试 Provider**：MiniMax-M3（视觉）、DeepSeek（主模型）。
> **理论兼容 Provider**：GLM、其他 OpenAI-compatible 视觉/文本端点。
> **未测试 Provider**：通过 Custom 配置自行接入。Agent Eyes 不承诺所有 Provider 都已实测。

## 12. 视觉识别强度说明

普通用户只看到一个选项，内部强绑定（不可错配）：

| 强度 | detail | prompt preset | max output | 适用 |
|---|---|---|---|---|
| **低成本** (low) | low | compact | 1200~1500 | 更快、更省，普通图片理解 |
| **标准** (standard, 推荐) | default | balanced | 2000~2500 | 兼顾质量和成本 |
| **高精度** (high) | high | rich | 3500~5000 | 更慢、更贵，复杂/密集内容，**需显式选择** |

这样避免"选了低成本却底层用 high detail + rich prompt"导致的成本/质量错配。V1.0 不开放专家错配配置。

## 13. 成本控制说明

- 记录视觉/主模型调用 token，估算各自成本，显示本次与累计成本。
- 支持软预算（接近提醒）与硬预算（超出阻止高精度视觉调用）。
- MiniMax 等价格写成**配置常量**（在 GUI 行为页 / `config.toml` 的 `[pricing]` 段），方便修改，不写死在逻辑中。
- 日志默认只记录安全元数据（时间/provider/model/是否含图/强度/detail/preset/token/成本/成功失败/错误类型）。
- 三种日志模式：`safe`（默认，仅元数据）、`debug`（+视觉上下文，不存图）、`full`（+完整请求响应，含敏感信息，开启前会警告）。

## 14. 网络代理说明

链路分两段：

- **第一段**（客户端 → Agent Eyes）：固定 `http://127.0.0.1:8866`，**不走代理**。
- **第二段**（Agent Eyes → 供应商）：按 Provider 单独配置：
  - `direct`：直连，不用系统代理（国内 MiniMax/DeepSeek/GLM 默认建议）。
  - `system`：跟随系统代理（海外供应商可选）。
  - `manual`：手动填写 HTTP/HTTPS 代理。
  - `none`：明确禁用代理。

GUI / CLI `test` 提供连接测试，并显示最近一次错误与排查提示。

## 15. 常见问题

- **端口被占用？** 换端口（`--port` 或 GUI 首页 Base URL）或关闭占用程序。
- **客户端连不上网关？** 检查：1) 是否已 `serve`；2) Base URL 是否 `http://127.0.0.1:8866/v1`；3) 防火墙；4) 代理软件是否错误代理了 `127.0.0.1`。
- **视觉模型返回不是 JSON？** Agent Eyes 会检测并最多重试一次（加强约束），仍失败则拦截、不注入主模型。
- **视觉模型越权直接回答了？** 已实现越权检测：保留客观视觉证据字段，丢弃结论性内容，必要时重试，绝不把越权内容注入主模型。
- **高精度被阻止？** 累计成本超过硬预算时会阻止高精度视觉调用。调高硬预算或改用低成本/标准模式。
- **同一张图重复收费？** 默认按图片哈希缓存视觉上下文（不存原图），可在 GUI 关闭/清空。

## 16. 故障排查

详见 [docs/troubleshooting.md](docs/troubleshooting.md)。

```bash
# 一步自检
agent-eyes test --target full
# 查看配置
agent-eyes config
# 查看成本与日志
agent-eyes cost
```

## 17. 开发路线图

**V1.0（当前）**：OpenAI-compatible 网关、GUI 配置中心、CLI、MiniMax-M3 视觉 Provider、DeepSeek/GLM/Custom 主模型 Provider、视觉上下文包、三档强度强绑定、越权检测、成本统计、隐私优先、流式 + reasoning 透传。

**V2.0+（计划，不在本版范围）**：Anthropic-compatible 网关、MCP、Hook、专家模式（detail/preset 独立配置 + 错配警告）、完整打包 exe、插件市场、第三个调度模型、云端/多用户等。

## 18. 项目结构

```
agent-eyes/
  README.md  LICENSE  .gitignore  pyproject.toml  requirements.txt
  AgentEyes.spec            # PyInstaller 打包配置 (可复现打包, 无敏感信息)
  config.example.toml       # 配置模板 (所有 api_key 为空)
  src/agent_eyes/
    __init__.py  main.py  __main__.py  main_gui.py   # main_gui = exe 入口
    core/        router  vision_pipeline  prompt_presets  vision_levels  cost  privacy  overreach  cache
    gateway/     openai_gateway  stream  models  errors
    providers/   base  vision_provider  main_provider
    config/      settings  storage
    gui/         app  pages/
    cli/         commands
    logs/        usage_logger
    utils/       image  proxy  security
  scripts/  start-gui.bat  start-gateway.bat  build-exe.bat   # 调试/打包脚本
  examples/  cc-switch.md  zcode.md  openwebui.md
  docs/       privacy.md  troubleshooting.md
  dist/       AgentEyes.exe   # 打包产物 (gitignored, 不进入 Git)
```

设计原则：Core 逻辑独立；Gateway / CLI / GUI 都只调用 Core，不写各自的业务逻辑；三份视觉 prompt 固化内置；视觉强度统一管理底层绑定。

## License

MIT
