# Codex Real-World Workflow Certification

## 1. Executive Summary

- 结论：真实 Codex CLI function tool 闭环、多步骤开发任务、失败恢复和连续 8 轮交互通过。
- 当前达到真实 Agent 工作流 beta，适合普通、小到中等规模的本地开发任务。
- 评级：Level 3 — Real Codex Agent workflow beta。
- 限制：不是完整 Responses API；hosted tools、namespace tools、web search 不支持，Codex Desktop、GLM、previous_response_id 和超长会话未认证。

## 2. Baseline

- ZCode stable tag：`zcode-chat-stable-v0.1`，对象仍为 `da12a6df805652a9db0a6dd654ffd7fab12a4fd8`。
- Codex 分支：`test/codex-real-world-workflows`。
- 开始前 commit：`f7ecf9e4158bc66289390231d136870638445460`。
- 修改前存档 commit：`a9b2b53`。
- 实现 commit：`6075abf66e7dbba6d11c8238c09992400fd19bb3`。
- 环境：Windows、Python 3.12.10、Codex CLI 0.142.4。
- 主模型：真实 DeepSeek `deepseek-v4-pro`。
- 视觉模型：本轮工具工作流未调用；既有 MiniMax-M3 视觉回归通过。

## 3. Scenarios Executed

| 场景 | 用户意图 | 实际工具 | 结果 | 失败点与恢复 |
|---|---|---|---|---|
| 最小工具 smoke | 列出目录 | PowerShell `Get-ChildItem` | 成功 | 无 |
| 读取与分析 | 读 README、测试和实现并定位 bug | 目录列举、文件读取 | 成功 | 首次暴露 reasoning 回传缺口，修复后重跑成功 |
| 修改并测试 | 先跑失败测试，再修复并复测 | 文件读取、写入、命令执行 | 成功 | 首次 2 个测试失败；修复后 2/2 通过 |
| 新增小功能 | 增加 `is_blank_name` 和临时测试 | 读取、写入、测试 | 成功 | 临时测试先后出现编码和语法失败；继续修正后 4/4 通过 |
| 清理临时改动 | 只删临时测试，保留正式代码 | 列举、删除、测试 | 成功 | 删除后正式测试 2/2 通过 |
| 明确代码搜索 | 用 `rg` 搜索 `function_call_output` | `rg -n` | 成功 | 找到第 242 行并正常结束 |
| 连续会话 | 混合文本、读取、测试和失败恢复 | 文件读取、命令执行 | 8/8 轮成功 | 不存在命令和文件均只失败一次，后续轮正常 |

共执行 16 个真实 Codex CLI turn：14 个成功，2 个在修复前因真实协议缺陷失败。所有失败均保留为修复证据，没有伪造成成功。

## 4. Bugs Found

1. Responses 只转换工具定义，不输出 function_call，也不接收 function_call_output。
   - 复现：模型返回结构化 `tool_calls` 后，Codex 收不到可执行事件。
   - 根因：流式适配器只消费 `content`。
   - 严重度：阻断。
   - 修复：增加非流式和流式 function_call 输出、参数分片合并、call ID 保留、结果消息回传。
   - 回归：Responses 工具往返、非流式结构、流式参数事件测试。
2. DeepSeek 工具续跑缺少上一轮 reasoning_content。
   - 复现：多次读取后报“reasoning_content must be passed back”。
   - 根因：Router 默认隐藏 reasoning，Responses 输入也未还原 reasoning 项。
   - 严重度：阻断。
   - 修复：仅为 Responses 内部续跑保留 reasoning，并绑定到 assistant 工具调用消息。
   - 回归：reasoning 与并行工具调用绑定测试；真实 CLI 重跑通过。
3. 并行工具调用被拆为多条 assistant 消息。
   - 复现：Codex 同时执行 `git status` 和测试后，上游拒绝不完整工具结果顺序。
   - 根因：逐个 function_call 转消息，没有按同一轮合并。
   - 严重度：阻断。
   - 修复：连续 function_call 合并为一条 assistant `tool_calls`，随后依次附加 tool 结果。
   - 回归：两调用、两结果顺序断言；真实 CLI 重跑通过。
4. 实现期间非流式 reasoning 排到文本 message 前。
   - 复现：完整回归中 `output[0].content` 读取失败。
   - 根因：统一调整输出顺序时影响旧文本约定。
   - 严重度：中。
   - 修复：工具响应保持 reasoning 在调用前；普通文本保持 message 为第一项。
   - 回归：完整 354/354 离线断言通过。

发现 4 个 bug，修复 4 个，未遗留阻断 bug。

## 5. Tool Loop Validation

- 工具定义输入：通过；Responses 扁平 function 定义正确转换。
- function call 输出：通过；保持结构化事件，不伪装成文本。
- arguments：通过；JSON 参数和流式片段可完整合并。
- call ID：通过；call/result 一一对应。
- tool result 回传：通过；转换为 `role=tool` 和正确 `tool_call_id`。
- 多次与并行调用：通过；真实场景超过 3 次连续调用。
- 工具失败恢复：通过；不存在命令、文件和非零测试均回传给模型并恢复。
- 最终 completion：通过；成功流均有 `response.completed`，失败流有 `response.failed` 和 `[DONE]`。
- 未通过范围：hosted tools、namespace tools、web search。

## 6. Stability And Recovery

- 连续轮次：同一 Codex 会话 8/8 轮完成，无工具结果串线和重复输出。
- 工具失败：通过；失败不无限重试，下一轮正常。
- provider / stream 失败：离线可控 provider 验证通过，输出 `response.failed`，资源清理后下一轮恢复。
- 客户端取消：离线 `test_sse_close_propagates_to_router_iterator` 通过，上游迭代器关闭并清理状态。
- response ID：独立性回归通过。
- 已知非阻断警告：Codex CLI 对 Agent Eyes `/v1/models` 使用 fallback metadata；未影响工具执行和 completion。

## 7. Test Results

- `python scripts/offline_responses_test.py`：107/107 通过，0 失败。
- `scripts/run-offline-vision-tests.bat`：10 组、354/354 断言通过，0 失败。
- 真实 Codex CLI：16 个 turn，14 成功，2 个修复前真实失败；最终 4 个主场景和 8 轮连续会话均通过。
- fixture：初始 2 个测试真实失败；修复后 2/2；新增功能临时测试最终 4/4；清理后正式测试 2/2。
- ZCode 回归：非流式、流式、工具字段、单图、多图、vision receipt、fail-closed、per-turn isolation 和 stream cleanup 全部通过。
- API Key：无泄漏断言通过，未持久化完整 prompt。

## 8. Changes Made

- `src/agent_eyes/gateway/responses.py`：完成最小 function tool bridge、reasoning 交接和流式事件输出。
- `src/agent_eyes/core/router.py`：仅为 Responses 内部续跑保留 reasoning。
- `scripts/offline_responses_test.py`：增加工具往返、并行调用、非流式和流式回归。
- `README.md`：更新真实 Agent 工作流 beta 范围、限制和排查入口。
- 未修改 Router 架构、Vision Pipeline、MiniMax/DeepSeek Provider、ZCode endpoint 或稳定 tag。
- 对 ZCode 的影响：无行为变更，完整回归通过。

## 9. Known Limitations

- GLM 未测试。
- Codex Desktop 未认证。
- hosted tools、namespace tools、web search 不支持。
- `previous_response_id` 未认证。
- 超长会话未认证。
- 多图压力测试未完成。
- Codex CLI 模型元数据使用 fallback，功能可用但有警告。

## 10. Git State

- 当前分支：`test/codex-real-world-workflows`。
- 实现 commit：`6075abf66e7dbba6d11c8238c09992400fd19bb3`。
- 报告 commit：包含本文件的后续认证提交；交付回复提供最终 SHA。
- push：报告编写时待执行，交付前必须完成。
- stable tag：`zcode-chat-stable-v0.1` 未移动。
- 新 Codex tag：达到 Level 3，计划创建 `codex-agent-beta-v0.1`。

## 11. Rollback

- 回到 ZCode 稳定基线：`git switch --detach zcode-chat-stable-v0.1`。
- 返回当前 Codex 分支：`git switch test/codex-real-world-workflows`。
- 不移动、不覆盖 `zcode-chat-stable-v0.1`。

## 12. Recommendation

### Level 3

Real Codex Agent workflow beta。

端到端 function tool 闭环、多步骤开发任务、失败恢复、8 轮连续交互和 ZCode 回归均真实通过；不选择 Level 4，因为完整 Responses API、Codex Desktop、hosted/namespace/web tools 和超长会话仍未覆盖。
