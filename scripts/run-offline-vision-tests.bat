@echo off
REM ============================================================
REM  Agent Eyes - 离线视觉输出回归测试 (一键运行)
REM
REM  双击即可运行。不调用任何真实 API / 模型 / 网关。
REM  测试 Agent Eyes 对视觉模型各类返回输出的解析、清洗、降级、日志能力。
REM ============================================================
setlocal

REM 切换到项目根目录 (本脚本在 scripts/ 下)
cd /d "%~dp0\.."

echo [Agent Eyes] 离线视觉输出回归测试
echo 项目根目录: %CD%
echo.

REM 优先使用 PATH 中的 python
where python >nul 2>&1
if errorlevel 1 (
    echo [错误] 未找到 python。请先安装 Python 3.11+ 并加入 PATH。
    pause
    exit /b 1
)

echo ===== 1/10 视觉输出解析回归测试 =====
python scripts/offline_vision_parser_test.py
if errorlevel 1 goto :failed

echo.
echo ===== 2/10 双路由测试 =====
python scripts/offline_route_test.py
if errorlevel 1 goto :failed

echo.
echo ===== 3/10 Responses API 兼容测试 =====
python scripts/offline_responses_test.py
if errorlevel 1 goto :failed

echo.
echo ===== 4/10 多轮图片路由测试 =====
python scripts/offline_multiturn_image_test.py
if errorlevel 1 goto :failed

echo.
echo ===== 5/10 视觉上下文绑定 + 伪工具调用熔断测试 =====
python scripts/offline_context_binding_toolcall_test.py
if errorlevel 1 goto :failed

echo.
echo ===== 6/10 图片附件兼容测试 =====
python scripts/offline_image_attachment_test.py
if errorlevel 1 goto :failed

echo.
echo ===== 7/10 流式异常 + 状态隔离测试 =====
python scripts/offline_stream_status_isolation_test.py
if errorlevel 1 goto :failed

echo.
echo ===== 8/10 多图片视觉上下文测试 =====
python scripts/offline_multi_image_context_test.py
if errorlevel 1 goto :failed

echo.
echo ===== 9/10 每轮隔离 + 流式恢复测试 =====
python scripts/offline_per_turn_stream_recovery_test.py
if errorlevel 1 goto :failed

echo.
echo ===== 10/10 视觉回执 + fail-closed 证据交接测试 =====
python scripts/offline_vision_receipt_fail_closed_test.py
if errorlevel 1 goto :failed

echo.
echo ===== 全部离线测试通过 =====
goto :done

:failed
echo.
echo [错误] 存在测试失败，见上方输出。

:done
echo.
pause
endlocal
