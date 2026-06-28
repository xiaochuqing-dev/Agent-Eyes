@echo off
REM ============================================================
REM  Agent Eyes - 本地网关启动脚本
REM  双击本文件即可启动 OpenAI-compatible 本地网关。
REM  启动后可被 ZCode / cc-switch / Cherry Studio / OpenWebUI 等客户端
REM  通过 http://127.0.0.1:8866/v1 接入。
REM ============================================================
setlocal

REM 切换到本脚本所在目录（即项目根目录），无论从哪里双击都能正确定位
cd /d "%~dp0\.."

REM 优先使用 PATH 中的 python；找不到则提示
where python >nul 2>&1
if errorlevel 1 (
    echo [Agent Eyes] 未找到 python。请先安装 Python 3.11+ 并加入 PATH。
    echo 下载: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [Agent Eyes] 启动本地网关 ...
echo [Agent Eyes] 接入信息:
echo   Base URL: http://127.0.0.1:8866/v1
echo   API Key:  agent-eyes-local
echo   Model:    agent-eyes-main-vision
echo [Agent Eyes] 按 Ctrl+C 或直接关闭本窗口停止。
echo.

REM 直接前台运行，关闭窗口即停止网关
python -m agent_eyes serve

REM 异常退出时保留窗口
if errorlevel 1 (
    echo.
    echo [Agent Eyes] 网关退出码 %errorlevel%。
    echo 常见原因: 端口被占用 / 配置未填写 / 依赖未安装。
    echo 排查: agent-eyes test --target full
    pause
)

endlocal
