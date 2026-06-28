@echo off
REM ============================================================
REM  Agent Eyes - GUI 配置中心启动脚本
REM  双击本文件即可启动图形配置界面。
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

echo [Agent Eyes] 启动 GUI 配置中心 ...
python -m agent_eyes gui

REM 如果异常退出，保留窗口以便看到错误信息
if errorlevel 1 (
    echo.
    echo [Agent Eyes] GUI 退出码 %errorlevel%。如需排查，可改用命令行:
    echo   agent-eyes serve        启动网关
    echo   agent-eyes config       查看配置
    echo   agent-eyes test --target full   自检
    pause
)

endlocal
