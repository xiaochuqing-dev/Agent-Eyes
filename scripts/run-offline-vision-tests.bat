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

python scripts/offline_vision_parser_test.py

REM 保留窗口查看结果
echo.
pause
endlocal
