@echo off
REM ============================================================
REM  Agent Eyes - Windows GUI exe 打包脚本 (开发者构建工具)
REM
REM  用途: 一键打包 dist\AgentEyes.exe
REM  这是开发者构建工具，不是普通用户每天运行的入口。
REM  普通用户直接双击 dist\AgentEyes.exe 即可。
REM ============================================================
setlocal

REM 切换到本脚本所在目录的上一级（项目根目录）
cd /d "%~dp0\.."

echo [build] 项目根目录: %CD%

REM 1. 检查 python
where python >nul 2>&1
if errorlevel 1 (
    echo [build] 未找到 python。请先安装 Python 3.11+ 并加入 PATH。
    pause
    exit /b 1
)

REM 2. 检查 PyInstaller
python -c "import PyInstaller" >nul 2>&1
if errorlevel 1 (
    echo [build] 未安装 PyInstaller，正在安装 ...
    python -m pip install --upgrade pyinstaller
    if errorlevel 1 (
        echo [build] PyInstaller 安装失败。请手动执行: python -m pip install pyinstaller
        pause
        exit /b 1
    )
)

REM 3. 确保项目依赖已安装（fastapi/uvicorn/httpx/Pillow）
echo [build] 检查项目依赖 ...
python -m pip install -r requirements.txt >nul 2>&1

REM 4. 清理旧产物（避免缓存导致重复文件）
if exist dist\AgentEyes.exe (
    echo [build] 删除旧的 dist\AgentEyes.exe
    del /q dist\AgentEyes.exe
)

REM 5. 打包 GUI 入口 (windowed, noconsole)
echo [build] 开始打包 AgentEyes.exe ...
python -m PyInstaller AgentEyes.spec --noconfirm
if errorlevel 1 (
    echo.
    echo [build] 打包失败。请查看上方错误信息。
    pause
    exit /b 1
)

REM 6. 确认产物
if not exist dist\AgentEyes.exe (
    echo.
    echo [build] 打包过程未报错，但未找到 dist\AgentEyes.exe。请检查 AgentEyes.spec。
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  打包成功!
echo  exe 位置: %CD%\dist\AgentEyes.exe
echo  双击该 exe 即可打开 Agent Eyes GUI 配置中心。
echo  注意: exe 不含任何用户 API Key; 配置/日志/缓存写入 %%USERPROFILE%%\.agent-eyes
echo ============================================================
echo.
pause
endlocal
