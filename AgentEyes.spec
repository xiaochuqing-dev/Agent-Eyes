# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for Agent Eyes Windows GUI executable (AgentEyes.exe).

Goals (see packaging prompt section 3):
  * onefile, windowed (NO console window) — double-click opens the GUI directly
  * no user API Key, no config.toml, no logs/, no cache/ bundled in
  * runtime config/logs/cache are written to %USERPROFILE%\\.agent-eyes
  * bundles all needed hidden imports (fastapi/uvicorn/PIL/httpx data + modules)

This spec contains NO secrets and NO machine-specific absolute paths beyond
PyInstaller's standard runtime variables (e.g. SPECPATH). It is safe to commit.

Build:  scripts\\build-exe.bat   (or:  pyinstaller AgentEyes.spec --noconfirm)
Output: dist\\AgentEyes.exe
"""

import sys
from pathlib import Path

block_cipher = None

# Project root = the directory that contains this spec file.
project_root = SPECPATH  # set by PyInstaller to the spec file's directory
src_dir = Path(project_root) / "src"

# --- Hidden imports that PyInstaller's static analysis tends to miss ---
hiddenimports = [
    # Our own package (tkinter GUI entry + all submodules used at runtime).
    "agent_eyes",
    "agent_eyes.gui.app",
    "agent_eyes.cli.commands",
    "agent_eyes.gateway.openai_gateway",
    # core modules imported through the router/gateway chain (explicit so
    # PyInstaller's static analysis never misses them under partial imports).
    "agent_eyes.core.router",
    "agent_eyes.core.tool_guard",
    "agent_eyes.core.history_clean",
    "agent_eyes.core.vision_pipeline",
    # uvicorn workers / protocol modules (imported dynamically).
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    # fastapi / starlette routing bits.
    "fastapi",
    "starlette",
    "starlette.routing",
    "anyio._backends._asyncio",
    # Pillow plugins.
    "PIL._tkinter_finder",
]

# --- Collect data + binaries for packages with non-.py assets ---
datas = []
binaries = []

# Use Tree to pull in package data we ship (py.typed etc.) without pulling any
# user runtime files. We explicitly do NOT include config.toml / logs / cache.
a = Analysis(
    [str(src_dir / "agent_eyes" / "main_gui.py")],
    pathex=[str(src_dir)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Keep the exe lean: exclude things we never use.
        "matplotlib",
        "numpy",
        "pandas",
        "scipy",
        "pytest",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="AgentEyes",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    # windowed: no console window for normal users (spec 3.4).
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    # icon=str(Path(project_root) / "assets" / "agent-eyes.ico"),  # add when an icon exists
)
