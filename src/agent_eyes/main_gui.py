"""PyInstaller entry point for the Agent Eyes GUI executable (AgentEyes.exe).

This is a tiny, dependency-light launcher. It exists so the .exe has a clean
top-level script to bundle (separate from the package's CLI `__main__`), and so
that windowed mode (no console) works correctly.

When the user double-clicks AgentEyes.exe, this runs and opens the GUI
configuration center. The gateway itself is started/stopped from inside the GUI.
"""

import sys


def main() -> int:
    # Make sure the bundled package is importable under PyInstaller's frozen layout.
    if "" not in sys.path:
        sys.path.insert(0, "")
    from agent_eyes.gui.app import launch

    launch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
