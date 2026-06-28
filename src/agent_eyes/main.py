"""Top-level entry convenience: `python -m agent_eyes`."""

from .cli.commands import main

if __name__ == "__main__":
    raise SystemExit(main())
