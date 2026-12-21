"""Launcher for the DSPM Claude Code hook (works without installing the package).

    python scripts/claude_hook.py settings     # the hooks block for settings.json
    python scripts/claude_hook.py report       # how the memory is doing for this folder
    python scripts/claude_hook.py show "query" # what would be injected

See dspm/claude_hook.py for the events and settings.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dspm.claude_hook import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
