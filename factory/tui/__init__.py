"""VoxStack service console (curses TUI).

Run it with ``python -m factory.tui`` (or ``python -m factory tui``) from
an interactive terminal. See :mod:`factory.tui.app` for the key map.
"""

from .app import Tui, main

__all__ = ["Tui", "main"]
