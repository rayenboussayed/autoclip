"""The desktop app: a Qt window around the autoclip pipeline.

Start it with ``python -m autoclip.app`` (or ``python -m autoclip --gui``). The window shows every
option of the config file with an explanation, writes the config you build and runs the same
pipeline the command line runs.

PySide6 is imported lazily, so a machine without a graphical toolkit can still use the command
line and this package can still be imported.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .qt.main_window import MainWindow as MainWindow


def launch(config_path: Path | None = None) -> int:
    """Open the desktop app (returns the exit status of the app).

    A missing PySide6 is reported before the console is hidden: the error has to stay visible.
    """
    try:
        import PySide6  # noqa: F401
    except ImportError:
        print(
            "error: the desktop app needs PySide6 (pip install 'autoclip[gui]', or use the command line)",
            file=sys.stderr,
        )
        return 2

    from .console import hide_console

    hide_console()  # a frozen Windows launch owns a console it does not need (best effort)
    from .qt import launch as _launch

    return _launch(config_path)


def __getattr__(name: str) -> Any:
    """The window class, imported only when it is really needed."""
    if name == "MainWindow":
        from .qt.main_window import MainWindow

        return MainWindow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
