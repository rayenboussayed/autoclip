"""The Qt desktop window (PySide6 + Qt Widgets).

``launch`` is the only public entry point: it creates the QApplication, opens the window and
runs the event loop. Qt is imported inside the function, so importing this package (or
``autoclip.app``) never loads the toolkit unless the window is really opened.
"""

from __future__ import annotations

from pathlib import Path


def launch(config_path: Path | None = None) -> int:
    """Open the desktop app and return its exit status."""
    from .main_window import launch as _launch

    return _launch(config_path)


__all__ = ["launch"]
