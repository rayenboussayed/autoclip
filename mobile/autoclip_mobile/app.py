"""Starting the mobile application.

Deliberately tiny and self-contained: the mobile bundle must not contain ``autoclip.app`` (the
desktop package imports the engine through :mod:`autoclip.app.session`), so the few lines that
create the ``QApplication`` are repeated here rather than shared across the deployment boundary.
"""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from autoclip_mobile.window import MobileWindow


def create_application(argv: list[str] | None = None) -> QApplication:
    """The one QApplication of the process (reused when a test already created one)."""
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    app = QApplication(argv if argv is not None else sys.argv[:1])
    app.setApplicationName("autoclip")
    app.setApplicationDisplayName("autoclip")
    app.setOrganizationName("autoclip")
    return app


def main(argv: list[str] | None = None) -> int:
    """Open the window and run the event loop; returns the exit status."""
    app = create_application(argv)
    window = MobileWindow()
    window.show()
    return app.exec()
