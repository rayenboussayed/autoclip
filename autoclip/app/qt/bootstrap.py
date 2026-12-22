"""Creating the QApplication and routing the errors of UI callbacks.

One place creates the application (reusing the one a test already made) and one place installs
``sys.excepthook``, so every window behaves the same way when a callback raises.
"""

from __future__ import annotations

import sys
import traceback
from collections.abc import Callable
from types import TracebackType

from PySide6.QtWidgets import QApplication, QMessageBox

#: The signature of ``sys.excepthook``.
ExceptionHook = Callable[[type[BaseException], BaseException, TracebackType | None], None]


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


def exception_hook(*, debug: bool) -> ExceptionHook:
    """The ``sys.excepthook`` of the app, as a factory so it can be tested without installing it.

    In debug mode (``AUTOCLIP_DEBUG=1``) the traceback is printed and the application exits with
    status 1, so a test that triggered the callback fails instead of passing silently. Otherwise
    the error is printed and shown in a dialog, and the window keeps running.
    """

    def hook(exc_type: type[BaseException], exc: BaseException, tb: TracebackType | None) -> None:
        traceback.print_exception(exc_type, exc, tb)
        app = QApplication.instance()
        if debug:
            if isinstance(app, QApplication):
                app.exit(1)
            return
        if isinstance(app, QApplication):
            QMessageBox.critical(None, "autoclip", f"{exc_type.__name__}: {exc}")

    return hook


def install_excepthook(*, debug: bool) -> None:
    """Install :func:`exception_hook` as the process-wide ``sys.excepthook``."""
    sys.excepthook = exception_hook(debug=debug)
