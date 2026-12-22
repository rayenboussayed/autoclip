"""The log pane and the bridge from Python logging into it.

Worker threads only ever emit a signal; the widget is touched by the GUI thread alone.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QPlainTextEdit, QWidget


class LogEmitter(QObject):
    """The thread bridge: emitted from any thread, delivered to the GUI thread by Qt."""

    line = Signal(str)


class QtLogHandler(logging.Handler):
    """Forward log records to a :class:`LogEmitter` (never touches a widget)."""

    def __init__(self, emitter: LogEmitter) -> None:
        super().__init__()
        self._emitter = emitter
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._emitter.line.emit(self.format(record))
        except Exception:  # a failing emitter must never take the worker down
            self.handleError(record)


class LogView(QPlainTextEdit):
    """A read-only, bounded log window (old lines are discarded, not accumulated)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setUndoRedoEnabled(False)
        # A multi-hour run must not grow the document without bound: Qt drops the oldest blocks.
        self.setMaximumBlockCount(5000)
        self.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))

    @Slot(str)
    def append_line(self, line: str) -> None:
        """Append one line, following the end only when the user is already at the end."""
        bar = self.verticalScrollBar()
        at_end = bar.value() == bar.maximum()
        self.appendPlainText(line)
        if at_end:
            bar.setValue(bar.maximum())
