"""The generated form: one row per option, with the control that fits its kind.

The form is generated from :mod:`autoclip.app.fields`, so the app and the config file can never
drift apart. Every row shows a one-line summary under the control; the full explanation
(what / why / when) appears in the details panel of the window when the option is focused.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QPalette
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...core.config import JsonValue
from ...core.io import split_csv
from ..fields import Option

__all__ = ["FieldRow", "SectionForm", "VideoInputEdit"]


class VideoInputEdit(QPlainTextEdit):
    """The multi-line input list; it also accepts video files dropped from the file manager."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setTabChangesFocus(True)  # Tab moves to the next option; the log keeps Tab as text
        self.setPlaceholderText("one path, glob or URL per line")

    def add_paths(self, paths: list[str]) -> bool:
        """Merge paths into the list without duplicates; return whether anything was added."""
        current = [line.strip() for line in self.toPlainText().splitlines() if line.strip()]
        merged = list(current)
        for path in paths:
            if path and path not in merged:
                merged.append(path)
        if merged == current:
            return False
        self.setPlainText("\n".join(merged))
        return True

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths and self.add_paths(paths):
            self.setFocus()
            event.acceptProposedAction()


class FieldRow(QWidget):
    """One option: its label, its control, its help line and the value behind them."""

    #: The option path and its new value (always a JSON value).
    valueChanged = Signal(str, object)
    #: The option the user is looking at (the details panel follows it).
    focused = Signal(object)

    def __init__(self, option: Option, value: JsonValue = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.option = option
        self._line: QLineEdit | None = None
        self._combo: QComboBox | None = None
        self._text: QPlainTextEdit | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        label = QLabel(option.label)
        label.setMinimumWidth(180)
        label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        row.addWidget(label)
        self._build_control(row)
        layout.addLayout(row)
        help_label = QLabel(option.what)
        help_label.setWordWrap(True)
        help_label.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        layout.addWidget(help_label)
        self.set_value(value)
        # Every control reports focus so the window can explain the option being looked at.
        for control in self.controls():
            control.installEventFilter(self)

    def controls(self) -> tuple[QWidget, ...]:
        """The widgets that can take focus (one of them is the control)."""
        return tuple(widget for widget in (self._line, self._combo, self._text) if widget is not None)

    def _build_control(self, row: QHBoxLayout) -> None:
        """Put the widget that fits the kind of the option into ``row``."""
        option = self.option
        if option.kind == "choice":
            combo = QComboBox()
            combo.addItems(list(option.choices))
            combo.setEditable(False)
            combo.currentTextChanged.connect(self._report)
            self._combo = combo
            row.addWidget(combo, 1)
        elif option.kind == "lines":
            text = VideoInputEdit() if option.path == "input" else QPlainTextEdit()
            text.setTabChangesFocus(True)
            text.setFixedHeight(72)
            text.textChanged.connect(self._report)
            self._text = text
            row.addWidget(text, 1)
            if isinstance(text, VideoInputEdit):
                add = QPushButton("Add videos...")
                add.clicked.connect(self._browse_videos)
                row.addWidget(add)
        else:
            line = QLineEdit()
            line.setPlaceholderText(option.placeholder)
            line.textChanged.connect(self._report)
            self._line = line
            row.addWidget(line, 1)

    def _report(self, *_args: object) -> None:
        """Announce the new value of the control."""
        self.valueChanged.emit(self.option.path, self.value())

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Report focus (the window then explains the option in the details panel)."""
        if event.type() == QEvent.Type.FocusIn:
            self.focused.emit(self.option)
        return super().eventFilter(watched, event)

    def value(self) -> JsonValue:
        """The current value of the control, in the type the config expects."""
        kind = self.option.kind
        if kind == "csv" and self._line is not None:
            text = self._line.text()
            tokens: list[JsonValue] = [token for token in split_csv(text)]
            return tokens if self.option.csv_is_list or "," in text else text.strip()
        if kind == "lines" and self._text is not None:
            lines: list[JsonValue] = [line.strip() for line in self._text.toPlainText().splitlines() if line.strip()]
            return lines
        if self._combo is not None:
            return self._combo.currentText()
        if self._line is not None:
            text = self._line.text().strip()
            if not text:
                return None if self.option.empty_is_none else ""
            return text
        return None

    def set_value(self, value: JsonValue) -> None:
        """Put a value into the control (the form is reloaded from a config this way)."""
        if self._text is not None:
            if isinstance(value, str):
                self._text.setPlainText(value)
            elif isinstance(value, list):
                self._text.setPlainText("\n".join(str(item) for item in value))
            else:
                self._text.setPlainText("")
            return
        if self._combo is not None:
            self._combo.setCurrentText("" if value is None else str(value))
            return
        if self._line is not None:
            if self.option.kind == "csv":
                if isinstance(value, str):
                    self._line.setText(value)
                elif isinstance(value, list):
                    self._line.setText(", ".join(str(item) for item in value))
                else:
                    self._line.setText("")
            else:
                self._line.setText("" if value is None else str(value))

    def _browse_videos(self) -> None:
        """Add video files to the input list (the drop path does the same with dragged files)."""
        if not isinstance(self._text, VideoInputEdit):
            return
        picked, _filter = QFileDialog.getOpenFileNames(
            self,
            "Choose the videos to process",
            "",
            "Video files (*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;All files (*)",
        )
        self._text.add_paths([str(path) for path in picked])


class SectionForm(QWidget):
    """One tab of the window: a row per option of a section."""

    valueChanged = Signal(str, object)
    optionFocused = Signal(object)

    def __init__(self, options: tuple[Option, ...], values: dict[str, JsonValue], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.fields: dict[str, FieldRow] = {}
        layout = QFormLayout(self)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for option in options:
            field = FieldRow(option, values.get(option.path))
            field.valueChanged.connect(self.valueChanged)
            field.focused.connect(self.optionFocused)
            self.fields[option.path] = field
            layout.addRow(field)

    def set_values(self, values: dict[str, JsonValue]) -> None:
        """Reload every control from ``values`` (blocking the change signals of each row)."""
        for path, field in self.fields.items():
            blocked = field.blockSignals(True)
            try:
                field.set_value(values.get(path))
            finally:
                field.blockSignals(blocked)
