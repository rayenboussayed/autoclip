"""The main window: header, generated form, details panel, log and the run actions.

The window draws and wires; every action it triggers lives in :mod:`autoclip.app.qt.controller`
(and the toolkit-free behaviour in :mod:`autoclip.app.session`). The pipeline runs in a worker
thread, so the window stays responsive and can stop it at any time.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QByteArray, QSettings, Qt, Slot
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..fields import SECTIONS, Option
from ..session import debug_enabled, default_output_dir, open_folder
from .bootstrap import create_application, install_excepthook
from .controller import AppController
from .form import SectionForm
from .log_view import LogView
from .reference import ReferenceDialog


class DetailsPanel(QGroupBox):
    """The what / why / when explanation of the option in focus."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("What this option does", parent)
        layout = QVBoxLayout(self)
        self.what = QLabel("Click an option to read what it does.")
        self.why = QLabel("")
        self.when = QLabel("")
        for heading, label in (("What", self.what), ("Why", self.why), ("When", self.when)):
            label.setWordWrap(True)
            row = QHBoxLayout()
            title = QLabel(heading)
            title.setMinimumWidth(48)
            title.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
            row.addWidget(title)
            row.addWidget(label, 1)
            layout.addLayout(row)

    def show_option(self, option: Option) -> None:
        """Show the full explanation of ``option``."""
        self.what.setText(option.what)
        self.why.setText(option.why)
        self.when.setText(option.when)


class MainWindow(QMainWindow):
    """The application window."""

    def __init__(self, config_path: Path | None = None, *, settings: QSettings | None = None) -> None:
        super().__init__()
        self.setWindowTitle("autoclip - cut long videos into clips")
        self.resize(1060, 760)
        self.setMinimumSize(900, 620)
        self.controller = AppController(config_path, parent=self)
        # UI state only (geometry); the pipeline config stays the explicit JSON file.
        self._settings = settings if settings is not None else QSettings()
        self._forms: dict[str, SectionForm] = {}
        self._reference: ReferenceDialog | None = None
        self._build()
        self._connect()
        self._restore_state()
        self.controller.load_startup()
        self._load_into_form()

    # -- construction ------------------------------------------------------------------------

    def _build(self) -> None:
        """The header, the path rows, the panes and the actions."""
        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.addLayout(self._header())
        layout.addLayout(self._path_rows())
        layout.addWidget(self._splitter(), 1)
        layout.addLayout(self._footer())
        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar(self))
        self._set_status("Ready.")

    def _header(self) -> QHBoxLayout:
        """The title, the tagline and the shortcut to the output folder."""
        row = QHBoxLayout()
        title = QLabel("autoclip")
        font = title.font()
        font.setPointSize(13)
        font.setBold(True)
        title.setFont(font)
        row.addWidget(title)
        row.addWidget(QLabel("cut long videos into the best short and long clips"))
        row.addStretch(1)
        open_button = QPushButton("Open output folder")
        open_button.clicked.connect(self._open_output)
        row.addWidget(open_button)
        return row

    def _path_rows(self) -> QVBoxLayout:
        """The config file and the output folder (the output folder is never a config key)."""
        column = QVBoxLayout()
        self._config_edit = QLineEdit(str(self.controller.config_path))
        self._config_edit.editingFinished.connect(self._remember_path)
        column.addLayout(self._labelled("Config file", self._config_edit, self._choose_config))
        self._output_edit = QLineEdit(str(self.controller.output_dir))
        self._output_edit.editingFinished.connect(self._remember_output)
        column.addLayout(self._labelled("Output folder", self._output_edit, self._choose_output))
        return column

    @staticmethod
    def _labelled(text: str, edit: QLineEdit, browse: Callable[[], None]) -> QHBoxLayout:
        """A label, an entry and its Browse button."""
        row = QHBoxLayout()
        label = QLabel(text)
        label.setMinimumWidth(90)
        row.addWidget(label)
        row.addWidget(edit, 1)
        button = QPushButton("Browse...")
        button.clicked.connect(browse)
        row.addWidget(button)
        return row

    def _splitter(self) -> QSplitter:
        """The three vertical panes: form tabs, details, log."""
        self.tabs = QTabWidget()
        for section in SECTIONS:
            form = SectionForm(section.options, self.controller.values)
            self._forms[section.key] = form
            self.tabs.addTab(form, section.title)
        self.details = DetailsPanel()
        self.log = LogView()
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.tabs)
        splitter.addWidget(self.details)
        splitter.addWidget(self.log)
        # No pane can be squeezed away; the weights keep the form dominant, the log usable.
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 0)
        splitter.setStretchFactor(2, 1)
        splitter.setSizes([420, 140, 200])
        # Native equivalent of the old sash clamp: every pane keeps a usable minimum height and
        # none can be collapsed away, whatever the user drags or the window size.
        self.tabs.setMinimumHeight(160)
        self.details.setMinimumHeight(90)
        self.log.setMinimumHeight(90)
        self.splitter = splitter
        return splitter

    def _footer(self) -> QVBoxLayout:
        """The two action rows: log actions, then run/save actions."""
        column = QVBoxLayout()
        top = QHBoxLayout()
        top.addStretch(1)
        copy_log = QPushButton("Copy log")
        copy_log.clicked.connect(self._copy_log)
        top.addWidget(copy_log)
        copy_error = QPushButton("Copy error")
        copy_error.clicked.connect(self._copy_error)
        top.addWidget(copy_error)
        column.addLayout(top)
        actions = QHBoxLayout()
        self.run_button = QPushButton("Run")
        self.run_button.clicked.connect(self._run)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self._stop)
        actions.addWidget(self.run_button)
        actions.addWidget(self.stop_button)
        for text, action in (
            ("Save config", self._save),
            ("Save as...", self._save_as),
            ("Load config...", self._load),
            ("Reset", self._reset),
            ("All options...", self._show_reference),
        ):
            button = QPushButton(text)
            button.clicked.connect(action)
            actions.addWidget(button)
        actions.addStretch(1)
        column.addLayout(actions)
        return column

    def _connect(self) -> None:
        """Wire the controller to the widgets (and the widgets back to the controller)."""
        controller = self.controller
        controller.line.connect(self.log.append_line)
        controller.runningChanged.connect(self._on_running)
        controller.statusChanged.connect(self._set_status)
        controller.configReplaced.connect(self._load_into_form)
        controller.invalidConfig.connect(self._invalid_config)
        controller.writeFailed.connect(self._write_failed)
        for form in self._forms.values():
            form.valueChanged.connect(controller.set_value)
            form.optionFocused.connect(self.show_details)

    # -- state -------------------------------------------------------------------------------

    def _restore_state(self) -> None:
        """Restore the window geometry of the last session (nothing else is persisted)."""
        geometry = self._settings.value("window/geometry")
        if isinstance(geometry, QByteArray):
            self.restoreGeometry(geometry)

    def _load_into_form(self) -> None:
        """Put the controller values into the controls."""
        for form in self._forms.values():
            form.set_values(self.controller.values)

    def _remember_path(self) -> None:
        """Keep the config file the user typed."""
        text = self._config_edit.text().strip()
        if text:
            self.controller.config_path = Path(text).expanduser()

    def _remember_output(self) -> None:
        """Keep the output folder the entry shows (an empty entry means the platform default)."""
        text = self._output_edit.text().strip()
        self.controller.output_dir = Path(text).expanduser() if text else default_output_dir()

    # -- actions -----------------------------------------------------------------------------

    def _run(self) -> None:
        """Validate the form, write the config and start the pipeline."""
        self._remember_path()
        self._remember_output()
        self.controller.run()

    def _stop(self) -> None:
        """Stop the running pipeline."""
        self.controller.stop()

    def _save(self) -> None:
        """Save the config file (the path row follows the file that was written)."""
        error = self.controller.save()
        if error is not None:
            QMessageBox.critical(self, "autoclip", f"Cannot write the config file:\n{error}")
            return
        self._config_edit.setText(str(self.controller.config_path))

    def _save_as(self) -> None:
        """Save the config file under a new name."""
        picked, _filter = QFileDialog.getSaveFileName(
            self, "Save the config file", str(self.controller.config_path.parent), "JSON config (*.json)"
        )
        if not picked:
            return
        error = self.controller.save(Path(picked))
        if error is not None:
            QMessageBox.critical(self, "autoclip", f"Cannot write the config file:\n{error}")
            return
        self._config_edit.setText(picked)

    def _load(self) -> None:
        """Load a config file chosen by the user."""
        picked, _filter = QFileDialog.getOpenFileName(
            self, "Load a config file", str(self.controller.config_path.parent), "JSON config (*.json);;All files (*)"
        )
        if picked:
            self._read(Path(picked))

    def _choose_config(self) -> None:
        """Pick the config file."""
        picked, _filter = QFileDialog.getOpenFileName(
            self, "Choose a config file", str(self.controller.config_path.parent), "JSON config (*.json);;All files (*)"
        )
        if picked:
            self._read(Path(picked))

    def _read(self, path: Path) -> None:
        """Read a config file into the form, reporting a broken one."""
        error = self.controller.read(path)
        if error is not None:
            QMessageBox.critical(self, "autoclip", f"Cannot read the config file:\n{error}")
            return
        self._config_edit.setText(str(path))

    def _choose_output(self) -> None:
        """Pick the output folder (it never becomes a config-file key)."""
        picked = QFileDialog.getExistingDirectory(self, "Choose the output folder", str(self.controller.output_dir))
        if picked:
            self.controller.output_dir = Path(picked)
            self._output_edit.setText(picked)

    def _reset(self) -> None:
        """Put the defaults back into the form."""
        self.controller.reset()

    def _open_output(self) -> None:
        """Open the output folder in the file manager."""
        self._remember_output()
        target = self.controller.output_dir
        if not target.is_absolute():
            # The engine resolves a relative output_dir against the working directory, so the
            # folder opened here is exactly the one a run would write to.
            target = (Path.cwd() / target).resolve()
        try:
            open_folder(target)
        except OSError as e:
            QMessageBox.critical(self, "autoclip", f"Cannot open the output folder:\n{e}")

    def _show_reference(self) -> None:
        """Open the searchable list of every option and its explanation."""
        self._reference = ReferenceDialog(self)
        self._reference.show()

    # -- log and status ----------------------------------------------------------------------

    def _set_status(self, text: str) -> None:
        """Show a message in the status bar."""
        self.statusBar().showMessage(text)

    @Slot(bool)
    def _on_running(self, running: bool) -> None:
        """A run started or ended: the buttons follow."""
        self.run_button.setEnabled(not running)
        self.stop_button.setEnabled(running)

    @Slot(str)
    def _invalid_config(self, message: str) -> None:
        """The form is not a valid config."""
        QMessageBox.critical(self, "autoclip", f"The configuration is not valid:\n\n{message}")

    @Slot(str)
    def _write_failed(self, message: str) -> None:
        """The config file could not be written, so the run did not start."""
        QMessageBox.critical(self, "autoclip", f"Cannot write the config file:\n{message}")

    def _copy(self, text: str, message: str) -> None:
        """Put ``text`` on the clipboard and say so."""
        QApplication.clipboard().setText(text)
        self._set_status(message)

    def _copy_log(self) -> None:
        """Put the whole log on the clipboard."""
        text = self.log.toPlainText()
        if not text.strip():
            self._set_status("The log is empty.")
            return
        self._copy(text, "Copied the log to the clipboard.")

    def _copy_error(self) -> None:
        """Put the last error line on the clipboard (a read-only log cannot be selected)."""
        errors = [line for line in self.log.toPlainText().splitlines() if line.strip() and "error" in line.lower()]
        if not errors:
            self._set_status("There is no error in the log to copy.")
            return
        self._copy(errors[-1], "Copied the error to the clipboard.")

    def show_details(self, option: Option) -> None:
        """Show the full explanation of an option."""
        self.details.show_option(option)

    # -- lifecycle ---------------------------------------------------------------------------

    def closeEvent(self, event: QCloseEvent) -> None:
        """Stop a running pipeline, remember the geometry and close."""
        if self.controller.running:
            self.controller.stop()
        self._settings.setValue("window/geometry", self.saveGeometry())
        super().closeEvent(event)


def launch(config_path: Path | None = None) -> int:
    """Open the desktop app and return its exit status."""
    app = create_application()
    install_excepthook(debug=debug_enabled())
    window = MainWindow(config_path)
    window.show()
    return app.exec()


__all__ = ["DetailsPanel", "MainWindow", "launch"]
