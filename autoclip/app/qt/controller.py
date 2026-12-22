"""The behaviour of the window, without widgets: values, config I/O and the pipeline run.

The controller owns every piece of state the user can change and exposes it through Qt signals
and slots only. The window connects to it; a future QML client can connect to the same object,
because nothing here imports a widget module.
"""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from ...core.config import JsonValue
from ...core.errors import ConfigError
from ...core.events import CancelToken
from ..session import (
    check_config,
    default_config_path,
    default_output_dir,
    default_values,
    read_config,
    run_pipeline,
    unflatten,
    write_config,
)


class AppController(QObject):
    """Every action of the window: load/save/reset the config and run/stop the pipeline."""

    #: One log line of the run (emitted from the worker thread too; Qt queues it for the GUI).
    line = Signal(str)
    #: The exit code of a finished run.
    finished = Signal(int)
    #: Whether a run is in progress (drives the Run/Stop buttons).
    runningChanged = Signal(bool)
    #: The text of the status bar.
    statusChanged = Signal(str)
    #: The values were replaced wholesale (startup load, file load, reset): the form reloads.
    configReplaced = Signal()
    #: The form is not a valid config; the window shows the message in a dialog.
    invalidConfig = Signal(str)
    #: The config file could not be written; the window shows the message in a dialog.
    writeFailed = Signal(str)

    def __init__(self, config_path: Path | None = None, output_dir: Path | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.config_path = Path(config_path) if config_path is not None else default_config_path()
        self.output_dir = default_output_dir() if output_dir is None else Path(output_dir)
        self.values: dict[str, JsonValue] = default_values()
        self._cancel: CancelToken | None = None
        self._cancelled = False
        # ``finished`` is emitted by the worker thread; this connection is therefore queued and
        # the slot below always runs on the GUI thread, where the state is reset.
        self.finished.connect(self._on_finished)

    # -- config file -------------------------------------------------------------------------

    def load_startup(self) -> None:
        """Load the config file, or keep the defaults in memory when there is none.

        A missing file is not an error: the defaults are the config until the user saves one
        (Save / Save as) or runs the pipeline, which writes the file first.
        """
        path = self.config_path
        if not path.is_file():
            self.statusChanged.emit("No config file - the defaults are loaded.")
            self.line.emit(f"No config file at {path}: the defaults are loaded in memory. Save config to create one.")
            return
        try:
            values = read_config(path)
            check_config(unflatten({**self.values, **values}))
        except (OSError, ValueError, ConfigError) as e:
            self.values = default_values()
            self.line.emit(f"error: {path} is not a valid config: {e}")
            self.line.emit("Reset to the defaults. Save config (or Run) to replace the file.")
            self.statusChanged.emit("The config file was not valid - reset to the defaults.")
            self.configReplaced.emit()
            return
        self.values.update(values)
        self.statusChanged.emit(f"Loaded {path.name}")
        self.configReplaced.emit()

    def read(self, path: Path) -> str | None:
        """Read a config file into the values; return an error message instead of raising."""
        try:
            values = read_config(path)
        except (OSError, ValueError, ConfigError) as e:
            return str(e)
        self.values.update(values)
        self.config_path = path
        self.statusChanged.emit(f"Loaded {path.name}")
        self.configReplaced.emit()
        return None

    def save(self, path: Path | None = None) -> str | None:
        """Write the values to ``path`` (the config path by default); return an error message or ``None``."""
        target = self.config_path if path is None else path
        try:
            write_config(target, self.config_data())
        except OSError as e:
            return str(e)
        self.config_path = target
        self.statusChanged.emit(f"Saved {target}")
        return None

    def config_data(self) -> dict[str, JsonValue]:
        """The current values as a nested config dict."""
        return unflatten(dict(self.values))

    def reset(self) -> None:
        """Put the defaults back into the values."""
        self.values = default_values()
        self.configReplaced.emit()
        self.statusChanged.emit("Reset to the defaults")

    def set_value(self, path: str, value: JsonValue) -> None:
        """Remember one changed value (the form reports every edit through this slot)."""
        self.values[path] = value

    # -- the pipeline ------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        """Is a run in progress?"""
        return self._cancel is not None

    def run(self) -> None:
        """Validate the values, write the config and start the pipeline in a worker thread."""
        if self._cancel is not None:
            return
        try:
            check_config(self.config_data())
        except ConfigError as e:
            self.line.emit(f"error: {e}")
            self.statusChanged.emit("The configuration is not valid - see the log.")
            self.invalidConfig.emit(str(e))
            return
        error = self.save()
        if error is not None:
            self.line.emit(f"error: cannot write {self.config_path}; the run was not started.")
            self.statusChanged.emit("The config file could not be written - the run was not started.")
            self.writeFailed.emit(error)
            return
        self._cancelled = False
        self._cancel = CancelToken()
        self.line.emit(f"$ autoclip {self.config_path}")
        threading.Thread(target=self._work, args=(self._cancel,), daemon=True).start()
        self.runningChanged.emit(True)
        self.statusChanged.emit("Running...")

    def stop(self) -> None:
        """Ask the running pipeline to stop (it ends at its next safe point)."""
        if self._cancel is None:
            return
        self._cancelled = True
        self.line.emit("stopping...")
        self._cancel.cancel()
        self.statusChanged.emit("Stopped.")

    def _work(self, cancel: CancelToken) -> None:
        """The worker thread: run the pipeline and always report its end."""
        code = 1
        try:
            code = run_pipeline(self.config_path, cancel=cancel, on_line=self.line.emit, output_dir=self.output_dir)
        except Exception as exc:  # isolation boundary: a broken run must never take the window down
            self.line.emit(f"error: {type(exc).__name__}: {exc}")
        finally:
            self.finished.emit(code)

    @Slot(int)
    def _on_finished(self, code: int) -> None:
        """Reset the run state and show the final status (the exit code of a cancelled run is ignored)."""
        self._cancel = None
        cancelled, self._cancelled = self._cancelled, False
        self.runningChanged.emit(False)
        if cancelled:
            self.statusChanged.emit("Stopped.")
        elif code == 0:
            self.statusChanged.emit("Finished.")
        else:
            self.statusChanged.emit(f"Finished with failures (exit {code}).")
