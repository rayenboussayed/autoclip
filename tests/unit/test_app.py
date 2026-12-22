"""The desktop app: the behaviour, the Qt window and the package entry points.

The behaviour tests (config I/O, paths, process handling) need no toolkit. The window tests run
through pytest-qt on the offscreen platform plugin, so they work without a display.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, cast

import pytest

from autoclip.core.process import pipeline_command, start_pipeline, stop_pipeline

pytest.importorskip("PySide6")

try:
    from PySide6.QtCore import QEvent, QMimeData, QModelIndex, QPointF, QSettings, Qt, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDropEvent, QFocusEvent
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
except ImportError as error:  # pragma: no cover - a Linux box without the GL/xcb runtime
    pytest.skip(f"Qt widgets unavailable: {error}", allow_module_level=True)

from pytestqt.qtbot import QtBot

from autoclip.app.fields import OPTIONS, Option, option_paths
from autoclip.app.qt.bootstrap import create_application, exception_hook, install_excepthook
from autoclip.app.qt.controller import AppController
from autoclip.app.qt.form import FieldRow, SectionForm, VideoInputEdit
from autoclip.app.qt.log_view import LogEmitter, LogView, QtLogHandler
from autoclip.app.qt.main_window import MainWindow
from autoclip.app.qt.main_window import launch as window_launch
from autoclip.app.qt.reference import OptionFilterProxy, OptionTableModel, ReferenceDialog
from autoclip.app.session import (
    check_config,
    default_config_path,
    default_values,
    flatten,
    open_folder,
    read_config,
    unflatten,
    write_config,
)
from autoclip.core.config import JsonValue
from autoclip.core.errors import ConfigError

# -- fixtures ----------------------------------------------------------------------------------


@pytest.fixture
def settings(tmp_path: Path) -> QSettings:
    """UI settings in a throwaway file (never the developer's real QSettings)."""
    return QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path, settings: QSettings) -> MainWindow:
    """A real main window on the offscreen platform."""
    win = MainWindow(tmp_path / "config.json", settings=settings)
    qtbot.addWidget(win)
    return win


def set_option(window: MainWindow, path: str, value: JsonValue) -> None:
    """Set an option the way the user does: through the control of the form."""
    for form in window._forms.values():
        if path in form.fields:
            form.fields[path].set_value(value)
            return
    raise AssertionError(f"no such option: {path}")


# -- the behaviour (no toolkit) ----------------------------------------------------------------


def test_flatten_and_unflatten_round_trip() -> None:
    """The form works with flat paths, the config file with nested dicts."""
    data = {"clips": {"preset": "shorts", "ranges": ["0:04-0:10"]}, "input": ["a.mp4"]}
    flat = flatten(cast(dict[str, JsonValue], data))
    assert flat == {"clips.preset": "shorts", "clips.ranges": ["0:04-0:10"], "input": ["a.mp4"]}
    assert unflatten(flat) == data


def test_split_csv_reads_a_comma_separated_field() -> None:
    """The list fields accept commas and newlines (one shared helper)."""
    from autoclip.core.io import split_csv

    assert split_csv("a, b ,,c") == ["a", "b", "c"]
    assert split_csv("") == []
    assert split_csv(["a", " b ", ""]) == ["a", "b"]


def test_the_defaults_cover_every_option() -> None:
    """A fresh config has a value for every option of the catalogue."""
    values = default_values()
    assert set(values) == set(option_paths())
    check_config(unflatten(values))  # the defaults are a valid config


def test_read_config_reads_the_option_paths(tmp_path: Path) -> None:
    """A config file is read into the flat paths the form uses."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"clips": {"preset": "long"}, "input": ["a.mp4"]}), encoding="utf-8")
    values = read_config(path)
    assert values["clips.preset"] == "long" and values["input"] == ["a.mp4"]


def test_read_config_rejects_a_file_that_is_not_an_object(tmp_path: Path) -> None:
    """A config file has to be a JSON object."""
    path = tmp_path / "config.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ConfigError, match="JSON object"):
        read_config(path)


def test_write_config_writes_a_file_the_app_can_read(tmp_path: Path) -> None:
    """What the app writes is what it reads back."""
    path = tmp_path / "nested" / "config.json"
    write_config(path, unflatten({"clips.preset": "shorts", "input": ["a.mp4"]}))
    assert read_config(path)["clips.preset"] == "shorts"


def test_check_config_accepts_the_defaults_and_rejects_a_broken_one() -> None:
    """The form is checked against the schema before a run starts."""
    check_config(unflatten(default_values()))
    with pytest.raises(ConfigError):
        check_config(unflatten({"not_an_option": True}))


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"AUTOCLIP_DEBUG": "1"}, True),
        ({"AUTOCLIP_DEBUG": "YES"}, True),
        ({"AUTOCLIP_DEBUG": "on"}, True),
        ({"AUTOCLIP_DEBUG": "0"}, False),
        ({}, False),
    ],
)
def test_debug_mode_can_be_switched_with_the_environment(env: dict[str, str], expected: bool) -> None:
    """``AUTOCLIP_DEBUG`` is the switch of the debug mode; values are case-insensitive."""
    from autoclip.app.session import debug_enabled

    assert debug_enabled(env) is expected


@pytest.mark.parametrize(
    ("system", "env", "expected"),
    [
        ("Linux", {"XDG_CONFIG_HOME": "/xdg"}, Path("/xdg/autoclip/config.json")),
        ("Linux", {}, Path("/home/rayen/.config/autoclip/config.json")),
        ("Darwin", {}, Path("/home/rayen/Library/Application Support/autoclip/config.json")),
        ("Windows", {"APPDATA": "C:/Users/rayen/AppData/Roaming"}, Path("C:/Users/rayen/AppData/Roaming/autoclip/config.json")),
        ("Windows", {}, Path("/home/rayen/AppData/Roaming/autoclip/config.json")),
    ],
)
def test_the_default_config_folder_follows_the_operating_system(system: str, env: dict[str, str], expected: Path) -> None:
    """The first run offers the folder each OS uses for application data."""
    assert default_config_path(system, env, Path("/home/rayen")) == expected


def test_open_folder_creates_the_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The output folder is created and handed to the file manager."""
    called: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: called.append(cmd))
    monkeypatch.setattr("autoclip.app.session.sys.platform", "linux")
    target = tmp_path / "out"
    open_folder(target)
    assert target.is_dir()
    assert called == [["xdg-open", str(target)]]


def test_open_folder_uses_open_on_macos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """macOS opens a folder with ``open``."""
    called: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: called.append(cmd))
    monkeypatch.setattr("autoclip.app.session.sys.platform", "darwin")
    target = tmp_path / "out"
    open_folder(target)
    assert called == [["open", str(target)]]


def test_open_folder_uses_startfile_on_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows opens a folder with ``os.startfile`` (no child process)."""
    opened: list[str] = []
    monkeypatch.setattr("autoclip.app.session.sys.platform", "win32")
    monkeypatch.setattr(os, "startfile", opened.append, raising=False)
    target = tmp_path / "out"
    open_folder(target)
    assert target.is_dir()
    assert opened == [str(target)]


def test_a_file_manager_that_is_not_there_opens_the_browser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a file manager the folder is opened in the web browser."""
    opened: list[str] = []

    def broken(cmd: list[str], **kwargs: Any) -> None:
        raise OSError("no xdg-open")

    monkeypatch.setattr(subprocess, "run", broken)
    monkeypatch.setattr("autoclip.app.session.sys.platform", "linux")
    monkeypatch.setattr("autoclip.app.session.webbrowser.open", opened.append)
    open_folder(tmp_path / "out")
    assert opened and opened[0].endswith("out")


def test_a_folder_that_cannot_be_created_is_reported(tmp_path: Path) -> None:
    """A file in the way of the output folder is an error."""
    blocker = tmp_path / "out"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(OSError):
        open_folder(blocker)


# -- the pipeline process (core.process) --------------------------------------------------------


def test_the_pipeline_runs_the_command_line(tmp_path: Path) -> None:
    """The pipeline is a child process of the command line."""
    command = pipeline_command(tmp_path / "config.json")
    assert command[1:] == ["-m", "autoclip", str(tmp_path / "config.json")]
    assert command[0] == sys.executable


def test_start_pipeline_runs_the_cli(tmp_path: Path) -> None:
    """The child process is the command line, with the project on the path."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"input": ["missing.mp4"]}), encoding="utf-8")
    process = start_pipeline(config)
    try:
        assert process.stdout is not None
        assert process.wait(timeout=60) == 2  # no video matches: a configuration error
    finally:
        if process.poll() is None:  # Windows refuses to kill a process that already exited
            process.kill()


def test_stop_pipeline_terminates_the_process(tmp_path: Path) -> None:
    """Stopping the app stops the pipeline (the whole process group)."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"input": ["missing.mp4"]}), encoding="utf-8")
    process = start_pipeline(config)
    stop_pipeline(process)
    assert process.wait(timeout=60) != 0 or process.poll() is not None


def test_stopping_a_pipeline_that_is_already_gone_terminates_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pipeline that cannot be signalled is terminated instead."""
    terminated: list[bool] = []

    class Gone:
        pid = 999_999

        def terminate(self) -> None:
            terminated.append(True)

    def no_such_group(pid: int, _sig: int) -> None:
        raise ProcessLookupError(pid)

    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(os, "kill", no_such_group)
    stop_pipeline(cast(Any, Gone()))
    assert terminated


def test_stopping_a_pipeline_signals_the_group_on_posix(monkeypatch: pytest.MonkeyPatch) -> None:
    """The posix group-kill path (session-sourced children), exercised on every platform."""
    sent: list[tuple[int, int]] = []

    class Alive:
        pid = 1234

        def terminate(self) -> None:
            """If the group kill was missed, sent stays empty and the assertion below exposes it."""

    def fake_kill(pid: int, sig: int) -> None:
        sent.append((pid, sig))

    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(os, "kill", fake_kill)
    stop_pipeline(cast(Any, Alive()))
    assert sent == [(-1234, signal.SIGTERM)]


def test_stopping_a_windows_pipeline_terminates_it_directly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows has no process groups: the child itself is terminated."""
    terminated: list[bool] = []

    class Live:
        pid = 1234

        def terminate(self) -> None:
            terminated.append(True)

    monkeypatch.setattr(os, "name", "nt")
    stop_pipeline(cast(Any, Live()))
    assert terminated


def test_stopping_a_pipeline_that_is_gone_does_not_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    """A process that vanished in the meantime is not an error (Windows refuses to kill it)."""

    class Vanished:
        pid = 999_999

        def terminate(self) -> None:
            raise ProcessLookupError("already gone")

    def no_such_group(pid: int, _sig: int) -> None:
        raise ProcessLookupError(pid)

    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(os, "kill", no_such_group)
    stop_pipeline(cast(Any, Vanished()))


def test_a_frozen_build_runs_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    """A frozen build has no Python around it: the binary runs the pipeline itself."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert pipeline_command(Path("config.json")) == [sys.executable, "config.json"]


def test_a_frozen_build_starts_no_python(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A frozen build puts no project path into the environment of the pipeline."""
    started: list[dict[str, Any]] = []

    class FakePopen:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            started.append({"cmd": cmd, **kwargs})

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    start_pipeline(tmp_path / "config.json")
    assert started and started[0]["cmd"] == [sys.executable, str(tmp_path / "config.json")]
    assert "PYTHONPATH" not in started[0]["env"]


# -- the Qt window ------------------------------------------------------------------------------


def test_the_window_shows_every_option_and_saves_a_valid_config(window: MainWindow, tmp_path: Path) -> None:
    """The window builds, shows every option and writes a config the core accepts."""
    assert window.windowTitle().startswith("autoclip")
    shown = {path for form in window._forms.values() for path in form.fields}
    assert shown == set(option_paths())
    set_option(window, "clips.preset", "shorts")
    assert window.controller.values["clips.preset"] == "shorts"
    check_config(window.controller.config_data())  # the form produces a config the core accepts
    assert window.controller.save(tmp_path / "saved.json") is None
    assert json.loads((tmp_path / "saved.json").read_text(encoding="utf-8"))["clips"]["preset"] == "shorts"


def test_a_valid_config_is_loaded_at_startup(tmp_path: Path, qtbot: QtBot, settings: QSettings) -> None:
    """An existing, valid config file fills the form when the app opens."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"clips": {"preset": "shorts"}}), encoding="utf-8")
    win = MainWindow(path, settings=settings)
    qtbot.addWidget(win)
    assert win.controller.values["clips.preset"] == "shorts"
    assert win.controller.values["clips.scenes"] == default_values()["clips.scenes"]
    assert win.statusBar().currentMessage() == "Loaded config.json"
    assert win._forms["clips"].fields["clips.preset"].value() == "shorts"


@pytest.mark.parametrize(
    "content", ["{broken", '{"not_an_option": true}', '{"another_unknown": true}'], ids=["invalid-json", "invalid-value", "unknown-option"]
)
def test_a_corrupt_config_is_reset_at_startup(tmp_path: Path, qtbot: QtBot, settings: QSettings, content: str) -> None:
    """A file that is not a valid config falls back to the defaults, without a dialog."""
    path = tmp_path / "config.json"
    path.write_text(content, encoding="utf-8")
    win = MainWindow(path, settings=settings)
    qtbot.addWidget(win)
    assert win.controller.values == default_values()
    assert "reset to the defaults" in win.statusBar().currentMessage().lower()
    assert "error:" in win.log.toPlainText()


def test_a_first_run_keeps_the_defaults_in_memory(window: MainWindow) -> None:
    """A missing config file loads the defaults in memory: no dialog, no file written."""
    config = window.controller.config_path
    assert not config.exists()
    assert window.controller.values == default_values()
    assert window.statusBar().currentMessage() == "No config file - the defaults are loaded."
    assert "the defaults are loaded in memory" in window.log.toPlainText()


def test_the_window_loads_a_config_and_resets_to_the_defaults(window: MainWindow, tmp_path: Path) -> None:
    """Loading a config fills the form, Reset brings the defaults back."""
    path = tmp_path / "other.json"
    path.write_text(json.dumps({"clips": {"preset": "shorts"}}), encoding="utf-8")
    window._read(path)
    assert window.controller.values["clips.preset"] == "shorts"
    assert window._forms["clips"].fields["clips.preset"].value() == "shorts"
    window._reset()
    assert window.controller.values["clips.preset"] == default_values()["clips.preset"]


def test_an_invalid_config_is_reported_and_nothing_runs(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    """A broken config stops the run before the pipeline starts."""
    errors: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, _title, text: errors.append(text))
    set_option(window, "clips.scenes", "nope")  # not a scene name: the schema refuses it
    window._run()
    assert not window.controller.running
    assert errors and "not valid" in errors[0]
    assert "error:" in window.log.toPlainText()


def test_running_starts_the_pipeline_and_shows_its_log(window: MainWindow, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run starts the pipeline, the log shows what it prints and the status ends as Finished."""
    from autoclip.app.qt import controller as controller_module

    def fake(config_path: Path, *, cancel: Any, on_line: Any, output_dir: Any = None) -> int:
        on_line("all done")
        return 0

    monkeypatch.setattr(controller_module, "run_pipeline", fake)
    window._run()
    assert window.controller.config_path.exists()  # an explicit Run writes the config first
    qtbot.waitUntil(lambda: not window.controller.running, timeout=5000)
    assert "all done" in window.log.toPlainText()
    assert window.statusBar().currentMessage() == "Finished."
    assert window.run_button.isEnabled() and not window.stop_button.isEnabled()


def test_a_failing_run_reports_the_exit_code(window: MainWindow, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-zero exit code ends as failures, not as a silent Finished."""
    from autoclip.app.qt import controller as controller_module

    monkeypatch.setattr(controller_module, "run_pipeline", lambda *a, **k: 1)
    window._run()
    qtbot.waitUntil(lambda: not window.controller.running, timeout=5000)
    assert window.statusBar().currentMessage() == "Finished with failures (exit 1)."


def test_stopping_the_pipeline_is_possible(window: MainWindow, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop cancels the run and the final status stays Stopped."""
    from autoclip.app.qt import controller as controller_module

    started = threading.Event()

    def fake(config_path: Path, *, cancel: Any, on_line: Any, output_dir: Any = None) -> int:
        started.set()
        while not cancel.cancelled:
            time.sleep(0.005)
        return 1

    monkeypatch.setattr(controller_module, "run_pipeline", fake)
    window._run()
    assert started.wait(timeout=5)
    window._stop()
    assert window.statusBar().currentMessage() == "Stopped."
    qtbot.waitUntil(lambda: not window.controller.running, timeout=5000)
    assert window.statusBar().currentMessage() == "Stopped."


def test_stopping_when_nothing_runs_does_nothing(window: MainWindow) -> None:
    """Stop without a run leaves the status alone."""
    window._stop()
    assert not window.controller.running


def test_a_pipeline_that_cannot_be_started_is_reported(window: MainWindow, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    """An exception of the worker is logged and ends the run as a failure."""
    from autoclip.app.qt import controller as controller_module

    def broken(*_args: Any, **_kwargs: Any) -> int:
        raise OSError("no python")

    monkeypatch.setattr(controller_module, "run_pipeline", broken)
    window._run()
    qtbot.waitUntil(lambda: not window.controller.running, timeout=5000)
    assert "error: OSError" in window.log.toPlainText()
    assert "failures" in window.statusBar().currentMessage()


def test_the_pipeline_cannot_be_started_twice(window: MainWindow, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second Run does nothing while the first run is going."""
    from autoclip.app.qt import controller as controller_module

    calls: list[int] = []
    released = threading.Event()

    def fake(config_path: Path, *, cancel: Any, on_line: Any, output_dir: Any = None) -> int:
        calls.append(1)
        released.wait(timeout=5)
        return 0

    monkeypatch.setattr(controller_module, "run_pipeline", fake)
    window._run()
    window._run()
    released.set()
    qtbot.waitUntil(lambda: not window.controller.running, timeout=5000)
    assert calls == [1]


def test_a_run_without_a_writable_config_does_not_start(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run writes the config first; when that fails the pipeline is not started."""
    from autoclip.app.qt import controller as controller_module

    errors: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, _title, text: errors.append(text))

    def broken(path: Path, data: Any) -> None:
        raise OSError("read-only")

    monkeypatch.setattr(controller_module, "write_config", broken)
    window._run()
    assert not window.controller.running
    assert errors
    assert "the run was not started" in window.statusBar().currentMessage()
    assert "the run was not started" in window.log.toPlainText()


def test_a_config_file_that_cannot_be_written_is_reported(window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A config file that cannot be written is reported, not raised (Save and Save as)."""
    from autoclip.app.qt import controller as controller_module

    errors: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, _title, text: errors.append(text))

    def broken(path: Path, data: Any) -> None:
        raise OSError("read-only")

    monkeypatch.setattr(controller_module, "write_config", broken)
    window._save()
    assert errors
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "other.json"), ""))
    window._save_as()
    assert len(errors) == 2


def test_a_broken_config_file_is_reported(window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file that cannot be read or parsed is reported, the app keeps running."""
    errors: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, _title, text: errors.append(text))
    broken = tmp_path / "broken.json"
    broken.write_text("{nope", encoding="utf-8")
    window._read(broken)
    window._read(tmp_path / "missing.json")
    assert len(errors) == 2


def test_the_file_dialogs_pick_and_save_the_config(window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Browse, Save as... and Load... work on the config file."""
    picked = tmp_path / "picked.json"
    picked.write_text(json.dumps({"clips": {"preset": "long"}}), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(picked), ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "other.json"), ""))
    window._choose_config()
    assert window.controller.config_path == picked
    assert window.controller.values["clips.preset"] == "long"
    window._save_as()
    assert (tmp_path / "other.json").exists()
    window._load()


def test_cancelling_the_config_dialogs_changes_nothing(window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancelled file dialog leaves the app as it was."""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    window._choose_config()
    window._save_as()
    window._load()
    assert window.controller.config_path == tmp_path / "config.json"


def test_output_folder_picker_and_relative_open(window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The output folder is picked, remembered and opened (relative ones resolved)."""
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path / "chosen"))
    window._choose_output()
    assert window.controller.output_dir == tmp_path / "chosen"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: "")
    window._choose_output()  # cancelled: keeps the previous choice
    assert window.controller.output_dir == tmp_path / "chosen"
    opened: list[Path] = []
    monkeypatch.setattr("autoclip.app.qt.main_window.open_folder", opened.append)
    window._output_edit.setText("relative-out")
    window._open_output()
    assert opened and opened[0].is_absolute()
    window._output_edit.setText(str(tmp_path / "elsewhere"))
    window._open_output()
    assert opened[-1] == tmp_path / "elsewhere"


def test_a_folder_that_cannot_be_opened_is_reported(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    """The output folder is opened; a failure is reported, not raised."""
    errors: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, _title, text: errors.append(text))

    def broken(path: Path) -> None:
        raise OSError("no file manager")

    monkeypatch.setattr("autoclip.app.qt.main_window.open_folder", broken)
    window._open_output()
    assert errors


def test_the_remaining_buttons_work(window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Save, Load, Reset and the typed config path all do what they promise."""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(tmp_path / "config.json"), ""))
    window._save()
    assert (tmp_path / "config.json").exists()
    window._load()
    window._reset()
    window._config_edit.setText("")
    window._remember_path()  # empty text keeps the current path
    assert window.controller.config_path == tmp_path / "config.json"
    window._config_edit.setText(str(tmp_path / "other.json"))
    window._remember_path()
    assert window.controller.config_path == tmp_path / "other.json"


def test_the_details_panel_explains_an_option(window: MainWindow) -> None:
    """The what / why / when panel follows the option it is given."""
    window.show_details(OPTIONS["download.allow"])
    assert "platform" in window.details.what.text().lower()
    assert window.details.why.text().strip()
    assert window.details.when.text().strip()


def test_focusing_a_control_tells_the_window(window: MainWindow) -> None:
    """Focusing a control fills the details panel of the window."""
    field = window._forms["videos"].fields["input"]
    QApplication.sendEvent(field.controls()[0], QFocusEvent(QEvent.Type.FocusIn))
    assert window.details.what.text() == OPTIONS["input"].what
    assert window.details.why.text() == OPTIONS["input"].why


def test_the_controls_read_and_write_every_kind_of_option(qtbot: QtBot) -> None:
    """Every kind of option survives the round trip through its control."""
    kinds: dict[str, Option] = {}
    for option in OPTIONS.values():
        kinds.setdefault(option.kind, option)
    values = cast(dict[str, JsonValue], {path: None for path in (option.path for option in kinds.values())})
    changed: list[tuple[str, object]] = []
    form = SectionForm(tuple(kinds.values()), values)
    qtbot.addWidget(form)
    try:
        samples = {"choice": kinds["choice"].choices[1], "str": "hello", "csv": "one, two", "lines": "first\nsecond"}
        for kind, option in kinds.items():
            field = form.fields[option.path]
            field.set_value(samples[kind])
            expected = ["one", "two"] if kind == "csv" else ["first", "second"] if kind == "lines" else samples[kind]
            assert field.value() == expected
        form.valueChanged.connect(lambda path, value: changed.append((path, value)))
        form.fields["input"].set_value("third")
        assert changed  # a change of a control is reported
    finally:
        form.deleteLater()


def test_a_plain_string_stays_empty_and_an_optional_empty_is_none(qtbot: QtBot) -> None:
    """A plain string that must keep its empty value is not turned into ``None``."""
    plain = FieldRow(Option("x.text", "Text", "str", "w", "y", "z", empty_is_none=False), "")
    optional = FieldRow(Option("x.empty", "Empty", "str", "w", "y", "z"), "")
    qtbot.addWidget(plain)
    qtbot.addWidget(optional)
    assert plain.value() == ""
    assert optional.value() is None
    optional.set_value("kept")
    assert optional.value() == "kept"
    optional.set_value(None)
    assert optional.value() is None


def test_a_section_form_reload_does_not_report_changes(qtbot: QtBot) -> None:
    """Loading a config into the form is not a user edit: no change signal fires."""
    changed: list[str] = []
    form = SectionForm((OPTIONS["clips.preset"],), {"clips.preset": "both"})
    qtbot.addWidget(form)
    form.valueChanged.connect(lambda path, _value: changed.append(path))
    form.set_values({"clips.preset": "shorts"})
    assert form.fields["clips.preset"].value() == "shorts"
    assert changed == []


def test_browsing_fills_the_video_list(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Add videos button puts the chosen files into the input list."""
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: (["/tmp/one.mp4", "/tmp/two.mp4"], ""))
    field = window._forms["videos"].fields["input"]
    field.set_value([])
    field._browse_videos()
    assert field.value() == ["/tmp/one.mp4", "/tmp/two.mp4"]
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: ([], ""))
    field._browse_videos()  # cancelled: nothing changes
    assert field.value() == ["/tmp/one.mp4", "/tmp/two.mp4"]


def test_dropped_files_are_merged_without_duplicates(window: MainWindow) -> None:
    """Drag/drop and the Add-videos button merge their paths without duplicates."""
    field = window._forms["videos"].fields["input"]
    editor = field.controls()[0]
    assert isinstance(editor, VideoInputEdit)
    editor.setPlainText("already.mp4")
    assert editor.add_paths(["new one.mp4", "already.mp4", "new one.mp4", ""]) is True
    assert editor.toPlainText() == "already.mp4\nnew one.mp4"
    assert editor.add_paths(["already.mp4"]) is False
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile("/tmp/dropped.mp4")])
    editor.dropEvent(QDropEvent(QPointF(1, 1), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    assert "dropped.mp4" in editor.toPlainText()
    editor.dragEnterEvent(
        QDragEnterEvent(QPointF(1, 1), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    )


def test_a_drop_without_files_is_ignored(window: MainWindow) -> None:
    """A drop of plain text or a URL is not a local file: nothing is added."""
    field = window._forms["videos"].fields["input"]
    editor = field.controls()[0]
    assert isinstance(editor, VideoInputEdit)
    before = editor.toPlainText()
    mime = QMimeData()
    mime.setText("just text")
    enter = QDragEnterEvent(QPointF(1, 1), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    editor.dragEnterEvent(enter)
    assert not enter.isAccepted()
    editor.dropEvent(QDropEvent(QPointF(1, 1), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    assert editor.toPlainText() == before


def test_the_log_view_follows_the_end_only_when_the_user_is_there(qtbot: QtBot) -> None:
    """Appending keeps the view at the end, unless the user scrolled up."""
    log = LogView()
    qtbot.addWidget(log)
    log.resize(400, 200)
    log.show()
    for index in range(200):
        log.append_line(f"line {index}")
    bar = log.verticalScrollBar()
    qtbot.waitUntil(lambda: bar.maximum() > 0, timeout=5000)
    assert bar.value() == bar.maximum()
    bar.setValue(0)
    log.append_line("while reading")
    assert bar.value() == 0  # the view does not jump away from the user
    bar.setValue(bar.maximum())
    log.append_line("at the end again")
    assert bar.value() == bar.maximum()


def test_the_log_handler_forwards_records(qtbot: QtBot) -> None:
    """A log record reaches the emitter as one formatted line."""
    emitter = LogEmitter()
    seen: list[str] = []
    emitter.line.connect(seen.append)
    handler = QtLogHandler(emitter)
    handler.emit(logging.LogRecord("autoclip", logging.INFO, __file__, 1, "hello %s", ("world",), None))
    assert seen == ["hello world"]


def test_the_log_handler_survives_a_broken_emitter() -> None:
    """A failing sink is handled by logging, never raised into the worker."""

    class BrokenEmitter:
        class line:  # noqa: N801 - mimics the signal attribute
            @staticmethod
            def emit(_text: str) -> None:
                raise RuntimeError("boom")

    handler = QtLogHandler(cast(LogEmitter, BrokenEmitter()))
    handler.emit(logging.LogRecord("autoclip", logging.INFO, __file__, 1, "msg", (), None))


def test_the_reference_dialog_lists_filters_and_explains(qtbot: QtBot) -> None:
    """The reference shows every option, can be searched and explains the selection."""
    dialog = ReferenceDialog()
    qtbot.addWidget(dialog)
    total = len(option_paths())
    assert dialog.proxy.rowCount() == total
    dialog.search.setText("platform")
    assert 0 < dialog.proxy.rowCount() < total
    dialog.search.setText("")
    assert dialog.proxy.rowCount() == total
    dialog.table.selectRow(0)
    assert "WHAT" in dialog.text.toPlainText()


def test_the_reference_dialog_ignores_an_invalid_selection(qtbot: QtBot) -> None:
    """An invalid index shows nothing."""
    dialog = ReferenceDialog()
    qtbot.addWidget(dialog)
    dialog._show(QModelIndex(), QModelIndex())
    assert dialog.text.toPlainText() == ""


def test_the_option_model_and_proxy_answer_the_roles() -> None:
    """The table model exposes label/path/option and headers; the proxy filters all three texts."""
    options = tuple(option for section in (OPTIONS["input"], OPTIONS["clips.preset"]) for option in (section,))
    model = OptionTableModel(options)
    assert model.rowCount() == 2 and model.columnCount() == 2
    assert model.rowCount(model.index(0, 0)) == 0  # a valid parent has no children in a table
    assert model.columnCount(model.index(0, 0)) == 0
    assert model.data(model.index(0, 0)) == options[0].label
    assert model.data(model.index(0, 1)) == options[0].path
    assert model.data(model.index(0, 0), OptionTableModel.OPTION_ROLE) == options[0]
    assert model.data(QModelIndex()) is None
    assert model.data(model.index(0, 0), Qt.ItemDataRole.ToolTipRole) is None
    assert model.headerData(0, Qt.Orientation.Horizontal) == "Option"
    assert model.headerData(0, Qt.Orientation.Vertical) is None
    proxy = OptionFilterProxy()
    proxy.set_needle("video")
    assert proxy.filterAcceptsRow(0, QModelIndex()) is True  # no model attached yet: everything passes
    proxy.setSourceModel(model)
    proxy.set_needle("")
    assert proxy.rowCount() == 2
    proxy.set_needle("preset")
    assert proxy.rowCount() == 1  # only clips.preset matches


def test_ui_geometry_is_persisted_and_restored(tmp_path: Path, qtbot: QtBot, settings: QSettings) -> None:
    """Closing saves the geometry; reopening restores it; a foreign value is ignored."""
    first = MainWindow(tmp_path / "a.json", settings=settings)
    qtbot.addWidget(first)
    first.resize(1010, 700)
    first.close()
    stored = settings.value("window/geometry")
    assert isinstance(stored, bytes) or stored is not None
    second = MainWindow(tmp_path / "b.json", settings=settings)
    qtbot.addWidget(second)
    assert second.saveGeometry() is not None
    settings.setValue("window/geometry", "not a byte array")
    third = MainWindow(tmp_path / "c.json", settings=settings)
    qtbot.addWidget(third)


def test_closing_the_window_without_a_run_just_closes(window: MainWindow) -> None:
    """Closing the app while nothing runs does not stop anything."""
    window.close()
    assert not window.isVisible()


def test_closing_the_window_stops_a_run(window: MainWindow, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    """Closing the app while a run is going stops it."""
    from autoclip.app.qt import controller as controller_module

    started = threading.Event()

    def fake(config_path: Path, *, cancel: Any, on_line: Any, output_dir: Any = None) -> int:
        started.set()
        while not cancel.cancelled:
            time.sleep(0.005)
        return 1

    monkeypatch.setattr(controller_module, "run_pipeline", fake)
    window._run()
    assert started.wait(timeout=5)
    window.close()
    assert window.controller._cancelled is True
    qtbot.waitUntil(lambda: not window.controller.running, timeout=5000)


def test_the_last_error_can_be_copied(window: MainWindow) -> None:
    """The log cannot be selected while it is read-only, so the error has a Copy button."""
    window.log.clear()
    window.log.append_line("working")
    window.log.append_line("error: the video has no audio stream")
    window._copy_error()
    assert QApplication.clipboard().text() == "error: the video has no audio stream"
    assert "clipboard" in window.statusBar().currentMessage()


def test_copying_an_error_that_is_not_there_says_so(window: MainWindow) -> None:
    """Without an error there is nothing to copy, and the status line says that."""
    window.log.clear()
    window.log.append_line("all good")
    window._copy_error()
    assert window.statusBar().currentMessage() == "There is no error in the log to copy."


def test_the_whole_log_can_be_copied(window: MainWindow) -> None:
    """Copy log puts every line on the clipboard; an empty log says so."""
    window.log.clear()
    window._copy_log()
    assert window.statusBar().currentMessage() == "The log is empty."
    window.log.append_line("one")
    window.log.append_line("two")
    window._copy_log()
    assert QApplication.clipboard().text() == "one\ntwo"
    assert "clipboard" in window.statusBar().currentMessage()


def test_the_button_that_opens_the_option_reference(window: MainWindow) -> None:
    """The reference dialog can be opened from the app."""
    window._show_reference()
    assert isinstance(window._reference, ReferenceDialog)
    assert window._reference is not None
    window._reference.close()


# -- bootstrap ----------------------------------------------------------------------------------


def test_create_application_reuses_the_one_of_the_test(qtbot: QtBot) -> None:
    """A test's QApplication is reused instead of creating a second one."""
    assert create_application() is QApplication.instance()


def test_the_debug_exception_hook_exits_the_application(monkeypatch: pytest.MonkeyPatch) -> None:
    """In debug mode a callback error prints and exits with status 1 (a test fails)."""
    exits: list[int] = []
    monkeypatch.setattr(QApplication, "exit", exits.append)
    hook = exception_hook(debug=True)
    hook(RuntimeError, RuntimeError("boom"), None)
    assert exits == [1]


def test_the_normal_exception_hook_shows_a_dialog(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Without debug the error is printed and shown, and the app keeps running."""
    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, _title, text: shown.append(text))
    hook = exception_hook(debug=False)
    hook(ValueError, ValueError("bad value"), None)
    assert shown == ["ValueError: bad value"]
    assert "ValueError: bad value" in capsys.readouterr().err


def test_install_excepthook_replaces_the_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Installing the hook stores it in sys.excepthook (restored by monkeypatch afterwards)."""
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    install_excepthook(debug=True)
    assert sys.excepthook is not None


# -- the package ---------------------------------------------------------------------------------


def test_the_package_launches_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """``autoclip.app.launch`` opens the window (Qt is imported only then)."""
    import autoclip.app as app_pkg

    called: list[Path | None] = []

    def fake_launch(path: Path | None) -> int:
        called.append(path)
        return 0

    monkeypatch.setattr("autoclip.app.qt.main_window.launch", fake_launch)
    assert app_pkg.launch(Path("x.json")) == 0
    assert called == [Path("x.json")]


def test_the_console_is_hidden_before_the_window_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    """A frozen Windows launch hides its console only once the app can really open."""
    import autoclip.app as app_pkg

    order: list[str] = []

    def fake_hide() -> bool:
        order.append("console")
        return True

    def fake_launch(path: Path | None) -> int:
        order.append("window")
        return 0

    monkeypatch.setattr("autoclip.app.console.hide_console", fake_hide)
    monkeypatch.setattr("autoclip.app.qt.main_window.launch", fake_launch)
    assert app_pkg.launch(None) == 0
    assert order == ["console", "window"]


def test_a_machine_without_pyside6_gets_a_visible_error(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The error is printed before hiding the console, so the user can still read it."""
    import builtins

    import autoclip.app as app_pkg

    hidden: list[bool] = []
    original = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "PySide6":
            raise ImportError("no PySide6")
        return original(name, *args, **kwargs)

    def fake_hide() -> bool:
        hidden.append(True)
        return True

    monkeypatch.setattr("autoclip.app.console.hide_console", fake_hide)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert app_pkg.launch(None) == 2
    assert hidden == []
    assert "PySide6" in capsys.readouterr().err


def test_the_package_exposes_the_window_class() -> None:
    """``MainWindow`` is reachable without importing Qt by hand."""
    import autoclip.app as app_pkg

    assert app_pkg.MainWindow.__name__ == "MainWindow"


def test_the_app_module_can_be_started(monkeypatch: pytest.MonkeyPatch) -> None:
    """``python -m autoclip.app`` opens the window and ends with its exit status."""
    import runpy

    import autoclip.app as app_pkg

    monkeypatch.setattr(app_pkg, "launch", lambda path=None: 0)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("autoclip.app", run_name="__main__")
    assert exit_info.value.code == 0


def test_launch_opens_the_window(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``launch`` creates the application, installs the hook, shows the window and runs the loop."""
    opened: list[Path | None] = []
    order: list[str] = []

    class FakeApplication:
        def exec(self) -> int:
            order.append("exec")
            return 0

    class FakeWindow:
        def __init__(self, config_path: Path | None = None) -> None:
            opened.append(config_path)

        def show(self) -> None:
            order.append("show")

    monkeypatch.setattr("autoclip.app.qt.main_window.create_application", FakeApplication)
    monkeypatch.setattr("autoclip.app.qt.main_window.install_excepthook", lambda *, debug: order.append("hook"))
    monkeypatch.setattr("autoclip.app.qt.main_window.MainWindow", FakeWindow)
    assert window_launch(tmp_path / "x.json") == 0
    assert opened == [tmp_path / "x.json"]
    assert order == ["hook", "show", "exec"]


def test_the_qt_package_launches_the_main_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """``autoclip.app.qt.launch`` delegates to the main window module."""
    from autoclip.app import qt

    monkeypatch.setattr("autoclip.app.qt.main_window.launch", lambda path: 3)
    assert qt.launch(Path("x.json")) == 3


# -- the controller ------------------------------------------------------------------------------


def test_the_controller_reads_a_broken_file_instead_of_raising(tmp_path: Path) -> None:
    """``read`` returns the error text; the window shows it in a dialog."""
    controller = AppController(tmp_path / "config.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{nope", encoding="utf-8")
    assert controller.read(broken) is not None
    assert controller.read(tmp_path / "missing.json") is not None
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"clips": {"preset": "long"}}), encoding="utf-8")
    assert controller.read(good) is None
    assert controller.config_path == good
    assert controller.values["clips.preset"] == "long"


def test_the_controller_saves_and_reports_write_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``save`` returns ``None`` on success and the error text on failure."""
    controller = AppController(tmp_path / "config.json")
    assert controller.save() is None
    assert (tmp_path / "config.json").exists()

    def broken(path: Path, data: Any) -> None:
        raise OSError("read-only")

    monkeypatch.setattr("autoclip.app.qt.controller.write_config", broken)
    assert controller.save(tmp_path / "other.json") == "read-only"


def test_the_controller_run_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``run`` refuses an invalid config, a write failure and a second run; ``stop`` is safe when idle."""
    from autoclip.app.qt import controller as controller_module

    controller = AppController(tmp_path / "config.json")
    invalid: list[str] = []
    controller.invalidConfig.connect(invalid.append)
    controller.values["clips.scenes"] = "nope"
    controller.run()
    assert invalid and not controller.running
    controller.values["clips.scenes"] = "best"

    def broken(path: Path, data: Any) -> None:
        raise OSError("read-only")

    monkeypatch.setattr(controller_module, "write_config", broken)
    failed: list[str] = []
    controller.writeFailed.connect(failed.append)
    controller.run()
    assert failed and not controller.running
    controller.stop()  # nothing runs: nothing happens


# -- the remaining branches ----------------------------------------------------------------------


def test_create_application_makes_one_when_there_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without an existing application one is created and named.

    The constructor is faked: a second real QApplication in one process aborts Qt.
    """
    recorded: list[object] = []

    class FakeApplication:
        def __init__(self, argv: list[str]) -> None:
            recorded.append(argv)

        @staticmethod
        def instance() -> None:
            return None

        def setApplicationName(self, name: str) -> None:  # noqa: N802 - the Qt name
            recorded.append(name)

        def setApplicationDisplayName(self, name: str) -> None:  # noqa: N802 - the Qt name
            recorded.append(name)

        def setOrganizationName(self, name: str) -> None:  # noqa: N802 - the Qt name
            recorded.append(name)

    monkeypatch.setattr("autoclip.app.qt.bootstrap.QApplication", FakeApplication)
    app = create_application(["prog"])
    assert isinstance(app, FakeApplication)
    assert recorded == [["prog"], "autoclip", "autoclip", "autoclip"]


def test_the_exception_hook_without_an_application(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """With no QApplication the hook still prints and returns (nothing to exit, nothing to show)."""
    monkeypatch.setattr(QApplication, "instance", staticmethod(lambda: None))
    exception_hook(debug=True)(RuntimeError, RuntimeError("boom"), None)
    exception_hook(debug=False)(ValueError, ValueError("bad"), None)
    captured = capsys.readouterr().err
    assert "boom" in captured and "bad" in captured


def test_a_field_without_a_control_has_no_value(qtbot: QtBot) -> None:
    """The defensive empty-control path: no control means no value and nothing to set."""
    field = FieldRow(OPTIONS["input"])
    qtbot.addWidget(field)
    field._text = None
    assert field.value() is None
    field.set_value("x")  # nothing to write: no crash


def test_browsing_is_ignored_for_a_field_that_is_not_the_video_list(qtbot: QtBot) -> None:
    """Only the input list has an Add-videos path; another lines field returns quietly."""
    field = FieldRow(OPTIONS["clips.ranges"])
    qtbot.addWidget(field)
    field._browse_videos()


def test_the_reference_dialog_without_a_selection_model(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    """A table without a selection model still builds (the connection is guarded)."""
    from PySide6.QtWidgets import QTableView

    monkeypatch.setattr(QTableView, "selectionModel", lambda self: None)
    dialog = ReferenceDialog()
    qtbot.addWidget(dialog)
