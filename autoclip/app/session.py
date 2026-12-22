"""The behaviour of the desktop app, without any widgets.

The window draws the form and collects the values; everything that can be tested without a
display lives here: reading and writing the config file, validating it, running the pipeline
and opening the output folder. Nothing in this module imports a GUI toolkit, so the Qt window
(``autoclip.app.qt``) and a future mobile client share exactly this behaviour.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import platform
import subprocess
import sys
import webbrowser
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import cast

from ..core.config import Config, FileConfig, JsonValue, RuntimeOverrides, is_url, load_config, parse
from ..core.config import default_output_dir as platform_output_dir
from ..core.errors import AutoclipError, ConfigError
from ..core.events import Cancelled, CancelToken, Reporter
from ..core.log import LOG, default_level, default_log_file, health_check, setup_logging, system_profile
from ..core.resources import MB, RESOURCES

# -- config file -----------------------------------------------------------------------------


def flatten(data: dict[str, JsonValue], prefix: str = "") -> dict[str, JsonValue]:
    """A nested config dict as ``{"clips.short.count": 5, ...}`` (lists stay lists).

    Every nested dictionary is expanded into its option paths.
    """
    flat: dict[str, JsonValue] = {}
    for key, value in data.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{path}."))
        else:
            flat[path] = value
    return flat


def unflatten(values: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """``{"clips.short.count": 5}`` back into a nested config dict."""
    out: dict[str, JsonValue] = {}
    for path, value in values.items():
        parts = path.split(".")
        node = out
        for part in parts[:-1]:
            node = cast(dict[str, JsonValue], node.setdefault(part, {}))
        node[parts[-1]] = value
    return out


def default_values() -> dict[str, JsonValue]:
    """The values of a fresh config file (every option with its default)."""
    return flatten(asdict(FileConfig()))


def default_output_dir() -> Path:
    """The output folder of a run when the user has not chosen one."""
    return Path(platform_output_dir())


def default_config_path(
    system: str | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    """The config file the desktop app offers on its first run.

    The folder follows the convention of the operating system: ``XDG_CONFIG_HOME`` (or
    ``~/.config``) on Linux, ``Application Support`` on macOS and ``%APPDATA%`` on Windows.

    Args:
        system: the value of ``platform.system()`` (injected by the tests).
        env: the environment to read (defaults to ``os.environ``).
        home: the home folder (defaults to ``Path.home()``).
    """
    system = platform.system() if system is None else system
    env = os.environ if env is None else env
    home = Path.home() if home is None else Path(home)
    if system == "Darwin":
        return home / "Library" / "Application Support" / "autoclip" / "config.json"
    if system == "Windows":
        appdata = env.get("APPDATA")
        base = Path(appdata) if appdata else home / "AppData" / "Roaming"
        return base / "autoclip" / "config.json"
    xdg = env.get("XDG_CONFIG_HOME")
    return (Path(xdg) if xdg else home / ".config") / "autoclip" / "config.json"


def read_config(path: Path) -> dict[str, JsonValue]:
    """The config file as a flat dict of option paths.

    Raises:
        ConfigError: if the file is not a JSON object.
        OSError: if the file cannot be read.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError("the config file must contain a JSON object")
    return flatten(data)


def write_config(path: Path, data: dict[str, JsonValue]) -> None:
    """Write a config file (the folders are created when needed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def check_config(data: dict[str, JsonValue]) -> None:
    """Check the data against the schema of the config file.

    Raises:
        ConfigError: if the data does not fit the schema.
    """
    parse(FileConfig, data)


def debug_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Is the app in debug mode? ``AUTOCLIP_DEBUG=1`` (or true/yes/on) turns it on.

    In debug mode an error in a UI callback prints its traceback, closes the window and is
    raised again, so a test fails instead of passing with the error only in the console.
    """
    if env is None:
        env = os.environ
    return env.get("AUTOCLIP_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}


# -- running the pipeline --------------------------------------------------------------------


class SinkHandler(logging.Handler):
    """Forward formatted log records to a plain callback (the window's line sink).

    A ``logging.Handler`` is the one adapter every front end needs; keeping it here means the
    window never configures logging itself.
    """

    def __init__(self, sink: Callable[[str], None]) -> None:
        super().__init__()
        self._sink = sink
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._sink(self.format(record))
        except Exception:  # a broken sink must never take the worker down
            self.handleError(record)


def run_pipeline(
    config_path: Path,
    *,
    cancel: CancelToken,
    on_line: Callable[[str], None],
    output_dir: Path | str | None = None,
) -> int:
    """Run one config file entirely in-process and return the exit code.

    Every log line is forwarded to ``on_line``. ``output_dir`` is the app's own output-folder
    choice; it is never written to the config file.

    Returns:
        0 for a complete run, 1 for a failed or cancelled one, 2 for a configuration error.
    """
    try:
        overrides = RuntimeOverrides(output_dir=str(output_dir)) if output_dir is not None else None
        cfg = load_config(config_path, overrides)
    except ConfigError as e:
        on_line(f"error: {e}")
        return 2
    log_file = default_log_file(cfg.output_dir)
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        setup_logging(log_file, default_level(), None)
    except Exception as e:  # logging must never stop a run
        on_line(f"warning: logging setup failed: {e}")
    # One adapter from the process-wide logger into the window's line sink. Removing it in
    # ``finally`` leaves the file and console handlers exactly as setup_logging installed them.
    adapter = SinkHandler(on_line)
    LOG.addHandler(adapter)
    try:
        return _drive_batch(cfg, config_path, cancel, on_line, log_file)
    except Cancelled:
        on_line("stopped.")
        return 1
    except ConfigError as e:
        on_line(f"error: {e}")
        return 2
    except Exception as e:  # isolation boundary: a broken run must not take the window down
        LOG.error("%s: %s", type(e).__name__, e, exc_info=True)
        on_line(f"error: {type(e).__name__}: {e}")
        return 1
    finally:
        with contextlib.suppress(Exception):
            LOG.removeHandler(adapter)


def _drive_batch(cfg: Config, config_path: Path, cancel: CancelToken, on_line: Callable[[str], None], log_file: Path) -> int:
    """Configure the run and hand it to the batch engine (the body of :func:`run_pipeline`)."""
    from ..core.batch import run_batch
    from ..core.derive.policy import log_decisions
    from ..core.download import Downloader
    from ..core.hardware import pick_encoder

    RESOURCES.configure(cfg)
    log_decisions(cfg)
    snapshot = RESOURCES.snapshot()
    LOG.info("system health before run_pipeline: %s", health_check("app_run"))
    LOG.info(
        "autoclip start | python %s on %s | cpus=%d ram=%.0fMB free=%.0fMB | %d input(s) | log: %s",
        platform.python_version(),
        platform.system(),
        RESOURCES.cpus,
        snapshot.mem_total / MB,
        snapshot.mem_available / MB,
        len(cfg.input),
        log_file,
    )
    LOG.info(
        "system profile: %s",
        system_profile(
            output_dir=Path(cfg.output_dir),
            log_path=log_file,
            cache_roots=(Path(cfg.output_dir), Path(cfg.output_dir) / ".work" / "downloads"),
        ),
    )

    downloader: Downloader | None = None
    if any(is_url(item) for item in cfg.input):
        try:
            downloader = Downloader(cfg)
        except ConfigError as e:
            on_line(f"error: {e}")
            return 2
        except AutoclipError as e:
            LOG.error("%s", e)
            on_line(str(e))
            return 1
    # The reporter turns the engine's (stage, fraction) into monotonic percentages; the app
    # shows them as plain lines (the log pane is the only progress surface here).
    reporter = Reporter(lambda progress: on_line(f"{progress.stage}: {progress.message}"), cancel=cancel)
    encoder = pick_encoder(cfg.video, cfg.quality, allow_gpu=True)
    result = run_batch(
        cfg,
        config_dir=config_path.resolve().parent,
        downloader=downloader,
        encoder=encoder,
        log_file=log_file,
        report=reporter,
        cancel=cancel,
    )
    on_line(f"finished: {result.clips_done} done, {result.clips_failed} failed")
    return result.exit_code


# -- system integration ----------------------------------------------------------------------


def open_folder(path: Path) -> None:
    """Open a folder in the file manager of the system."""
    path.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)  # noqa: S607
        elif sys.platform == "win32" and hasattr(os, "startfile"):
            os.startfile(str(path))  # noqa: S606
        else:
            subprocess.run(["xdg-open", str(path)], check=False)  # noqa: S607
    except OSError:
        webbrowser.open(path.as_uri())


__all__ = [
    "CancelToken",
    "SinkHandler",
    "check_config",
    "debug_enabled",
    "default_config_path",
    "default_output_dir",
    "default_values",
    "flatten",
    "open_folder",
    "read_config",
    "run_pipeline",
    "unflatten",
    "write_config",
]
