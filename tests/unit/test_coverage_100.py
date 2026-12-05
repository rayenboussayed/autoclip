"""Headless branch coverage for platform-specific arcs (no display, no network)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest


def test_server_rejects_none_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    from typing import cast

    from autoclip.server.config import Settings

    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    monkeypatch.delenv("CACHE_DIR", raising=False)
    with pytest.raises(Exception, match="must not be empty"):
        Settings(output_dir=cast(Any, None), _env_file=None)  # type: ignore[call-arg]


def test_pipeline_command_frozen_branch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.core import process as proc_mod

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    cmd = proc_mod.pipeline_command(tmp_path / "c.json")
    assert cmd[0] == sys.executable and cmd[1].endswith("c.json")


def test_start_pipeline_without_overrides_uses_plain_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    from autoclip.core import process as proc_mod

    captured: dict[str, Any] = {}

    class FakePopen:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.delattr(sys, "frozen", raising=False)
    cfg = tmp_path / "c.json"
    cfg.write_text("{}", encoding="utf-8")
    proc_mod.start_pipeline(cfg)
    assert "--output-dir" not in captured["args"][0]
    assert "--events" not in captured["args"][0]
    assert "PYTHONPATH" in captured["kwargs"]["env"]


def test_start_pipeline_frozen_skips_pythonpath(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    from autoclip.core import process as proc_mod

    captured: dict[str, Any] = {}

    class FakePopen:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    cfg = tmp_path / "c.json"
    cfg.write_text("{}", encoding="utf-8")
    proc_mod.start_pipeline(cfg, output_dir=tmp_path / "o", events="jsonl")
    assert "--output-dir" in captured["args"][0]
    assert "--events" in captured["args"][0]


def test_stop_pipeline_windows_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from autoclip.core import process as proc_mod

    calls: list[str] = []

    class FakeProc:
        pid = 1234

        def terminate(self) -> None:
            calls.append("terminate")

    monkeypatch.setattr(os, "name", "nt")
    proc_mod.stop_pipeline(FakeProc())  # type: ignore[arg-type]
    assert calls == ["terminate"]


def test_snapshot_without_cgroup(monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.core import resources as res_mod
    from autoclip.core.resources import ResourceMonitor

    monkeypatch.setattr(res_mod, "cgroup_memory_available", lambda: None)
    snap = ResourceMonitor().snapshot()
    assert snap.mem_available > 0


def test_snapshot_with_cgroup_but_no_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.core import resources as res_mod
    from autoclip.core.resources import ResourceMonitor

    monkeypatch.setattr(res_mod, "cgroup_memory_available", lambda: 512 * (1 << 20))
    monkeypatch.setattr(res_mod, "_cgroup_memory_limit", lambda root: None)
    snap = ResourceMonitor().snapshot()
    assert snap.mem_available > 0


def test_log_helpers_without_cgroup(monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.core import log as log_mod
    from autoclip.core import resources as res_mod

    monkeypatch.setattr(res_mod, "cgroup_memory_available", lambda: None)
    assert "cgroup_free" not in log_mod.system_profile()
    assert "cgroup_free" not in log_mod.health_check("x")


def test_cli_gui_branch_calls_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    import autoclip.cli as cli_pkg

    called: dict[str, Any] = {}

    def fake_launch(cfg: Any) -> int:
        called["cfg"] = cfg
        return 7

    fake_app = types.ModuleType("autoclip.app")
    fake_app.launch = fake_launch  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "autoclip.app", fake_app)
    rc = cli_pkg.main(["--gui"])
    assert rc == 7


def test_full_info_rejects_non_http_playlist_url(media: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.core.config import DownloadCfg
    from autoclip.core.download import Downloader
    from autoclip.core.errors import DownloadError
    from tests.support import make_cfg

    def no_runtime(self: Downloader) -> dict[str, dict[str, str]]:
        return {}

    monkeypatch.setattr(Downloader, "_runtime_config", no_runtime)
    dl = Downloader(make_cfg(media, tmp_path / "out"))
    settings = DownloadCfg()
    with pytest.raises(DownloadError, match="unsupported download URL"):
        dl._full_info({}, "ftp://example.com/video", settings)


def test_drain_log_early_return_without_display() -> None:
    """Cover AutoclipApp._drain_log's winfo_exists False branch without a display."""
    import queue
    from typing import cast

    pytest.importorskip("tkinter")
    from autoclip.app import window as window_mod

    app = window_mod.AutoclipApp.__new__(window_mod.AutoclipApp)
    app._lines = queue.Queue()
    app._cancelled = False
    app.winfo_exists = lambda: False  # type: ignore[method-assign]
    cast(Any, app)._after_id = None
    cast(Any, app)._drain_log()


def test_session_default_output_dir_calls_core() -> None:
    """Cover app.session.default_output_dir (thin wrapper, no display needed)."""
    from pathlib import Path

    from autoclip.app import session as session_mod

    assert isinstance(session_mod.default_output_dir(), Path)


def test_session_stop_pipeline_branches(monkeypatch: Any) -> None:
    """Cover session.stop_pipeline hasattr True/False."""
    from typing import cast

    from autoclip.app import session as session_mod

    calls: list[str] = []
    monkeypatch.setattr(session_mod, "cancel_pipeline", lambda p: calls.append("cancel"))
    session_mod.stop_pipeline(cast(Any, object()))
    assert calls == []
    any_proc = type("P", (), {"cancel": lambda self: None})()
    session_mod.stop_pipeline(cast(Any, any_proc))
    assert calls == ["cancel"]
