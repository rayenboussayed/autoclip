from __future__ import annotations

import builtins
import contextlib
import io
import os
import subprocess
import sys
import time
from unittest.mock import patch

import psutil
import pytest

from autoclip.core.process import read_events, stop_pipeline, terminate_tree


def test_read_events_yields_json_and_skips_noise() -> None:
    proc = subprocess.Popen(["python", "-c", "print('hi')"], stdout=subprocess.PIPE, text=True)
    fake = io.StringIO('{"a":1}\nnot json\n\n42\n[]\n"text"\n{"b":2}\n')
    proc.stdout = fake
    out = list(read_events(proc))
    assert out == [{"a": 1}, {"b": 2}]
    proc.wait()


def test_read_events_returns_when_stdout_is_none() -> None:
    class NoStdout:
        stdout = None

    assert list(read_events(NoStdout())) == []  # type: ignore[arg-type]


def test_stop_pipeline_os_kill_success_path() -> None:
    if os.name == "nt":
        return
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                os.kill(-proc.pid, 0)
                break
            except OSError:
                time.sleep(0.05)
        stop_pipeline(proc)
        assert proc.wait(timeout=10) is not None
    finally:
        with contextlib.suppress(OSError):
            proc.kill()


def test_stop_pipeline_fallback_terminate(monkeypatch: pytest.MonkeyPatch) -> None:
    import autoclip.core.process as proc_mod

    monkeypatch.setattr(os, "name", "posix", raising=False)
    calls: list[str] = []

    class FakeProc:
        pid = 999

        def terminate(self) -> None:
            calls.append("terminate")

    with patch("os.kill", side_effect=OSError("no group")):
        proc_mod.stop_pipeline(FakeProc())  # type: ignore[arg-type]
    assert calls == ["terminate"]


def test_pipeline_command_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    import autoclip.core.process as proc_mod

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    config = Path("/tmp/c.json")
    cmd = proc_mod.pipeline_command(config)
    # str(config), not a literal: the separator differs on Windows.
    assert cmd == [sys.executable, str(config)]


def test_start_pipeline_with_overrides() -> None:
    from pathlib import Path

    import autoclip.core.process as proc_mod

    captured: dict[str, object] = {}

    class FakePopen:
        def __init__(self, *a: object, **k: object) -> None:
            captured["args"] = a
            captured["kwargs"] = k

    import subprocess as sp

    orig = sp.Popen
    sp.Popen = FakePopen  # type: ignore[misc,assignment]
    try:
        proc_mod.start_pipeline(Path("/tmp/c.json"), output_dir=Path("/tmp/o"), events="jsonl", close_stdin=True)
    finally:
        sp.Popen = orig  # type: ignore[misc]
    args = captured["args"][0]  # type: ignore[index]
    assert "--output-dir" in args
    assert "--events" in args


def test_terminate_tree_handles_dead_process() -> None:
    proc = subprocess.Popen(["python", "-c", "pass"], text=True)
    proc.wait()
    terminate_tree(proc)
    assert proc.poll() is not None


def test_terminate_tree_kills_the_children_too() -> None:
    script = "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)"
    parent = subprocess.Popen([sys.executable, "-c", script], text=True)
    try:
        root = psutil.Process(parent.pid)
        children: list[psutil.Process] = []
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            children = root.children(recursive=True)
            if children:
                break
            time.sleep(0.05)
        assert children, "the parent never started a child"

        terminate_tree(parent)

        assert parent.poll() is not None
        for child in children:
            child.wait(timeout=10)
            assert not child.is_running()
    finally:
        with contextlib.suppress(OSError):
            parent.kill()


def test_terminate_tree_no_psutil(monkeypatch: pytest.MonkeyPatch) -> None:
    import autoclip.core.process as proc_mod

    orig_import = builtins.__import__

    def fake_import(name: str, *a: object, **k: object) -> object:
        if name == "psutil":
            raise ImportError("no psutil")
        return orig_import(name, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", fake_import)
    proc = subprocess.Popen([sys.executable, "-c", "pass"], text=True)
    proc.wait()
    proc_mod.terminate_tree(proc)
    assert proc.poll() is not None
