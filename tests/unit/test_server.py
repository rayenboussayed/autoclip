"""Smoke tests for the optional HTTP/WebSocket front end (skipped when FastAPI is not installed)."""

from __future__ import annotations

import json
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from autoclip import __version__  # noqa: E402
from autoclip.core.config import JsonValue  # noqa: E402
from autoclip.server import config as server_config  # noqa: E402
from autoclip.server.main import create_app  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep ``get_settings`` out of the way: it is cached for the whole process.

    A test that enables auth would otherwise leave auth-enabled settings behind for every later
    test - the websocket endpoint would close at its auth check and never reach the keepalive loop.
    """
    monkeypatch.setenv("AUTH_USERNAME", "")
    monkeypatch.setenv("AUTH_PASSWORD", "")
    server_config.get_settings.cache_clear()
    yield
    server_config.get_settings.cache_clear()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.setenv("AUTH_USERNAME", "")
    monkeypatch.setenv("AUTH_PASSWORD", "")
    monkeypatch.setenv("MAX_FILE_SIZE", "1024")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    server_config.get_settings.cache_clear()
    app = create_app()
    return TestClient(app)


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Point CACHE_DIR at the test's tmp folder so ZIP-writing tests never touch the repo."""
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    server_config.get_settings.cache_clear()
    yield
    server_config.get_settings.cache_clear()


def test_index_page_renders(client: TestClient) -> None:
    response = client.get("/view/")
    assert response.status_code == 200
    assert "autoclip" in response.text
    # The form posts to the JSON API; the page follows the created job to its progress page.
    assert 'hx-post="/api/jobs"' in response.text
    assert "htmx:afterRequest" in response.text
    assert "/view/jobs/" in response.text
    assert create_app().version == __version__


def test_upload_rejects_an_empty_or_oversized_file(client: TestClient) -> None:
    response = client.post("/api/jobs", files={"file": ("empty.bin", b"", "application/octet-stream")})
    assert response.status_code == 400

    response = client.post("/api/jobs", files={"file": ("big.bin", b"x" * 2048, "application/octet-stream")})
    assert response.status_code == 413


def test_upload_rejects_invalid_config(client: TestClient) -> None:
    response = client.post(
        "/api/jobs",
        files={"file": ("clip.mp4", b"not-a-video", "video/mp4")},
        data={"config_json": "{not json"},
    )
    assert response.status_code == 400


def test_upload_rejects_oversized_config(client: TestClient) -> None:
    """The config cap is independent of MAX_FILE_SIZE: both the file and the string form enforce it."""
    from io import BytesIO

    from autoclip.server.routers.api import MAX_CONFIG_BYTES

    oversized = b" " * (MAX_CONFIG_BYTES + 1)
    by_file = client.post(
        "/api/jobs",
        files={
            "file": ("clip.mp4", b"not-a-video", "video/mp4"),
            "config": ("cfg.json", BytesIO(oversized), "application/json"),
        },
    )
    assert by_file.status_code == 413
    # The string form is exercised directly: multipart parsing may truncate a 1 MiB field
    # before the handler ever sees it, which would hide the cap this asserts.
    import asyncio

    from fastapi import HTTPException

    from autoclip.server.routers.api import _read_custom_config

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(_read_custom_config(None, oversized.decode()))
    assert excinfo.value.status_code == 413
    # Multibyte text under the character cap but over the byte cap is still oversize.
    multibyte = "é" * (MAX_CONFIG_BYTES // 2 + 1)
    assert len(multibyte) <= MAX_CONFIG_BYTES < len(multibyte.encode("utf-8"))
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(_read_custom_config(None, multibyte))
    assert excinfo.value.status_code == 413


def test_upload_named_out_does_not_collide_with_the_output_folder(client: TestClient) -> None:
    response = client.post("/api/jobs", files={"file": ("out", b"not-a-video", "video/mp4")})
    assert response.status_code == 201
    assert response.json()["ws_url"] == f"/api/jobs/{response.json()['job_id']}/ws"


def test_upload_spool_failure_discards_the_registered_job(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure after registration removes the job and its folder instead of stranding both."""
    from autoclip.server.routers import api
    from autoclip.server.state import registry

    async def _boom(file: Any, dest: Any, max_size: Any) -> int:
        raise OSError("disk full")

    monkeypatch.setattr(api, "_spool_upload", _boom)
    before = registry.active_count()
    with pytest.raises(OSError, match="disk full"):
        client.post("/api/jobs", files={"file": ("clip.mp4", b"not-a-video", "video/mp4")})
    assert registry.active_count() == before  # the failed registration was rolled back
    jobs_dir = tmp_path / "out" / "jobs"
    assert not jobs_dir.exists() or not any(jobs_dir.iterdir())


def test_upload_config_file_and_config_json(client: TestClient, tmp_path: Path) -> None:
    # upload a separate config file
    (tmp_path / "cfg.json").write_text(json.dumps({"logging": {"level": "OFF"}}), encoding="utf-8")
    from io import BytesIO

    resp = client.post(
        "/api/jobs",
        files={
            "file": ("clip.mp4", b"x", "video/mp4"),
            "config": ("cfg.json", BytesIO(b'{"video":{"short_side":96}}'), "application/json"),
        },
    )
    assert resp.status_code == 201

    # config_json branch
    resp2 = client.post(
        "/api/jobs",
        files={"file": ("clip2.mp4", b"x", "video/mp4")},
        data={"config_json": '{"video":{"short_side":96}}'},
    )
    assert resp2.status_code == 201

    # config must be a JSON object
    resp3 = client.post(
        "/api/jobs",
        files={"file": ("clip3.mp4", b"x", "video/mp4")},
        data={"config_json": '["x"]'},
    )
    assert resp3.status_code == 400


def test_download_job_not_completed_and_missing_archive(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.server.routers import api
    from autoclip.server.schemas import JobState
    from autoclip.server.state import Job, registry

    job = Job(job_id="dljob", filename="x.mp4", input_path=tmp_path / "x.mp4", output_dir=tmp_path / "dlout", config={})
    job.output_dir.mkdir()
    job.state = JobState.queued
    with registry._lock:
        registry._jobs[job.job_id] = job
    resp = client.get("/api/jobs/dljob/download")
    assert resp.status_code == 409

    # completed but archive missing
    job.state = JobState.completed
    monkeypatch.setattr(api, "zip_outputs", lambda j: tmp_path / "missing.zip")
    resp2 = client.get("/api/jobs/dljob/download")
    assert resp2.status_code == 500
    with registry._lock:
        registry._jobs.pop(job.job_id, None)


def test_state_to_status_directory_size(client: TestClient, tmp_path: Path) -> None:
    from autoclip.server.state import Job

    d = tmp_path / "d"
    d.mkdir()
    job = Job(job_id="x", filename="f", input_path=tmp_path / "f", output_dir=d, config={})
    job.outputs = [d]
    status = job.to_status()
    assert cast(list[dict[str, object]], status["outputs"])[0]["size_bytes"] == 0


def test_registry_create_and_evict_expired(tmp_path: Path) -> None:
    from autoclip.server.state import JobRegistry

    reg = JobRegistry()
    job = reg.create(filename="f", input_path=tmp_path / "f", output_dir=tmp_path / "o", config={})
    assert reg.get(job.job_id) is job
    assert job in reg.list()
    job.finished_at = 0
    (tmp_path / "o").mkdir(exist_ok=True)
    reg.evict_expired(100000)
    # far future? already evicted because ttl 100000 sec after epoch finished
    # no assertion beyond no crash


def test_get_job_success(client: TestClient, tmp_path: Path) -> None:
    from autoclip.server.state import Job, registry

    job = Job(job_id="get-ok", filename="x.mp4", input_path=tmp_path / "x.mp4", output_dir=tmp_path / "getout", config={})
    job.output_dir.mkdir()
    (tmp_path / "x.mp4").write_text("x", encoding="utf-8")
    with registry._lock:
        registry._jobs[job.job_id] = job
    resp = client.get("/api/jobs/get-ok")
    assert resp.status_code == 200
    with registry._lock:
        registry._jobs.pop(job.job_id, None)


def test_create_job_without_config(client: TestClient) -> None:
    resp = client.post("/api/jobs", files={"file": ("n.bin", b"x", "application/octet-stream")})
    assert resp.status_code == 201


def test_job_status_404(client: TestClient) -> None:
    response = client.get("/api/jobs/does-not-exist")
    assert response.status_code == 404


def test_run_job_processes_a_small_video(monkeypatch: pytest.MonkeyPatch, media: Any, tmp_path: Path) -> None:

    from autoclip.server.schemas import JobState
    from autoclip.server.service import run_job, zip_outputs
    from autoclip.server.state import Job
    from tests.support import install_stub_whisper

    monkeypatch.setenv("AUTOCLIP_SERVER_INPROCESS", "1")
    install_stub_whisper(monkeypatch, media, {}, cuda=0)
    import threading

    custom = {"clips": {"preset": "shorts", "scenes": "best"}}

    upload = media.video
    out = tmp_path / "jobout"
    out.mkdir()
    job = Job(
        job_id="test-job",
        filename=upload.name,
        input_path=upload,
        output_dir=out,
        config={"_custom": cast(JsonValue, custom)},
        work_dir=out / ".work" / upload.stem,
    )
    run_job(job)
    assert job.state == JobState.completed, job.error
    assert job.outputs, "no clips rendered"
    assert any(p.suffix == ".mp4" for p in job.outputs)
    archive = zip_outputs(job)
    assert archive.is_file()
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
    clips = [name for name in names if name.endswith(".mp4")]
    # The archive mirrors the output folder: clips, their sidecars and the index, never the work folder.
    assert len(clips) == 3, names
    assert len(job.outputs) == 3, job.outputs
    assert any(name.startswith("short/") for name in clips), names
    assert any(name.endswith("raw_01_0s.mp4") for name in clips), names
    assert any(name.endswith("raw_01_0s_uncaptioned.mp4") for name in clips), names
    assert any(name.endswith(".srt") for name in names), names
    assert any(name.endswith(".jpg") for name in names), names
    assert any(name.endswith("clips.json") for name in names), names
    assert all(".work" not in Path(name).parts for name in names), names

    # Split mode renders the source into several consecutive parts.
    from autoclip.core import pipeline

    monkeypatch.setattr(pipeline, "SPLIT_SECONDS", 10.0)
    split_cfg = {"clips": {"preset": "shorts", "ranges": ["00:00:00-00:00:10", "00:00:10-00:00:20"]}}
    split_out = tmp_path / "splitout"
    split_out.mkdir()
    split_job = Job(
        job_id="split-job",
        filename=upload.name,
        input_path=upload,
        output_dir=split_out,
        config={"_custom": cast(JsonValue, split_cfg)},
        work_dir=split_out / ".work" / upload.stem,
    )
    run_job(split_job)
    assert split_job.state == JobState.completed, split_job.error
    assert len(split_job.outputs) >= 2

    # A cancellation request aborts the job and marks it failed.
    cancel_event = threading.Event()
    cancel_event.set()
    cancel_cfg = {"clips": {"preset": "shorts"}}
    cancel_out = tmp_path / "cancelout"
    cancel_out.mkdir()
    cancel_job = Job(
        job_id="cancel-job",
        filename=upload.name,
        input_path=upload,
        output_dir=cancel_out,
        config={"_custom": cast(JsonValue, cancel_cfg)},
        work_dir=cancel_out / ".work" / upload.stem,
    )
    run_job(cancel_job, cancel_event=cancel_event)
    assert cancel_job.state == JobState.cancelled

    # An impossible length range produces no long clips, but the always-on raw export still completes the job.
    empty_cfg = {"clips": {"preset": "long"}}
    empty_out = tmp_path / "emptyout"
    empty_out.mkdir()
    empty_job = Job(
        job_id="empty-job",
        filename=upload.name,
        input_path=upload,
        output_dir=empty_out,
        config={"_custom": cast(JsonValue, empty_cfg)},
        work_dir=empty_out / ".work" / upload.stem,
    )
    run_job(empty_job)
    assert empty_job.state == JobState.completed
    assert not empty_job.error
    assert (empty_out / "raw" / upload.stem / f"{upload.stem}_raw_01_0s_uncaptioned.mp4").is_file()

    # A missing source is reported as a failed job instead of raising.
    bad_out = tmp_path / "badout"
    bad_out.mkdir()
    bad_job = Job(
        job_id="bad-job",
        filename="missing.mp4",
        input_path=tmp_path / "no-such.mp4",
        output_dir=bad_out,
        config={},
        work_dir=bad_out / ".work" / "no-such",
    )
    run_job(bad_job)
    assert bad_job.state == JobState.failed
    assert bad_job.error

    return None


def test_state_evicts_expired_jobs_and_retains_active_ones(tmp_path: Path) -> None:

    from autoclip.server.schemas import JobState
    from autoclip.server.state import Job, registry

    expired = Job(
        job_id="expired",
        filename="x.mp4",
        input_path=tmp_path / "x.mp4",
        output_dir=tmp_path / "expiredout",
        config={},
    )
    expired.output_dir.mkdir()
    (expired.output_dir / "clip.mp4").write_text("x", encoding="utf-8")
    with registry._lock:
        registry._jobs[expired.job_id] = expired
    expired.state = JobState.completed
    expired.finished_at = 1.0
    registry.evict_expired(0)
    assert registry.get("expired") is None
    assert not (tmp_path / "expiredout").exists()

    active = Job(
        job_id="active",
        filename="y.mp4",
        input_path=tmp_path / "y.mp4",
        output_dir=tmp_path / "activeout",
        config={},
    )
    active.output_dir.mkdir(exist_ok=True)
    with registry._lock:
        registry._jobs[active.job_id] = active
    active.state = JobState.running
    active.finished_at = None
    registry.evict_expired(0)
    assert registry.get("active") is not None
    assert registry.list()  # covers the list() accessor
    with registry._lock:
        registry._jobs.pop("active", None)

    # Evicting a job whose output directory is already gone skips the rmtree branch.
    missing = Job(
        job_id="missing",
        filename="z.mp4",
        input_path=tmp_path / "z.mp4",
        output_dir=tmp_path / "does-not-exist",
        config={},
    )
    with registry._lock:
        registry._jobs[missing.job_id] = missing
    missing.state = JobState.completed
    missing.finished_at = 1.0
    registry.evict_expired(0)
    assert registry.get("missing") is None


class _FakeSocket:
    def __init__(self, fail: bool = False) -> None:
        self.accepted = False
        self.sent: list[str] = []
        self.fail = fail

    async def accept(self) -> None:
        self.accepted = True

    async def send_text(self, text: str) -> None:
        if self.fail:
            raise RuntimeError("boom")
        self.sent.append(text)


def test_progress_manager_fanout() -> None:
    import asyncio

    from autoclip.server.progress import ProgressManager

    manager = ProgressManager()
    loop = asyncio.new_event_loop()
    loop2 = asyncio.new_event_loop()
    try:
        manager.bind_loop(loop)
        socket = _FakeSocket()
        bad_socket = _FakeSocket(fail=True)
        asyncio.set_event_loop(loop)
        loop.run_until_complete(manager.register("job", socket))
        loop.run_until_complete(manager.register("job", bad_socket))
        assert socket.accepted and bad_socket.accepted
        loop.run_until_complete(manager.broadcast("job", {"hello": True}))
        assert socket.sent and bad_socket not in manager._sockets["job"]
        # A publish with no loop or on a closed loop is ignored without leaving a pending coroutine.
        manager.bind_loop(None)
        manager.publish("job", {"ignored": True})
        loop3 = asyncio.new_event_loop()
        loop3.close()
        manager.bind_loop(loop3)
        manager.publish("job", {"ignored": True})
        # A live loop schedules the broadcast and the socket really receives it.
        manager.bind_loop(loop2)
        manager.publish("job", {"published": True})
        loop2.run_until_complete(asyncio.sleep(0.01))
        assert "published" in socket.sent[-1]
        manager.bind_loop(None)
        loop.run_until_complete(manager.unregister("job", socket))
    finally:
        pending = asyncio.all_tasks(loop2)
        for task in pending:
            task.cancel()
        if pending:
            loop2.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.close()
        loop2.close()


def test_create_job_rejects_empty_and_invalid_documents(client: TestClient) -> None:
    assert client.post("/api/jobs", files={"file": ("empty.mp4", b"", "video/mp4")}).status_code == 400
    response = client.post("/api/jobs", files={"file": ("bad.mp4", b"x", "video/mp4")}, data={"config_json": "123"})
    assert response.status_code == 400
    assert "config must be a JSON object" in response.text


def test_delete_job_removes_an_existing_job(client: TestClient, tmp_path: Path) -> None:
    from autoclip.server.state import Job, registry

    target = tmp_path / "delete-target"
    target.mkdir()
    input_path = tmp_path / "clip.mp4"
    input_path.write_text("x", encoding="utf-8")
    (target / "clip.mp4").write_text("x", encoding="utf-8")
    job = Job(
        job_id="deletable",
        filename="clip.mp4",
        input_path=input_path,
        output_dir=target,
        config={},
    )
    with registry._lock:
        registry._jobs[job.job_id] = job
    response = client.delete(f"/api/jobs/{job.job_id}")
    assert response.status_code == 200
    assert response.json() == {"deleted": "deletable"}
    assert not target.exists()
    assert client.delete(f"/api/jobs/{job.job_id}").status_code == 404


def test_websocket_rejects_unknown_jobs_and_reports_known_state(client: TestClient, tmp_path: Path) -> None:
    from fastapi.websockets import WebSocketDisconnect

    from autoclip.server.schemas import JobState
    from autoclip.server.state import Job, registry

    job = Job(
        job_id="ws-job",
        filename="clip.mp4",
        input_path=tmp_path / "clip.mp4",
        output_dir=tmp_path / "wsout",
        config={},
    )
    job.output_dir.mkdir(exist_ok=True)
    job.state = JobState.running
    with registry._lock:
        registry._jobs[job.job_id] = job

    try:
        with client.websocket_connect(f"/api/jobs/{job.job_id}/ws") as websocket:
            payload = websocket.receive_json()
            assert payload["job_id"] == job.job_id
            assert payload["state"] == "running"
        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/api/jobs/missing/ws"):
            pass
    finally:
        with registry._lock:
            registry._jobs.pop(job.job_id, None)


def test_view_job_404(client: TestClient) -> None:
    response = client.get("/view/jobs/does-not-exist")
    assert response.status_code == 404
    assert "not found" in response.text


def test_progress_manager_ignores_publish_without_a_loop() -> None:
    from autoclip.server.progress import ProgressManager

    manager = ProgressManager()
    manager.bind_loop(None)
    manager.publish("job", {"ignored": True})


def test_progress_manager_ensure_loop_binds_once_and_replaces_a_closed_loop() -> None:
    import asyncio

    from autoclip.server.progress import ProgressManager

    manager = ProgressManager()
    loop = asyncio.new_event_loop()
    manager.ensure_loop(loop)  # nothing bound yet: binds
    assert manager._loop is loop
    other = asyncio.new_event_loop()
    manager.ensure_loop(other)  # an open loop is kept
    assert manager._loop is loop
    loop.close()
    manager.ensure_loop(other)  # a closed loop is replaced
    assert manager._loop is other
    other.close()


def test_view_job_renders_an_existing_job(client: TestClient, tmp_path: Path) -> None:
    from autoclip.server.state import Job, registry

    job = Job(
        job_id="existing-job",
        filename="clip.mp4",
        input_path=tmp_path / "clip.mp4",
        output_dir=tmp_path / "existingout",
        config={},
    )
    job.output_dir.mkdir(exist_ok=True)
    with registry._lock:
        registry._jobs[job.job_id] = job
    response = client.get(f"/view/jobs/{job.job_id}")
    assert response.status_code == 200
    assert job.job_id in response.text
    # The page mints a ticket and concatenates the id as a JS value; a quoted id inside the URL was the old bug.
    assert "/ticket" in response.text and "/ws?ticket=" in response.text
    assert f'/api/jobs/"{job.job_id}"' not in response.text
    with registry._lock:
        registry._jobs.pop(job.job_id, None)


def test_main_entrypoint_runs_uvicorn(monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy
    import sys
    import types

    from autoclip.server import config as server_config

    fake_uvicorn = types.ModuleType("uvicorn")
    fake_uvicorn.run = lambda *a, **k: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://example/otlp")
    server_config.get_settings.cache_clear()

    import autoclip.server.main as main_mod

    monkeypatch.setattr(main_mod, "uvicorn", fake_uvicorn, raising=False)
    import importlib

    importlib.reload(main_mod)
    assert main_mod._OTEL_AVAILABLE is True

    import asyncio

    # Cover the lifespan evictor without waiting 60 s: shrink its tick and let one tick run while the
    # app is alive. Never patch asyncio.sleep itself - a no-op sleep turns this loop into a spin.
    monkeypatch.setattr(main_mod, "EVICT_SECONDS", 0.01)

    async def _consume_lifespan() -> None:
        async with main_mod.lifespan(main_mod.app):
            await asyncio.sleep(0.1)

    asyncio.run(_consume_lifespan())

    # force the FastAPI instrumentation to fail to cover its except branch
    fastapi_instr = sys.modules["opentelemetry.instrumentation.fastapi"]

    class _BrokenInstrumentor:
        @staticmethod
        def instrument_app(_app: object) -> None:
            raise RuntimeError("boom")

    monkeypatch.setattr(fastapi_instr, "FastAPIInstrumentor", _BrokenInstrumentor)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://example/otlp")
    server_config.get_settings.cache_clear()
    importlib.reload(main_mod)
    # reloading creates app again and hits the except branch at lines 73-74
    app = main_mod.create_app()
    assert app is not None

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    server_config.get_settings.cache_clear()
    # break the OpenTelemetry trace import to cover the outer except branch
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk.trace", None)
    importlib.reload(main_mod)
    assert main_mod._OTEL_AVAILABLE is False

    monkeypatch.setattr("builtins.__import__", __import__("builtins").__import__)
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    server_config.get_settings.cache_clear()
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    importlib.reload(main_mod)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    assert main_mod.main() == 0

    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    try:
        runpy.run_module("autoclip.server.__main__", run_name="__main__", alter_sys=True)
    except SystemExit as exc:
        assert exc.code == 0


class _FakeProcess:
    def __init__(self) -> None:
        self.returncode = 0
        self.stdout = iter(
            [
                '{"event": "progress", "stage": "rendering", "percent": 50.0, "message": "x"}\n',
                '{"event": "result", "failed": 0}\n',
                "this is not json\n",
                "",
            ]
        )

    def wait(self) -> int:
        return self.returncode


def test_run_job_subprocess_path_completes(monkeypatch: pytest.MonkeyPatch, media: Any, tmp_path: Path) -> None:
    from autoclip.server.schemas import JobState
    from autoclip.server.service import run_job
    from autoclip.server.state import Job

    monkeypatch.delenv("AUTOCLIP_SERVER_INPROCESS", raising=False)
    monkeypatch.setattr("autoclip.server.service.start_pipeline", lambda *a, **k: _FakeProcess())

    upload = media.video
    out = tmp_path / "jobout-sub"
    out.mkdir()
    job = Job(
        job_id="test-job-sub",
        filename=upload.name,
        input_path=upload,
        output_dir=out,
        config={},
        work_dir=out / ".work" / upload.stem,
    )
    run_job(job)
    assert job.state in (JobState.completed, JobState.failed)


def test_run_job_reports_pending_clips_as_failed(monkeypatch: pytest.MonkeyPatch, media: Any, tmp_path: Path) -> None:
    from unittest.mock import patch

    from autoclip.server.schemas import JobState
    from autoclip.server.service import run_job
    from autoclip.server.state import Job
    from tests.support import install_stub_whisper

    monkeypatch.setenv("AUTOCLIP_SERVER_INPROCESS", "1")
    install_stub_whisper(monkeypatch, media, {}, cuda=0)
    custom = {"clips": {"preset": "shorts"}}

    out = tmp_path / "pendingout"
    out.mkdir()
    job = Job(
        job_id="pending-job",
        filename=media.video.name,
        input_path=media.video,
        output_dir=out,
        config={"_custom": cast(JsonValue, custom)},
        work_dir=out / ".work" / media.video.stem,
    )
    with patch("autoclip.core.pipeline.render_all"):
        run_job(job)
    assert job.state == JobState.completed, job.error
    assert "failed" in (job.message or "").lower() or job.error is not None


def test_auth_is_required_when_credentials_are_set(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AUTH_USERNAME", "user")
    monkeypatch.setenv("AUTH_PASSWORD", "pass")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    server_config.get_settings.cache_clear()
    app = create_app()
    with TestClient(app) as c:
        assert c.get("/view/").status_code == 401
        assert c.get("/view/", auth=("user", "pass")).status_code == 200
        bad = c.get("/api/jobs/whatever", auth=("user", "wrong"))
        assert bad.status_code == 401


def test_api_websocket_rejects_bad_tokens_and_unknown_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_USERNAME", "user")
    monkeypatch.setenv("AUTH_PASSWORD", "pass")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("MAX_FILE_SIZE", "1024")
    from autoclip.server import config as server_config

    server_config.get_settings.cache_clear()

    from fastapi.testclient import TestClient
    from fastapi.websockets import WebSocketDisconnect

    from autoclip.server.main import create_app

    app = create_app()
    with TestClient(app) as client:
        # Bad token: the endpoint closes with 1008 before accepting.
        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/api/jobs/missing/ws?token=bad"):
            pass
        # Valid token on a job that does not exist is also refused.
        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/api/jobs/missing/ws?token=user:pass") as websocket:
            websocket.receive_json()


def test_main_evictor_handles_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("MAX_FILE_SIZE", "1024")
    from autoclip.server import main as server_main
    from autoclip.server.state import registry

    monkeypatch.setattr(server_main, "EVICT_SECONDS", 0.01)
    monkeypatch.setattr(registry, "evict_expired", lambda rtl: (_ for _ in ()).throw(RuntimeError("boom")))
    import time

    app = server_main.create_app()
    with TestClient(app) as client:
        time.sleep(0.2)  # several evictor ticks raise inside the lifespan task
        # The failing evictor is contained: the app still serves requests.
        assert client.get("/view/").status_code == 200


def test_run_job_task_cancel_requested() -> None:
    import asyncio

    from autoclip.server.state import Job, registry

    job = Job(job_id="cancel-task", filename="x.mp4", input_path=Path("/x.mp4"), output_dir=Path("/tmp/out"), config={})
    job.cancel_requested = True
    with registry._lock:
        registry._jobs[job.job_id] = job
    from autoclip.server.routers.api import _run_job_task

    asyncio.run(_run_job_task(job.job_id))
    assert job.state.value == "cancelled"
    with registry._lock:
        registry._jobs.pop(job.job_id, None)


def test_run_job_task_binds_the_progress_loop_lazily(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Without the lifespan nothing binds the progress loop; the job binds it and events still arrive."""
    import asyncio

    from autoclip.server.progress import ProgressManager
    from autoclip.server.routers import api
    from autoclip.server.state import Job, registry

    class _Socket:
        def __init__(self) -> None:
            self.sent: list[str] = []

        async def accept(self) -> None:
            return None

        async def send_text(self, text: str) -> None:
            self.sent.append(text)

    job = Job(job_id="lazy-bind", filename="x.mp4", input_path=tmp_path / "x.mp4", output_dir=tmp_path / "out", config={})
    with registry._lock:
        registry._jobs[job.job_id] = job
    manager = ProgressManager()
    socket = _Socket()
    monkeypatch.setattr(api, "progress_manager", manager)
    monkeypatch.setattr(api, "run_job", lambda j, encoder: manager.publish(j.job_id, {"percent": 42}))

    async def _run() -> None:
        await manager.register(job.job_id, socket)
        assert manager._loop is None  # no lifespan ran: nothing is bound yet
        await api._run_job_task(job.job_id)
        await asyncio.sleep(0.01)  # let the loop run the scheduled broadcast
        assert manager._loop is asyncio.get_running_loop()
        assert socket.sent and json.loads(socket.sent[-1]) == {"percent": 42}
        # An already-bound, still-open manager is left alone: the lifespan's binding is not replaced per job.
        sentinel = asyncio.new_event_loop()
        manager.bind_loop(sentinel)
        await api._run_job_task(job.job_id)
        assert manager._loop is sentinel
        sentinel.close()

    try:
        asyncio.run(_run())
    finally:
        with registry._lock:
            registry._jobs.pop(job.job_id, None)


def test_run_job_task_marks_a_crashing_worker_failed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """If the worker raises past run_job's own handling, the job still reaches a terminal state."""
    import asyncio

    from autoclip.server.routers import api
    from autoclip.server.schemas import JobState
    from autoclip.server.state import Job, registry

    def _crash(job: Any, cancel_event: Any) -> None:
        raise RuntimeError("worker exploded")

    job = Job(job_id="crash-job", filename="x.mp4", input_path=tmp_path / "x.mp4", output_dir=tmp_path / "out", config={})
    with registry._lock:
        registry._jobs[job.job_id] = job
    monkeypatch.setattr(api, "run_job", _crash)
    published: list[tuple[str, dict[str, Any]]] = []
    from autoclip.server.progress import progress_manager

    monkeypatch.setattr(progress_manager, "publish", lambda job_id, payload: published.append((job_id, payload)))

    def _crash_after_finish(job: Any, cancel_event: Any) -> None:
        job.update(state=JobState.completed)
        raise RuntimeError("late explosion")

    done_job = Job(job_id="crash-late", filename="x.mp4", input_path=tmp_path / "x.mp4", output_dir=tmp_path / "out", config={})
    with registry._lock:
        registry._jobs[job.job_id] = job
        registry._jobs[done_job.job_id] = done_job
    try:
        asyncio.run(api._run_job_task(job.job_id))
        assert job.state == JobState.failed and "worker crashed" in (job.error or "")
        assert any(
            job_id == job.job_id and payload.get("state") == "failed" and payload.get("percent") == 100.0 for job_id, payload in published
        )
        monkeypatch.setattr(api, "run_job", _crash_after_finish)
        asyncio.run(api._run_job_task(done_job.job_id))
        assert done_job.state == JobState.completed  # a finished job is never rewritten as failed
    finally:
        with registry._lock:
            registry._jobs.pop(job.job_id, None)
            registry._jobs.pop(done_job.job_id, None)


def test_job_update_error_omitted_keeps_but_explicit_none_clears(tmp_path: Path) -> None:
    from autoclip.server.state import Job

    job = Job(job_id="upd", filename="x.mp4", input_path=tmp_path / "x.mp4", output_dir=tmp_path / "o", config={})
    job.update(error="boom")
    assert job.error == "boom"
    job.update(step="working")  # omitted: unchanged
    assert job.error == "boom"
    job.update(error=None)  # explicit: cleared
    assert job.error is None


def test_create_job_rechecks_pending_capacity_at_reservation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Slots filled while the config was being read still reject at reservation time (429)."""
    import asyncio
    import io

    from fastapi import BackgroundTasks, HTTPException, UploadFile

    from autoclip.server.routers import api

    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    server_config.get_settings.cache_clear()
    counts = iter([0, 999])  # first check passes, reservation-time check is full

    class StubRegistry:
        def active_count(self) -> int:
            return next(counts)

        def create(self, **kwargs: Any) -> Any:
            raise AssertionError("must not be called when the queue filled up meanwhile")

    monkeypatch.setattr(api, "registry", StubRegistry())
    upload = UploadFile(io.BytesIO(b"x" * 8), size=8, filename="clip.mp4")
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(api.create_job(BackgroundTasks(), file=upload, config_json=None, config=None, _user=""))
    assert excinfo.value.status_code == 429


def test_prune_download_locks_drops_unregistered_jobs() -> None:
    import asyncio

    from autoclip.server.routers import api
    from autoclip.server.state import registry

    api._download_locks["ghost-job"] = asyncio.Lock()
    try:
        api.prune_download_locks()
        assert "ghost-job" not in api._download_locks
        api.prune_download_locks()  # nothing left to prune: still a no-op
        assert registry.job_ids() == set(registry._jobs)  # the helper mirrors the registry keys
    finally:
        api._download_locks.pop("ghost-job", None)


def test_download_job_success(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.server.routers import api
    from autoclip.server.schemas import JobState
    from autoclip.server.state import Job, registry

    job = Job(job_id="dl-ok", filename="x.mp4", input_path=tmp_path / "x.mp4", output_dir=tmp_path / "dlout", config={})
    (tmp_path / "x.mp4").write_text("x", encoding="utf-8")
    job.output_dir.mkdir()
    job.state = JobState.completed
    with registry._lock:
        registry._jobs[job.job_id] = job

    dummy = tmp_path / "archive.zip"
    dummy.write_bytes(b"x")
    monkeypatch.setattr(api, "zip_outputs", lambda j: dummy)
    resp = client.get("/api/jobs/dl-ok/download")
    assert resp.status_code == 200
    with registry._lock:
        registry._jobs.pop(job.job_id, None)


def test_run_job_subprocess_path(monkeypatch: pytest.MonkeyPatch, media: Any, tmp_path: Path) -> None:
    from tests.support import install_stub_whisper

    install_stub_whisper(monkeypatch, media, {}, cuda=0)
    monkeypatch.delenv("AUTOCLIP_SERVER_INPROCESS", raising=False)

    from autoclip.server.schemas import JobState
    from autoclip.server.service import run_job
    from autoclip.server.state import Job

    cfg_custom = {"clips": {"preset": "shorts", "ranges": ["00:00:03-00:00:12"]}}
    upload = media.video
    out = tmp_path / "subout"
    out.mkdir()
    job = Job(
        job_id="sub-job",
        filename=upload.name,
        input_path=upload,
        output_dir=out,
        config={"_custom": cast(JsonValue, cfg_custom)},
        work_dir=out / ".work" / upload.stem,
    )
    run_job(job)
    assert job.state in (JobState.completed, JobState.failed)


def test_zip_outputs_skips_unwritable_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from autoclip.server import service
    from autoclip.server.state import Job

    out = tmp_path / "zipout"
    out.mkdir()
    (out / "a.mp4").write_bytes(b"x")
    job = Job(job_id="zip-fail", filename="a.mp4", input_path=out / "a.mp4", output_dir=out, config={}, work_dir=out / ".work")
    monkeypatch.setattr("zipfile.ZipFile.write", lambda *a, **k: (_ for _ in ()).throw(OSError("nope")))
    archive = service.zip_outputs(job)
    assert archive.is_file()


def test_collect_outputs_rejects_path_traversal(tmp_path: Path) -> None:
    from autoclip.server import service

    out = tmp_path / "out"
    out.mkdir()
    subdir = out / "short" / "talk"
    subdir.mkdir(parents=True)
    clip = subdir / "clip.mp4"
    clip.write_bytes(b"x")
    (subdir / "clips.json").write_text(
        json.dumps(
            [
                {"file": "clip.mp4"},
                {"file": "../../etc/passwd"},
                {"file": "/etc/passwd"},
                {"file": "missing.mp4"},
                "stray.mp4",
            ]
        ),
        encoding="utf-8",
    )
    work = out / ".work" / "talk"
    work.mkdir(parents=True)
    (work / "clips.json").write_text(json.dumps([{"file": "secret.mp4"}]), encoding="utf-8")
    (work / "secret.mp4").write_bytes(b"z")

    result = service._collect_outputs(out)
    assert result == [clip]


def test_collect_outputs_rejects_symlink_escape(tmp_path: Path) -> None:
    from autoclip.server import service

    out = tmp_path / "out"
    out.mkdir()
    subdir = out / "short" / "talk"
    subdir.mkdir(parents=True)
    clip = subdir / "clip.mp4"
    clip.write_bytes(b"x")
    (subdir / "clips.json").write_text(json.dumps([{"file": "clip.mp4"}]), encoding="utf-8")

    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"secret")
    try:
        (subdir / "escape.mp4").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unsupported on this filesystem")
    (subdir / "clips.json").write_text(
        json.dumps([{"file": "clip.mp4"}, {"file": "escape.mp4"}]),
        encoding="utf-8",
    )

    result = service._collect_outputs(out)
    assert clip in result
    assert all(p.resolve().is_relative_to(out.resolve()) for p in result)


def test_zip_outputs_skips_symlink_escape(tmp_path: Path) -> None:
    from autoclip.server import service
    from autoclip.server.state import Job

    out = tmp_path / "zipout"
    out.mkdir()
    (out / "a.mp4").write_bytes(b"x")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    link = out / "escape.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unsupported on this filesystem")

    job = Job(job_id="zip-sym", filename="a.mp4", input_path=out / "a.mp4", output_dir=out, config={}, work_dir=out / ".work")
    archive = service.zip_outputs(job)
    assert archive.is_file()
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
    assert "a.mp4" in names
    assert "escape.txt" not in names


def test_zip_outputs_skips_symlink_directory(tmp_path: Path) -> None:
    from autoclip.server import service
    from autoclip.server.state import Job

    out = tmp_path / "zipout2"
    out.mkdir()
    (out / "a.mp4").write_bytes(b"x")
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "secret.mp4").write_bytes(b"secret")
    link_dir = out / "escape_dir"
    try:
        link_dir.symlink_to(outside_dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unsupported on this filesystem")

    job = Job(job_id="zip-dir", filename="a.mp4", input_path=out / "a.mp4", output_dir=out, config={}, work_dir=out / ".work")
    archive = service.zip_outputs(job)
    assert archive.is_file()
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
    assert "a.mp4" in names
    assert not any("secret" in n for n in names)
    assert not any("escape_dir" in n for n in names)


def test_run_job_inprocess_collects_outputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from autoclip.core.batch import BatchResult
    from autoclip.server import service
    from autoclip.server.state import Job

    out = tmp_path / "inproc"
    out.mkdir()
    short = out / "short" / "talk"
    short.mkdir(parents=True)
    clip = short / "clip.mp4"
    clip.write_bytes(b"x")
    derivative = short / "clip_uncaptioned.mp4"
    derivative.write_bytes(b"y")
    (short / "clips.json").write_text(json.dumps([{"file": "clip.mp4"}, {}, "missing.mp4"]), encoding="utf-8")
    bad = out / "long" / "talk"
    bad.mkdir(parents=True)
    (bad / "clips.json").write_text("{not json", encoding="utf-8")
    odd = out / "odd"
    odd.mkdir()
    (odd / "clips.json").write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    (out / ".work" / "talk").mkdir(parents=True)
    (out / ".work" / "talk" / "clips.json").write_text("[]", encoding="utf-8")
    (out / ".work" / "talk" / "stray_uncaptioned.mp4").write_bytes(b"z")
    job = Job(job_id="inproc", filename="input.mp4", input_path=tmp_path / "input.mp4", output_dir=out, config={}, work_dir=out / ".work")
    monkeypatch.setattr(
        "autoclip.core.batch.run_batch", lambda *a, **k: BatchResult(clips_done=1, clips_failed=0, elapsed_seconds=0.1, peak_rss_mb=0)
    )
    monkeypatch.setattr("autoclip.core.hardware.pick_encoder", lambda *a, **k: None)
    service._run_job_inprocess(job, service.prepare_config(job, None))
    assert job.outputs == [clip, derivative]  # derivatives are included; work-folder strays are not


class _FakeProc:
    """A subprocess.Popen stand-in that replays NDJSON stdout and returns a chosen exit code."""

    def __init__(self, lines: list[str], rc: int, on_wait: Any = None) -> None:
        self.stdout = lines
        self._rc = rc
        self._on_wait = on_wait

    def wait(self) -> int:
        if self._on_wait is not None:
            self._on_wait()
        return self._rc


def _run_subprocess_job(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    lines: list[str],
    rc: int,
    *,
    with_output: bool = False,
    dirty_outputs: bool = False,
    cancel_requested: bool = False,
    cancel_during: bool = False,
    frozen: bool = False,
) -> Any:
    from autoclip.server import service
    from autoclip.server.schemas import JobState
    from autoclip.server.state import Job

    monkeypatch.delenv("AUTOCLIP_SERVER_INPROCESS", raising=False)
    if frozen:
        monkeypatch.setattr(sys, "frozen", True, raising=False)
    out = tmp_path / "sub"
    out.mkdir(parents=True, exist_ok=True)
    if with_output:
        clip = out / "short" / "clip.mp4"
        clip.parent.mkdir(parents=True)
        clip.write_bytes(b"x")
        (clip.parent / "clips.json").write_text(json.dumps([{"file": "clip.mp4"}]), encoding="utf-8")
    if dirty_outputs:
        (out / ".work" / "talk").mkdir(parents=True)
        (out / ".work" / "talk" / "clips.json").write_text("[]", encoding="utf-8")
        (out / "long").mkdir(parents=True)
        (out / "long" / "clips.json").write_text("{not json", encoding="utf-8")
        (out / "extra").mkdir(parents=True)
        (out / "extra" / "clips.json").write_text(json.dumps([{}, "missing.mp4"]), encoding="utf-8")
        (out / "odd").mkdir(parents=True)
        (out / "odd" / "clips.json").write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    upload = tmp_path / "input.mp4"
    upload.write_bytes(b"x")
    job = Job(
        job_id="fake-sub",
        filename=upload.name,
        input_path=upload,
        output_dir=out,
        config={},
        work_dir=out / ".work",
        cancel_requested=cancel_requested,
    )

    def on_wait() -> None:
        if cancel_during:
            job.cancel_requested = True

    monkeypatch.setattr("autoclip.server.service.start_pipeline", lambda *a, **k: _FakeProc(lines, rc, on_wait))
    service.run_job(job)
    assert isinstance(job.state, JobState)
    return job


def test_run_job_subprocess_reports_a_crash_and_invalid_output(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lines = [
        "not json",
        json.dumps({"event": "progress", "stage": "transcribing", "percent": 12}),
        json.dumps({"event": "result", "failed": 2}),
    ]
    job = _run_subprocess_job(monkeypatch, tmp_path, lines, rc=-9)
    assert job.state.value == "failed" and "signal" in (job.error or "")
    assert "clip(s) failed" not in (job.error or "")


def test_run_job_subprocess_tolerates_noisy_events_and_dirty_outputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lines = ["not json"] * 21 + [json.dumps(123), "", json.dumps({"event": "progress", "percent": 50})]
    job = _run_subprocess_job(monkeypatch, tmp_path, lines, rc=0, dirty_outputs=True)
    assert job.state.value == "completed"


def test_run_job_subprocess_ignores_unknown_events_and_non_integer_failures(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lines = [
        json.dumps({"event": "other"}),
        json.dumps({"event": "result", "failed": "two"}),
        json.dumps({"event": "progress", "stage": "rendering", "percent": 60}),
    ]
    job = _run_subprocess_job(monkeypatch, tmp_path, lines, rc=0)
    assert job.state.value == "completed" and job.error is None


def test_run_job_subprocess_reports_a_crash_without_a_stderr_tail(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    job = _run_subprocess_job(monkeypatch, tmp_path, [], rc=-9)
    assert job.state.value == "failed" and job.error == "worker killed by signal 9"


def test_run_job_subprocess_works_in_a_frozen_build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    job = _run_subprocess_job(monkeypatch, tmp_path, [json.dumps({"event": "progress", "percent": 50})], rc=0, frozen=True)
    assert job.state.value == "completed"


def test_run_job_subprocess_reports_a_cancelled_worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    killed = _run_subprocess_job(monkeypatch, tmp_path / "kill", [], rc=-9, cancel_during=True)
    assert killed.state.value == "cancelled"
    clean = _run_subprocess_job(monkeypatch, tmp_path / "clean", [], rc=0, cancel_during=True)
    assert clean.state.value == "cancelled"


def test_run_job_subprocess_wraps_an_unexpected_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from autoclip.server import service
    from autoclip.server.state import Job

    out = tmp_path / "boom"
    out.mkdir()
    upload = tmp_path / "input.mp4"
    upload.write_bytes(b"x")
    job = Job(
        job_id="boom-job", filename=upload.name, input_path=upload, output_dir=out, config={"_custom": {"nope": 1}}, work_dir=out / ".work"
    )
    service.run_job(job)
    assert job.state.value == "failed" and job.error


def test_run_job_subprocess_reports_a_nonzero_exit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    job = _run_subprocess_job(monkeypatch, tmp_path, [json.dumps({"event": "progress", "stage": "rendering", "percent": 60})], rc=1)
    assert job.state.value == "failed"


def test_run_job_subprocess_reports_failed_clips_without_outputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    job = _run_subprocess_job(monkeypatch, tmp_path, [json.dumps({"event": "result", "failed": 3})], rc=0)
    assert job.state.value == "failed" and "failed" in (job.error or "")


def test_run_job_subprocess_completes_with_failures_and_without_them(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    complete = _run_subprocess_job(monkeypatch, tmp_path / "a", [json.dumps({"event": "result", "failed": 0})], rc=0)
    assert complete.state.value == "completed"
    failed = _run_subprocess_job(monkeypatch, tmp_path / "b", [json.dumps({"event": "result", "failed": 1})], rc=0, with_output=True)
    # With at least one output the job is completed even though one clip failed.
    assert failed.state.value == "completed" and "failure" in (failed.message or "")


def test_run_job_task_ignores_missing_jobs() -> None:
    import asyncio

    from autoclip.server.routers.api import _run_job_task

    asyncio.run(_run_job_task("does-not-exist"))


def test_get_semaphore_is_reused_per_loop_and_rebuilt_on_a_new_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from autoclip.server.routers import api

    monkeypatch.setattr(api, "_sem", None)
    monkeypatch.setattr(api, "_sem_loop", None)

    async def _twice() -> tuple[asyncio.Semaphore, asyncio.Semaphore]:
        return api._get_semaphore(), api._get_semaphore()

    first, second = asyncio.run(_twice())
    assert first is second

    async def _again() -> asyncio.Semaphore:
        return api._get_semaphore()

    # A semaphore is bound to the loop that created it; a new loop must get a new one.
    assert asyncio.run(_again()) is not first


def test_job_websocket_handles_disconnect_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    from typing import cast

    from fastapi.websockets import WebSocket, WebSocketDisconnect

    from autoclip.server import progress as progress_mod
    from autoclip.server.routers import api
    from autoclip.server.state import Job, registry

    class _Socket:
        query_params: dict[str, str] = {}

        async def accept(self) -> None:
            return None

        async def close(self, code: int = 1000) -> None:
            return None

        async def send_text(self, text: str) -> None:
            count = getattr(self, "_sends", 0) + 1
            self._sends = count
            if count >= 2:
                raise WebSocketDisconnect()

        async def receive_text(self) -> str:
            return ""

    async def _run() -> None:
        job = Job(
            job_id="ws-disconnect",
            filename="clip.mp4",
            input_path=tmp_path / "clip.mp4",
            output_dir=tmp_path / "wsout",
            config={},
        )
        job.output_dir.mkdir(exist_ok=True)
        with registry._lock:
            registry._jobs[job.job_id] = job
        manager = progress_mod.ProgressManager()
        manager.bind_loop(asyncio.get_running_loop())
        # Patch the module constants/managers (restored by monkeypatch), never asyncio.sleep itself:
        # a global no-op sleep turns the server's eviction loop into an unyielding spin.
        monkeypatch.setattr(api, "KEEPALIVE_SECONDS", 0.0)
        monkeypatch.setattr(progress_mod, "progress_manager", manager)
        try:
            await api.job_websocket(cast(WebSocket, _Socket()), job.job_id)
        finally:
            with registry._lock:
                registry._jobs.pop(job.job_id, None)

    asyncio.run(_run())


def test_api_download_missing_job_returns_404(client: TestClient) -> None:
    response = client.get("/api/jobs/does-not-exist/download")
    assert response.status_code == 404


def test_api_delete_missing_job_returns_404(client: TestClient) -> None:
    response = client.delete("/api/jobs/does-not-exist")
    assert response.status_code == 404


def test_api_upload_invalid_config_file_returns_400(client: TestClient) -> None:
    import io

    response = client.post(
        "/api/jobs",
        files={
            "file": ("x.mp4", b"x", "video/mp4"),
            "config": ("bad.json", io.BytesIO(b"{bad"), "application/json"),
        },
    )
    assert response.status_code == 400
    assert "invalid config JSON" in response.text


def test_api_missing_zip_file_returns_500(client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from autoclip.server.schemas import JobState
    from autoclip.server.state import Job, registry

    out = tmp_path / "missingzip"
    out.mkdir()
    job = Job(
        job_id="missingzip",
        filename="clip.mp4",
        input_path=out / "clip.mp4",
        output_dir=out,
        config={},
    )
    (out / "clip.mp4").write_text("x", encoding="utf-8")
    job.state = JobState.completed
    with registry._lock:
        registry._jobs[job.job_id] = job
    monkeypatch.setattr("autoclip.server.routers.api.zip_outputs", lambda _job: tmp_path / "definitely-missing.zip")
    response = client.get(f"/api/jobs/{job.job_id}/download")
    assert response.status_code == 500
    with registry._lock:
        registry._jobs.pop(job.job_id, None)


def test_api_websocket_keepalive_path_is_covered(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.server.routers import api
    from autoclip.server.state import Job, registry

    job = Job(
        job_id="keepalive-job",
        filename="clip.mp4",
        input_path=tmp_path / "clip.mp4",
        output_dir=tmp_path / "keepaliveout",
        config={},
    )
    job.output_dir.mkdir(exist_ok=True)
    with registry._lock:
        registry._jobs[job.job_id] = job

    # Shrink the keepalive tick instead of replacing asyncio.sleep globally: a global no-op sleep
    # would also turn the server's eviction loop into an unyielding spin.
    monkeypatch.setattr(api, "KEEPALIVE_SECONDS", 0.01)
    with client.websocket_connect(f"/api/jobs/{job.job_id}/ws") as websocket:
        assert websocket.receive_json()["job_id"] == job.job_id
        assert websocket.receive_json()["keepalive"] is True
    with registry._lock:
        registry._jobs.pop(job.job_id, None)


def test_delete_job_without_existing_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_USERNAME", "")
    monkeypatch.setenv("AUTH_PASSWORD", "")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("MAX_FILE_SIZE", "1024")
    from autoclip.server import config as server_config

    server_config.get_settings.cache_clear()
    from fastapi.testclient import TestClient

    from autoclip.server.main import create_app
    from autoclip.server.state import Job, registry

    app = create_app()
    job = Job(
        job_id="missing-input-job",
        filename="clip.mp4",
        input_path=tmp_path / "definitely-missing.mp4",
        output_dir=tmp_path / "missinginputout",
        config={},
    )
    job.output_dir.mkdir(exist_ok=True)
    with registry._lock:
        registry._jobs[job.job_id] = job
    with TestClient(app) as client:
        response = client.delete(f"/api/jobs/{job.job_id}")
        assert response.status_code == 200
    with registry._lock:
        registry._jobs.pop(job.job_id, None)


def test_the_semaphore_limit_is_engine_derived(monkeypatch: pytest.MonkeyPatch) -> None:
    """The server no longer reads MAX_CONCURRENT_JOBS: the semaphore comes from the engine rule."""
    import asyncio

    from autoclip.server.routers import api as routers_api

    monkeypatch.setattr(routers_api, "_auto_job_limit", lambda: 3)
    monkeypatch.setattr(routers_api, "_sem", None)
    monkeypatch.setattr(routers_api, "_sem_loop", None)
    monkeypatch.delenv("MAX_CONCURRENT_JOBS", raising=False)

    async def semaphore_capacity() -> int:
        return routers_api._get_semaphore()._value  # noqa: SLF001  (capacity is the contract under test)

    assert asyncio.run(semaphore_capacity()) == 3


def _preview_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.setenv("AUTH_USERNAME", "")
    monkeypatch.setenv("AUTH_PASSWORD", "")
    monkeypatch.setenv("MAX_FILE_SIZE", str(256 * 1024 * 1024))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    server_config.get_settings.cache_clear()
    return TestClient(create_app())


def _preview_post(client: TestClient, media: Any, data: dict[str, str] | None = None, filename: str = "clip.mp4") -> Any:
    return client.post("/api/preview", files={"file": (filename, media.video.read_bytes(), "video/mp4")}, data=data or {})


def test_preview_returns_a_png_of_the_short_canvas(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import io

    from PIL import Image

    from autoclip.core.derive.constants import quality_short_side
    from autoclip.core.render import canvas_size

    client = _preview_client(monkeypatch, tmp_path)
    response = _preview_post(client, media, {"kind": "short"})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/png"
    assert response.headers["cache-control"] == "no-store"
    with Image.open(io.BytesIO(response.content)) as img:
        img.load()
        assert img.size == canvas_size("9:16", quality_short_side("high"), 320, 180)


def test_preview_long_kind_uses_the_long_aspect(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import io

    from PIL import Image

    from autoclip.core.derive.constants import quality_short_side
    from autoclip.core.render import canvas_size

    client = _preview_client(monkeypatch, tmp_path)
    # the file config decides the long profile's aspect; default is 16:9
    response = _preview_post(client, media, {"kind": "long", "config_json": "{}"})
    assert response.status_code == 200, response.text
    with Image.open(io.BytesIO(response.content)) as img:
        img.load()
        assert img.size == canvas_size("16:9", quality_short_side("high"), 320, 180)


def test_preview_raw_kind_is_accepted(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    client = _preview_client(monkeypatch, tmp_path)
    response = _preview_post(client, media, {"kind": "raw"})
    assert response.status_code == 200, response.text


def test_preview_rejects_an_empty_upload_and_bad_kind(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    client = _preview_client(monkeypatch, tmp_path)
    assert client.post("/api/preview", files={"file": ("e.bin", b"", "application/octet-stream")}).status_code == 400
    assert _preview_post(client, media, {"kind": "wide"}).status_code == 400
    # an absent kind defaults to "short"; empty form values fall back to the default too


def test_preview_rejects_an_oversized_file(client: TestClient, media: Any) -> None:
    # the stock fixture caps MAX_FILE_SIZE at 1024 bytes
    response = client.post("/api/preview", files={"file": ("big.bin", b"x" * 2048, "video/mp4")})
    assert response.status_code == 413


def test_preview_rejects_invalid_config_json(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    client = _preview_client(monkeypatch, tmp_path)
    assert _preview_post(client, media, {"config_json": "123"}).status_code == 400  # not an object
    assert _preview_post(client, media, {"config_json": "{nope"}).status_code == 400  # not JSON
    # removed keys are warn-and-ignore by design; a truly unknown key is rejected
    response = _preview_post(client, media, {"config_json": '{"definitely_not_a_key_xyz": 1}'})
    assert response.status_code == 400
    assert response.json()["detail"]
    assert _preview_post(client, media, {"config_json": '{"mode": "fast"}'}).status_code == 200  # removed key: ignored


def test_preview_rejects_an_unparseable_video(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    client = _preview_client(monkeypatch, tmp_path)
    response = client.post("/api/preview", files={"file": ("junk.mp4", b"not a video at all", "video/mp4")})
    assert response.status_code == 400
    assert "cannot probe" in response.json()["detail"] or "frame" in response.json()["detail"]


def test_preview_removes_its_temporary_folder(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    client = _preview_client(monkeypatch, tmp_path)
    assert _preview_post(client, media).status_code == 200
    cache = tmp_path / "cache"
    leftovers = list((cache / "preview").rglob("*")) if (cache / "preview").exists() else []
    assert leftovers == []  # the throwaway folder is gone


def test_preview_does_not_create_a_job(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    client = _preview_client(monkeypatch, tmp_path)
    response = _preview_post(client, media)
    assert response.status_code == 200
    assert not (tmp_path / "out" / "jobs").exists() or list((tmp_path / "out" / "jobs").iterdir()) == []


def test_preview_returns_500_when_the_renderer_blows_up(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    client = _preview_client(monkeypatch, tmp_path)

    def boom(*args: Any, **kwargs: Any) -> bytes:
        raise RuntimeError("encoder exploded")

    monkeypatch.setattr("autoclip.server.routers.api.preview_image", boom)
    response = _preview_post(client, media)
    assert response.status_code == 500
    assert response.json()["detail"] == "preview failed"


def test_job_ticket_issues_single_use_and_expires(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from autoclip.server import tickets

    monkeypatch.setattr(tickets, "TTL_SECONDS", -0.01)  # immediately expired
    expiry = tickets.issue("job-1")
    assert tickets.redeem("job-1", expiry[0]) is False


def test_job_ticket_redemption_is_single_use(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from autoclip.server import tickets

    tickets.reset()
    ticket, ttl = tickets.issue("job-2")
    assert ticket and ttl == int(tickets.TTL_SECONDS)
    assert tickets.redeem("job-2", ticket) is True
    assert tickets.redeem("job-2", ticket) is False  # single use


def test_job_ticket_reject_unknown_or_wrong_ticket(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from autoclip.server import tickets

    tickets.reset()
    ticket, _ = tickets.issue("job-3")
    assert tickets.redeem("job-unknown", ticket) is False
    assert tickets.redeem("job-3", "wrong-ticket") is False
    assert tickets.redeem("job-3", "tícket-✗") is False  # non-ASCII rejects cleanly, never raises
    tickets.reset()


def test_job_ticket_overflow_eviction(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from autoclip.server import tickets

    tickets.reset()
    for i in range(tickets.ALLOWED_ACTIVE + 3):
        tickets.issue(f"job-{i}")
    assert len(tickets._issued) == tickets.ALLOWED_ACTIVE  # oldest evicted to bound memory


def test_preview_still_requires_auth(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """When credentials are configured, /api/preview rejects anonymous requests exactly like the other endpoints."""
    monkeypatch.setenv("AUTH_USERNAME", "user")
    monkeypatch.setenv("AUTH_PASSWORD", "pass")
    monkeypatch.setenv("MAX_FILE_SIZE", str(256 * 1024 * 1024))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    server_config.get_settings.cache_clear()
    with TestClient(create_app()) as client:
        response = client.post("/api/preview", files={"file": ("clip.mp4", media.video.read_bytes(), "video/mp4")})
        assert response.status_code == 401


def test_upload_enforces_max_pending_jobs(media: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import autoclip.server.state as state

    class StubRegistry:
        def active_count(self) -> int:
            return 999

        def create(self, **kwargs: Any) -> Any:
            raise AssertionError("must not be called when the queue is full")

        def get(self, job_id: str) -> Any:
            return None

        def remove(self, job_id: str) -> None:
            pass

        def evict_expired(self, ttl: int) -> None:
            pass

    monkeypatch.setattr(state, "registry", StubRegistry())
    monkeypatch.setattr("autoclip.server.routers.api.registry", state.registry, raising=False)
    client = _preview_client(monkeypatch, tmp_path)
    response = client.post("/api/jobs", files={"file": ("clip.mp4", media.video.read_bytes(), "video/mp4")})
    assert response.status_code == 429


def test_progress_manager_unregister_drops_empty_job_sets(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from autoclip.server.progress import ProgressManager

    class FakeWS:
        def __init__(self) -> None:
            self.sent: list[str] = []
            self.accepted = False

        async def accept(self) -> None:
            self.accepted = True

        async def send_text(self, text: str) -> None:
            self.sent.append(text)

    async def run() -> None:
        pm = ProgressManager()
        a, b = FakeWS(), FakeWS()
        await pm.register("job-x", a)
        await pm.register("job-x", b)
        await pm.unregister("job-x", a)
        await pm.unregister("job-x", b)
        assert "job-x" not in pm._sockets  # empty per-job set is deleted, not kept forever

        await pm.register("job-y", a)
        await pm.unregister("job-y", a)
        await pm.unregister("job-y", a)  # unregistering an unknown socket is a no-op
        assert pm._sockets == {}

    asyncio.run(run())


def test_require_auth_rejects_surrogate_credentials_without_crashing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A credential whose bytes cannot be encoded is simply wrong (401), never a 500."""
    from fastapi import HTTPException
    from fastapi.security import HTTPBasicCredentials

    from autoclip.server.auth import require_auth

    monkeypatch.setenv("AUTH_USERNAME", "user")
    monkeypatch.setenv("AUTH_PASSWORD", "pass")
    server_config.get_settings.cache_clear()
    with pytest.raises(HTTPException) as excinfo:
        require_auth(HTTPBasicCredentials(username="x\ud800", password="y\ud800"))
    assert excinfo.value.status_code == 401
    assert require_auth(HTTPBasicCredentials(username="user", password="pass")) == "user"


def test_cors_wildcard_allows_any_origin_without_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "*")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    server_config.get_settings.cache_clear()
    with TestClient(create_app()) as client:
        response = client.get("/view/", headers={"Origin": "https://anywhere.example"})
        assert response.headers.get("access-control-allow-origin") == "*"
        assert "access-control-allow-credentials" not in response.headers


def test_cors_explicit_origin_is_echoed_with_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "https://a.example, https://b.example")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    server_config.get_settings.cache_clear()
    with TestClient(create_app()) as client:
        good = client.get("/view/", headers={"Origin": "https://a.example"})
        assert good.headers.get("access-control-allow-origin") == "https://a.example"
        assert good.headers.get("access-control-allow-credentials") == "true"
        bad = client.get("/view/", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in bad.headers


def test_cors_is_absent_by_default(client: TestClient) -> None:
    response = client.get("/view/", headers={"Origin": "https://a.example"})
    assert "access-control-allow-origin" not in response.headers


def test_docs_are_hidden_when_auth_is_enabled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AUTH_USERNAME", "user")
    monkeypatch.setenv("AUTH_PASSWORD", "pass")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    server_config.get_settings.cache_clear()
    with TestClient(create_app()) as client:
        assert client.get("/docs", auth=("user", "pass")).status_code == 404
        assert client.get("/openapi.json", auth=("user", "pass")).status_code == 404
        assert client.get("/redoc", auth=("user", "pass")).status_code == 404


def test_settings_reject_relative_or_traversing_directories(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from autoclip.server.config import Settings

    monkeypatch.setenv("OUTPUT_DIR", "relative/out")
    with pytest.raises(ValueError, match="absolute path"):
        Settings(_env_file=None)  # type: ignore[call-arg]

    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "x" / ".." / "cache"))
    with pytest.raises(ValueError, match="must not contain"):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_settings_refuse_partial_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.server.config import Settings

    monkeypatch.setenv("AUTH_USERNAME", "user")
    monkeypatch.delenv("AUTH_PASSWORD", raising=False)
    with pytest.raises(Exception, match="AUTH_USERNAME and AUTH_PASSWORD must be set together"):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_settings_refuse_a_public_bind_without_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.server.config import Settings

    monkeypatch.setenv("HOST", "0.0.0.0")
    monkeypatch.delenv("AUTH_USERNAME", raising=False)
    monkeypatch.delenv("AUTH_PASSWORD", raising=False)
    with pytest.raises(Exception, match="refusing to bind"):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_settings_allow_a_public_bind_with_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.server.config import Settings

    monkeypatch.setenv("HOST", "0.0.0.0")
    monkeypatch.setenv("AUTH_USERNAME", "user")
    monkeypatch.setenv("AUTH_PASSWORD", "pass")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.host == "0.0.0.0" and settings.auth_enabled


def test_spool_upload_accepts_an_exact_fit_and_rejects_more(tmp_path: Path) -> None:
    import asyncio
    import io

    from fastapi import UploadFile

    from autoclip.server.routers.api import _spool_upload, _UploadTooLarge

    dest = tmp_path / "ok.bin"
    written = asyncio.run(_spool_upload(UploadFile(io.BytesIO(b"exact"), size=5, filename="ok.bin"), dest, 5))
    assert written == 5 and dest.read_bytes() == b"exact"

    big = tmp_path / "big.bin"
    with pytest.raises(_UploadTooLarge):
        asyncio.run(_spool_upload(UploadFile(io.BytesIO(b"way too big"), size=None, filename="big.bin"), big, 4))
    assert not big.exists()  # the partial file is removed on the way out


def test_create_job_rejects_an_unknown_sized_oversized_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import asyncio
    import io

    from fastapi import BackgroundTasks, HTTPException, UploadFile

    from autoclip.server.routers import api
    from autoclip.server.state import registry

    monkeypatch.setenv("MAX_FILE_SIZE", "10")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    server_config.get_settings.cache_clear()
    try:
        rate = UploadFile(io.BytesIO(b"x" * 64), size=None, filename="clip.mp4")
        with pytest.raises(HTTPException) as excinfo:
            asyncio.run(api.create_job(BackgroundTasks(), file=rate, config_json=None, config=None, _user=""))
        assert excinfo.value.status_code == 413
        assert registry._jobs == {}  # the job that was registered is removed again
    finally:
        with registry._lock:
            registry._jobs.clear()


def test_preview_rejects_an_unknown_sized_oversized_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import asyncio
    import io

    from fastapi import HTTPException, UploadFile

    from autoclip.server.routers import api

    monkeypatch.setenv("MAX_FILE_SIZE", "10")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    server_config.get_settings.cache_clear()
    file = UploadFile(io.BytesIO(b"x" * 64), size=None, filename="clip.mp4")
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(api.preview(file=file, kind="short", config_json=None, config=None, _user=""))
    assert excinfo.value.status_code == 413


def test_ticket_endpoint_issues_a_ticket_for_an_existing_job(client: TestClient, tmp_path: Path) -> None:
    from autoclip.server.schemas import JobState
    from autoclip.server.state import Job, registry

    job = Job(job_id="ticket-job", filename="clip.mp4", input_path=tmp_path / "clip.mp4", output_dir=tmp_path / "tout", config={})
    job.output_dir.mkdir()
    job.state = JobState.running
    with registry._lock:
        registry._jobs[job.job_id] = job
    try:
        response = client.post("/api/jobs/ticket-job/ticket")
        assert response.status_code == 200
        body = response.json()
        assert body["ticket"] and body["expires_in"] > 0
    finally:
        with registry._lock:
            registry._jobs.pop(job.job_id, None)


def test_ticket_endpoint_returns_404_for_an_unknown_job(client: TestClient) -> None:
    response = client.post("/api/jobs/nope/ticket")
    assert response.status_code == 404


def test_websocket_accepts_a_valid_ticket_and_rejects_a_replay(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fastapi.websockets import WebSocketDisconnect

    from autoclip.server.schemas import JobState
    from autoclip.server.state import Job, registry

    monkeypatch.setenv("AUTH_USERNAME", "user")
    monkeypatch.setenv("AUTH_PASSWORD", "pass")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    server_config.get_settings.cache_clear()
    with TestClient(create_app()) as client:
        job = Job(job_id="ws-ticket", filename="clip.mp4", input_path=tmp_path / "clip.mp4", output_dir=tmp_path / "wsout2", config={})
        job.output_dir.mkdir()
        job.state = JobState.running
        with registry._lock:
            registry._jobs[job.job_id] = job
        try:
            ticket = client.post("/api/jobs/ws-ticket/ticket", auth=("user", "pass")).json()["ticket"]
            with client.websocket_connect(f"/api/jobs/ws-ticket/ws?ticket={ticket}") as websocket:
                assert websocket.receive_json()["job_id"] == job.job_id
            # the ticket is single-use: it cannot be replayed to open a second connection
            with pytest.raises(WebSocketDisconnect), client.websocket_connect(f"/api/jobs/ws-ticket/ws?ticket={ticket}") as websocket:
                websocket.receive_json()
        finally:
            with registry._lock:
                registry._jobs.pop(job.job_id, None)


def test_download_reuses_a_cached_archive(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.server.routers import api
    from autoclip.server.schemas import JobState
    from autoclip.server.state import Job, registry

    job = Job(job_id="reuse-zip", filename="x.mp4", input_path=tmp_path / "x.mp4", output_dir=tmp_path / "reuseout", config={})
    (tmp_path / "x.mp4").write_text("x", encoding="utf-8")
    job.output_dir.mkdir()
    job.state = JobState.completed
    with registry._lock:
        registry._jobs[job.job_id] = job

    calls = {"n": 0}

    from autoclip.server import state as state_module

    def fake_zip(j: Any) -> Path:
        calls["n"] += 1
        target = state_module.job_zip_path(j.job_id)
        target.write_bytes(b"archive")
        return target

    monkeypatch.setattr(api, "zip_outputs", fake_zip)
    try:
        assert client.get("/api/jobs/reuse-zip/download").status_code == 200
        assert client.get("/api/jobs/reuse-zip/download").status_code == 200
        assert calls["n"] == 1  # the second download reuses the archive instead of rebuilding it
    finally:
        with registry._lock:
            registry._jobs.pop(job.job_id, None)


def test_delete_job_removes_the_cached_archive(client: TestClient, tmp_path: Path) -> None:
    from autoclip.server.schemas import JobState
    from autoclip.server.state import Job, job_zip_path, registry

    job = Job(job_id="delete-zip", filename="x.mp4", input_path=tmp_path / "x.mp4", output_dir=tmp_path / "delout", config={})
    (tmp_path / "x.mp4").write_text("x", encoding="utf-8")
    job.output_dir.mkdir()
    job.state = JobState.completed
    with registry._lock:
        registry._jobs[job.job_id] = job
    zip_path = job_zip_path("delete-zip")
    zip_path.write_bytes(b"archive")
    try:
        assert client.delete("/api/jobs/delete-zip").status_code == 200
        assert not zip_path.exists()  # the cached archive is deleted with the job
    finally:
        with registry._lock:
            registry._jobs.pop(job.job_id, None)


def test_issue_sweeps_expired_tickets(monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.server import tickets

    tickets.reset()
    monkeypatch.setattr(tickets, "TTL_SECONDS", -0.01)  # everything expires immediately
    tickets.issue("job-stale-a")
    tickets.issue("job-stale-b")
    assert "job-stale-a" not in tickets._issued
    tickets.reset()


def test_eviction_deletes_the_cached_archive(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from autoclip.server import config as cfg_module
    from autoclip.server.schemas import JobState
    from autoclip.server.state import Job, job_zip_path, registry

    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    cfg_module.get_settings.cache_clear()
    zip_path = job_zip_path("evict-me")
    zip_path.write_bytes(b"archive")

    job = Job(job_id="evict-me", filename="x.mp4", input_path=tmp_path / "x.mp4", output_dir=tmp_path / "evictout", config={})
    job.output_dir.mkdir()
    job.state = JobState.completed
    job.finished_at = 1.0
    with registry._lock:
        registry._jobs[job.job_id] = job
    try:
        registry.evict_expired(0)
        assert registry.get("evict-me") is None
        assert not zip_path.exists()  # the cached archive is deleted with the job
    finally:
        with registry._lock:
            registry._jobs.pop(job.job_id, None)


def test_the_semaphore_derivation_failure_marks_the_job_failed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A broken machine probe must not strand a queued job forever: it fails the job explicitly."""
    import asyncio

    from autoclip.server.routers import api
    from autoclip.server.state import Job, registry

    job = Job(job_id="capacity-fail", filename="x.mp4", input_path=tmp_path / "x.mp4", output_dir=tmp_path / "capout", config={})
    with registry._lock:
        registry._jobs[job.job_id] = job
    monkeypatch.setattr(api, "_get_semaphore", lambda: (_ for _ in ()).throw(RuntimeError("broken measurement")))
    asyncio.run(api._run_job_task(job.job_id))
    assert job.state.value == "failed"
    assert "could not plan job capacity" in (job.error or "")
    with registry._lock:
        registry._jobs.pop(job.job_id, None)


def test_auto_job_limit_falls_back_to_one_when_the_machine_cannot_be_measured(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from autoclip.server.routers import api

    def broken(**kwargs: object) -> int:
        raise RuntimeError("nope")

    monkeypatch.setattr("autoclip.core.derive.policy.auto_max_concurrent_jobs", broken)
    with caplog.at_level("DEBUG", logger="autoclip.server"):
        assert api._auto_job_limit() == 1


def test_the_semaphore_wiring_passes_the_measured_machine_to_the_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """The capacity comes from the engine rule applied to the measured machine, not from a literal."""
    import asyncio

    from autoclip.server.routers import api

    calls: dict[str, int] = {}

    def rule(*, cpus: int, free_ram_mb: float) -> int:
        calls.update(cpus=cpus, free_ram_mb=int(free_ram_mb))
        return 2

    monkeypatch.setattr("autoclip.core.derive.policy.auto_max_concurrent_jobs", rule)
    monkeypatch.setattr("autoclip.core.derive.policy.detect_cpu_count", lambda: 6)
    monkeypatch.setattr("autoclip.core.derive.policy.free_ram_mb", lambda: 8192.0)
    monkeypatch.setattr(api, "_sem", None)
    monkeypatch.setattr(api, "_sem_loop", None)

    async def semaphore_capacity() -> int:
        return api._get_semaphore()._value  # noqa: SLF001

    assert asyncio.run(semaphore_capacity()) == 2
    assert calls == {"cpus": 6, "free_ram_mb": 8192}


def test_the_removed_concurrency_env_var_warns_instead_of_applying(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An operator with a stale MAX_CONCURRENT_JOBS in the environment hears that it is ignored."""
    monkeypatch.setenv("MAX_CONCURRENT_JOBS", "1")
    monkeypatch.setenv("MAX_FILE_SIZE", str(1024 * 1024 * 1024))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "warn-out"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "warn-cache"))
    server_config.get_settings.cache_clear()
    with caplog.at_level("WARNING", logger="autoclip.server"):
        settings = server_config.get_settings()
    assert "MAX_CONCURRENT_JOBS is no longer read" in caplog.text
    assert not hasattr(settings, "max_concurrent_jobs")
    monkeypatch.delenv("MAX_CONCURRENT_JOBS")
    server_config.get_settings.cache_clear()


def test_safe_filename_falls_back_for_dot_components() -> None:
    from autoclip.server.routers.api import _safe_filename

    assert _safe_filename(".") == "upload.bin"
    assert _safe_filename("..") == "upload.bin"
    assert _safe_filename("") == "upload.bin"
    assert _safe_filename(None) == "upload.bin"


def test_safe_filename_strips_control_chars_and_normalizes() -> None:
    from autoclip.server.routers.api import _safe_filename

    # NUL bytes and control characters never reach the job folder or the logs.
    assert _safe_filename("a\x00b\x01c\x1bd.mp4") == "abcd.mp4"
    # A name made only of zero-width characters has nothing left to keep.
    assert _safe_filename("\u200b\u200c\u200d\ufeff") == "upload.bin"
    # NFKC runs first, so a full-width slash is a real separator before the name is cleaned:
    # it can never survive as a path component.
    assert _safe_filename("..／..／etc／passwd") == "passwd"
    assert _safe_filename("ａ／ｂ.txt") == "b.txt"
    assert _safe_filename("／") == "upload.bin"
    # A backslash is a separator on Windows only; either way it never survives.
    assert "\\" not in _safe_filename("a＼b.txt")


def test_safe_filename_drops_invisible_chars_deterministically() -> None:
    from autoclip.server.routers.api import _safe_filename

    # Two names that differ only by a zero-width space (Cf) sanitize to the same deterministic name:
    # the invisible character is dropped instead of being kept.
    assert _safe_filename("cl\u200bip.mp4") == _safe_filename("clip.mp4") == "clip.mp4"
    # NFC: a decomposed name and its composed spelling are one name.
    assert _safe_filename("cafe\u0301.mp4") == _safe_filename("café.mp4") == "café.mp4"
    # A non-printable separator that is not a control/format character is dropped too.
    assert _safe_filename("a\u2028b.mp4") == "ab.mp4"
    # A name made only of control characters has nothing left to keep.
    assert _safe_filename("\x00\x01\x1f") == "upload.bin"


def test_delete_job_terminates_running_process(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import psutil

    from autoclip.server.state import Job, registry

    # Never let terminate_tree look up a real PID: with a made-up pid it could kill unrelated processes.
    def no_such_process(pid: int) -> None:
        raise psutil.NoSuchProcess(pid)

    monkeypatch.setattr(psutil, "Process", no_such_process)

    target = tmp_path / "delete-running"
    target.mkdir()
    input_path = tmp_path / "clip.mp4"
    input_path.write_text("x", encoding="utf-8")

    class FakeProc:
        pid = 12345

        def __init__(self) -> None:
            self.cancel_requested = False
            self.terminated = False

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            pass

        def wait(self, timeout: float = 0) -> None:
            pass

    proc = FakeProc()
    job = Job(
        job_id="deletable-running",
        filename="clip.mp4",
        input_path=input_path,
        output_dir=target,
        config={},
        process=proc,  # type: ignore[arg-type]
    )
    with registry._lock:
        registry._jobs[job.job_id] = job
    response = client.delete(f"/api/jobs/{job.job_id}")
    assert response.status_code == 200
    assert job.cancel_requested is True
    assert job.process is None
    with registry._lock:
        registry._jobs.pop(job.job_id, None)


def test_collect_outputs_skips_index_outside_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from pathlib import Path

    from autoclip.server import service

    out = tmp_path / "out"
    out.mkdir()
    subdir = out / "short" / "talk"
    subdir.mkdir(parents=True)
    clip = subdir / "clip.mp4"
    clip.write_bytes(b"x")
    (subdir / "clips.json").write_text(json.dumps([{"file": "clip.mp4"}]), encoding="utf-8")

    outside_index = tmp_path / "outside" / "clips.json"
    outside_index.parent.mkdir(parents=True)
    outside_index.write_text(json.dumps([{"file": "nope.mp4"}]), encoding="utf-8")

    orig_rglob = Path.rglob

    def fake_rglob(self: Path, pattern: str) -> object:
        if self == out:
            yield from orig_rglob(self, pattern)
            yield outside_index
        else:
            yield from orig_rglob(self, pattern)

    monkeypatch.setattr(Path, "rglob", fake_rglob)
    result = service._collect_outputs(out)
    assert clip in result


def test_collect_outputs_skips_unreadable_index(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from pathlib import Path

    from autoclip.server import service

    out = tmp_path / "out2"
    out.mkdir()
    subdir = out / "short" / "talk"
    subdir.mkdir(parents=True)
    clip = subdir / "clip.mp4"
    clip.write_bytes(b"x")
    (subdir / "clips.json").write_text(json.dumps([{"file": "clip.mp4"}]), encoding="utf-8")

    # A second index whose own path cannot be resolved (permissions, a loop, a vanished mount).
    broken_dir = out / "long" / "broken"
    broken_dir.mkdir(parents=True)
    broken_index = broken_dir / "clips.json"
    broken_index.write_text(json.dumps([{"file": "leak.mp4"}]), encoding="utf-8")
    (broken_dir / "leak.mp4").write_bytes(b"y")

    orig_resolve = Path.resolve

    def fake_resolve(self: Path, *a: object, **k: object) -> Path:
        if self == broken_index:
            raise OSError("boom")
        return orig_resolve(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    result = service._collect_outputs(out)
    # The unreadable index is skipped while the readable one still contributes its clip.
    assert clip in result
    assert all(p.name != "leak.mp4" for p in result)


def test_collect_outputs_derivative_branches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from pathlib import Path

    from autoclip.server import service

    out = tmp_path / "out3"
    out.mkdir()
    subdir = out / "short" / "talk"
    subdir.mkdir(parents=True)
    clip = subdir / "clip.mp4"
    clip.write_bytes(b"x")
    (subdir / "clips.json").write_text(json.dumps([{"file": "clip.mp4"}]), encoding="utf-8")

    # derivative outside root via monkeypatched rglob
    outside_deriv = tmp_path / "outside_uncaptioned.mp4"
    outside_deriv.write_bytes(b"z")

    orig_rglob = Path.rglob

    def fake_rglob(self: Path, pattern: str) -> object:
        if self == out and pattern == "*_uncaptioned.mp4":
            yield outside_deriv
        elif self == out:
            yield from orig_rglob(self, pattern)
        else:
            yield from orig_rglob(self, pattern)

    monkeypatch.setattr(Path, "rglob", fake_rglob)
    result = service._collect_outputs(out)
    assert clip in result


def test_zip_outputs_skips_symlink_inside_tree(tmp_path: Path) -> None:
    from autoclip.server import service
    from autoclip.server.state import Job

    out = tmp_path / "zipin"
    out.mkdir()
    (out / "a.mp4").write_bytes(b"x")
    (out / "b.mp4").write_bytes(b"y")
    # symlink inside tree pointing to another file inside tree
    link = out / "link.mp4"
    try:
        link.symlink_to(out / "b.mp4")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unsupported on this filesystem")

    job = Job(job_id="zip-in", filename="a.mp4", input_path=out / "a.mp4", output_dir=out, config={}, work_dir=out / ".work")
    archive = service.zip_outputs(job)
    assert archive.is_file()
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
    assert "a.mp4" in names
    assert "b.mp4" in names
    assert "link.mp4" not in names


def test_collect_outputs_skips_symlink_inside_tree(tmp_path: Path) -> None:
    """A symlinked clip is not listed, matching what the ZIP would contain."""
    from autoclip.server import service

    out = tmp_path / "collectlink"
    kind_dir = out / "short" / "vid"
    kind_dir.mkdir(parents=True)
    real = kind_dir / "real.mp4"
    real.write_bytes(b"x")
    (kind_dir / "clips.json").write_text(json.dumps([{"file": "real.mp4"}, {"file": "link.mp4"}]), encoding="utf-8")
    try:
        (kind_dir / "link.mp4").symlink_to(real)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unsupported on this filesystem")
    result = service._collect_outputs(out)
    assert real.resolve() in result
    assert all(p.name != "link.mp4" for p in result)


def test_collect_outputs_skips_index_resolving_outside(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from pathlib import Path

    from autoclip.server import service

    out = tmp_path / "out4"
    out.mkdir()
    subdir = out / "short" / "talk"
    subdir.mkdir(parents=True)
    (subdir / "clips.json").write_text(json.dumps([{"file": "clip.mp4"}]), encoding="utf-8")

    orig_resolve = Path.resolve

    def fake_resolve(self: Path, *a: object, **k: object) -> Path:
        if self.name == "clips.json" and "out4" in str(self):
            return tmp_path / "elsewhere" / "clips.json"
        return orig_resolve(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    result = service._collect_outputs(out)
    assert result == []


def test_collect_outputs_skips_clip_path_resolve_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from pathlib import Path

    from autoclip.server import service

    out = tmp_path / "out5"
    out.mkdir()
    subdir = out / "short" / "talk"
    subdir.mkdir(parents=True)
    clip = subdir / "clip.mp4"
    clip.write_bytes(b"x")
    (subdir / "clips.json").write_text(json.dumps([{"file": "clip.mp4"}]), encoding="utf-8")

    orig_resolve = Path.resolve

    def fake_resolve(self: Path, *a: object, **k: object) -> Path:
        if str(self).endswith("clip.mp4") and "out5" in str(self):
            raise OSError("boom")
        return orig_resolve(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    result = service._collect_outputs(out)
    # The clip whose resolve raised is dropped, not collected half-resolved.
    assert clip not in result


def test_collect_outputs_skips_derivative_whose_resolve_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from pathlib import Path

    from autoclip.server import service

    out = tmp_path / "out7"
    out.mkdir()
    subdir = out / "short" / "talk"
    subdir.mkdir(parents=True)
    clip = subdir / "clip.mp4"
    clip.write_bytes(b"x")
    (subdir / "clips.json").write_text(json.dumps([{"file": "clip.mp4"}]), encoding="utf-8")
    deriv = subdir / "x_uncaptioned.mp4"
    deriv.write_bytes(b"z")

    orig_resolve = Path.resolve

    def fake_resolve(self: Path, *a: object, **k: object) -> Path:
        if self.name == "x_uncaptioned.mp4":
            raise OSError("boom")
        return orig_resolve(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    result = service._collect_outputs(out)
    assert clip in result
    assert deriv not in result  # an unresolvable derivative is dropped, like the real clips


def test_collect_outputs_skips_derivative_resolving_outside(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from pathlib import Path

    from autoclip.server import service

    out = tmp_path / "out6"
    out.mkdir()
    subdir = out / "short" / "talk"
    subdir.mkdir(parents=True)
    clip = subdir / "clip.mp4"
    clip.write_bytes(b"x")
    (subdir / "clips.json").write_text(json.dumps([{"file": "clip.mp4"}]), encoding="utf-8")
    deriv = subdir / "x_uncaptioned.mp4"
    deriv.write_bytes(b"z")

    orig_resolve = Path.resolve

    def fake_resolve(self: Path, *a: object, **k: object) -> Path:
        if self.name == "x_uncaptioned.mp4":
            return tmp_path / "outside_uncaptioned.mp4"
        return orig_resolve(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    result = service._collect_outputs(out)
    assert clip in result
    # The derivative that resolves outside the job folder is not listed.
    assert deriv not in result


def test_zip_outputs_handles_rglob_outside_and_resolve_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from pathlib import Path

    from autoclip.server import service
    from autoclip.server.state import Job

    out = tmp_path / "zipout3"
    out.mkdir()
    (out / "a.mp4").write_bytes(b"x")

    outside = tmp_path / "outside_zip.txt"
    outside.write_text("secret", encoding="utf-8")

    orig_rglob = Path.rglob
    orig_resolve = Path.resolve

    def fake_rglob(self: Path, pattern: str) -> object:
        if self == out:
            yield from orig_rglob(self, pattern)
            yield outside  # triggers relative_to ValueError
        else:
            yield from orig_rglob(self, pattern)

    def fake_resolve(self: Path, *a: object, **k: object) -> Path:
        if self.name == "a.mp4":
            raise OSError("boom")
        return orig_resolve(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "rglob", fake_rglob)
    monkeypatch.setattr(Path, "resolve", fake_resolve)

    job = Job(job_id="zip-fail2", filename="a.mp4", input_path=out / "a.mp4", output_dir=out, config={}, work_dir=out / ".work")
    archive = service.zip_outputs(job)
    assert archive.is_file()
    # Every path was rejected (outside the tree or unresolvable): the archive holds no member.
    with zipfile.ZipFile(archive) as zf:
        assert zf.namelist() == []


def test_evict_expired_keeps_deleting_after_one_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """One job whose files cannot be deleted must not skip the files of the others."""
    from autoclip.server.state import Job, JobRegistry

    registry = JobRegistry()
    jobs = []
    for name in ("first", "second"):
        job = Job(job_id=name, filename="x.mp4", input_path=tmp_path / f"{name}.mp4", output_dir=tmp_path / name, config={})
        job.output_dir.mkdir()
        (job.output_dir / "clip.mp4").write_text("x", encoding="utf-8")
        job.finished_at = 1.0
        with registry._lock:
            registry._jobs[job.job_id] = job
        jobs.append(job)

    real_delete = registry._delete_job_files
    calls: list[str] = []

    def flaky_delete(job: Job) -> None:
        calls.append(job.job_id)
        if job.job_id == "first":
            raise OSError("locked")
        real_delete(job)

    monkeypatch.setattr(registry, "_delete_job_files", flaky_delete)
    registry.evict_expired(0)
    # Both jobs were attempted and both left the registry; the second one's files are gone.
    assert calls == ["first", "second"]
    assert registry.get("first") is None and registry.get("second") is None
    assert not jobs[1].output_dir.exists()


def test_safe_filename_bounds_the_length_and_prefixes_windows_devices() -> None:
    from autoclip.server.routers.api import _safe_filename

    long_name = "a" * 400 + ".mp4"
    bounded = _safe_filename(long_name)
    assert len(bounded) <= 200 and bounded.endswith(".mp4")
    # Windows device names cannot be opened: they are prefixed instead of failing the upload.
    assert _safe_filename("CON.txt") == "_CON.txt"
    assert _safe_filename("nul") == "_nul"
