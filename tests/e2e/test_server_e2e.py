"""End-to-end checks of the HTTP/WebSocket server with a real upload and a real render.

Opt in with ``AUTOCLIP_E2E_TESTS=1 pytest tests/e2e/test_server_e2e.py -m e2e --no-cov``. The server
runs as a real subprocess (``python -m autoclip.server``); the payload is the generated 40 s fixture
video, the config asks for one short clip, and the test drives the whole surface: the HTML page, the
multipart upload, the WebSocket progress stream, the JSON status, the ZIP download and the delete.

This is the only check that proves the server wiring against a real render - the unit suite uses
``TestClient`` and never leaves the process.
"""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
ws_client = pytest.importorskip("websockets.sync.client")

from autoclip.core.media import probe  # noqa: E402
from autoclip_mobile.api import Client, ServerError  # noqa: E402

from ..support import Media  # noqa: E402

pytestmark = [pytest.mark.e2e]

ROOT = Path(__file__).resolve().parents[2]
STARTUP_TIMEOUT = 60.0
JOB_TIMEOUT = 900.0


def _free_port() -> int:
    """A port the OS says is free right now (the server binds it a moment later)."""
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    """Encode a multipart/form-data body without a client library."""
    boundary = uuid.uuid4().hex
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    for name, (filename, data, content_type) in files.items():
        chunks.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode()
            + data
            + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _request(
    url: str, *, data: bytes | None = None, headers: dict[str, str] | None = None, method: str | None = None
) -> tuple[int, bytes, dict[str, str]]:
    """One HTTP request; an error status is returned, not raised."""
    request = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - fixed localhost URL
            return response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as error:
        return error.code, error.read(), dict(error.headers)


def _wait_until_ready(process: subprocess.Popen[str], base_url: str) -> None:
    """Poll ``/view/`` until the server answers (or fail with its output when it died)."""
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        if process.poll() is not None:
            output = process.stdout.read() if process.stdout is not None else ""
            raise AssertionError(f"the server exited with {process.returncode}:\n{output[-4000:]}")
        try:
            status, _, _ = _request(f"{base_url}/view/")
        except OSError:
            time.sleep(0.2)
            continue
        if status == 200:
            return
        time.sleep(0.2)
    raise AssertionError(f"the server did not answer on {base_url} within {STARTUP_TIMEOUT:.0f}s")


def _stub_whisper_packages(stubs: Path, marker: Path) -> None:
    """Write a faster-whisper stub package that records it was imported.

    The live server runs as a real subprocess, so the in-process ``install_stub_whisper``
    cannot reach it. Real ASR on the synthetic tone-burst fixture is environment-dependent
    (in this container tiny/small return zero segments, which makes the ZIP assertions
    meaningless), and ASR quality is not what this test proves — server wiring is. The stub
    therefore returns a few fixed segments spread over the 40 s fixture, and ``PYTHONPATH``
    puts it ahead of site-packages so no model is ever downloaded.
    """
    fw = stubs / "faster_whisper"
    fw.mkdir(parents=True)
    (fw / "__init__.py").write_text(
        "from types import SimpleNamespace\n"
        f"open({str(marker)!r}, 'w').write('stub')\n"
        "def _segments():\n"
        "    out = []\n"
        "    for start in (1.0, 6.0, 16.0, 26.0, 36.0):\n"
        "        out.append(SimpleNamespace(start=start, end=start + 2.0, text=' sentence',\n"
        "            words=[SimpleNamespace(start=start, end=start + 1.0, word=' sentence')]))\n"
        "    return out\n"
        "class WhisperModel:\n"
        "    def __init__(self, *a, **kw):\n"
        "        pass\n"
        "    def transcribe(self, audio, **options):\n"
        "        info = SimpleNamespace(language='en', language_probability=0.99, duration=40.0)\n"
        "        return iter(_segments()), info\n",
        encoding="utf-8",
    )
    (fw / "utils.py").write_text("def download_model(*a, **kw):\n    return None\n", encoding="utf-8")
    (stubs / "ctranslate2.py").write_text("def get_cuda_device_count():\n    return 0\n", encoding="utf-8")


@dataclass(frozen=True)
class LiveServer:
    """A server subprocess and the folders it writes."""

    port: int
    output_dir: Path
    cache_dir: Path
    process: subprocess.Popen[str]
    stub_marker: Path

    @property
    def base_url(self) -> str:
        """The HTTP origin of the server."""
        return f"http://127.0.0.1:{self.port}"

    @property
    def ws_origin(self) -> str:
        """The WebSocket origin of the server."""
        return f"ws://127.0.0.1:{self.port}"


@pytest.fixture(scope="module")
def live_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[LiveServer]:
    """Start the real server on a free port with isolated output/cache folders."""
    root = tmp_path_factory.mktemp("server")
    output_dir, cache_dir = root / "outputs", root / "cache"
    stubs = root / "stubs"
    stub_marker = root / "stub-was-used"
    _stub_whisper_packages(stubs, stub_marker)
    port = _free_port()
    env = os.environ.copy()
    env.update(
        {
            "HOST": "127.0.0.1",
            "PORT": str(port),
            "OUTPUT_DIR": str(output_dir),
            "CACHE_DIR": str(cache_dir),
            "AUTH_USERNAME": "",
            "AUTH_PASSWORD": "",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
            "AUTOCLIP_SKIP": "llm",  # keep the child away from any Ollama probe
        }
    )
    # Stub packages first: the child imports the stub faster-whisper, never the real one.
    env["PYTHONPATH"] = os.pathsep.join([str(stubs), str(ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    process = subprocess.Popen(
        [sys.executable, "-m", "autoclip.server"],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    server = LiveServer(port, output_dir, cache_dir, process, stub_marker)
    try:
        _wait_until_ready(process, server.base_url)
        yield server
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)
        if process.stdout is not None:
            process.stdout.close()


def _upload_config(media: Media) -> dict[str, Any]:
    """A fast, deterministic config for the fixture video (the server overrides input/output)."""
    return {"clips": {"preset": "shorts", "scenes": "best", "ranges": ["00:00:04-00:00:10"]}}


def _wait_for_completion(base_url: str, job_id: str) -> dict[str, Any]:
    """Poll the status endpoint until the job finishes (or the deadline passes)."""
    deadline = time.monotonic() + JOB_TIMEOUT
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        status, body, _ = _request(f"{base_url}/api/jobs/{job_id}")
        assert status == 200, (status, body[:2000])
        last = json.loads(body)
        if last["state"] in {"completed", "failed", "cancelled"}:
            return last
        time.sleep(0.25)
    raise AssertionError(f"job {job_id} did not finish within {JOB_TIMEOUT:.0f}s; last status: {last}")


def test_server_renders_an_uploaded_video(live_server: LiveServer, media: Media, tmp_path: Path) -> None:
    """Upload -> WebSocket progress -> JSON status -> ZIP download -> probe -> delete."""
    # The HTML front end is served next to the JSON API (no auth configured).
    status, page, _ = _request(f"{live_server.base_url}/view/")
    assert status == 200
    assert b"autoclip" in page.lower()

    config = _upload_config(media)
    body, content_type = _multipart(
        {"config_json": json.dumps(config)},
        {"file": (media.video.name, media.video.read_bytes(), "video/mp4")},
    )
    status, payload, _ = _request(f"{live_server.base_url}/api/jobs", data=body, headers={"Content-Type": content_type})
    assert status == 201, payload[:2000]
    created = json.loads(payload)
    job_id = created["job_id"]
    assert created["status_url"] == f"/api/jobs/{job_id}"
    assert created["ws_url"] == f"/api/jobs/{job_id}/ws"

    # The websocket sends the current state at once and then every progress event.
    steps: list[str] = []
    states: list[str] = []
    ws_url = f"{live_server.ws_origin}{created['ws_url']}"
    with ws_client.connect(ws_url, proxy=None, open_timeout=30, close_timeout=5) as websocket:
        while True:
            message = json.loads(websocket.recv(timeout=JOB_TIMEOUT))
            if message.get("keepalive"):
                continue
            assert message["job_id"] == job_id
            steps.append(str(message["step"]))
            states.append(str(message["state"]))
            if message["state"] in {"completed", "failed", "cancelled"}:
                break

    final = _wait_for_completion(live_server.base_url, job_id)
    assert final["state"] == "completed", final
    assert final["error"] is None, final
    assert final["percent"] == 100.0, final
    assert live_server.stub_marker.exists(), "the server child never imported the whisper stub"
    assert states[-1] == "completed", states
    # A client that connected while the job still ran must have seen intermediate progress; one that
    # connected after the render only gets the final snapshot (the API replays the current state).
    assert all(step for step in steps), steps
    if len(states) > 1:
        assert any(step not in {"queued", "starting", "completed"} for step in steps[1:-1]), steps
    assert final["outputs"] and final["outputs"][0]["name"].endswith(".mp4"), final

    status, detail, _ = _request(f"{live_server.base_url}/view/jobs/{job_id}")
    assert status == 200
    assert job_id.encode() in detail

    # The archive mirrors the output folder: the clips, their sidecars and the clips.json indexes.
    status, archive, _ = _request(f"{live_server.base_url}/api/jobs/{job_id}/download")
    assert status == 200, archive[:2000]
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        names = zf.namelist()
        clips = [name for name in names if name.endswith(".mp4")]
        short_clip = next((name for name in clips if name.startswith("short/")), None)
        assert short_clip is not None, names
        assert any(name.startswith("raw/") and name.endswith(".mp4") for name in clips), names
        assert any("_uncaptioned.mp4" in name for name in clips), names
        assert any(name.endswith(".srt") for name in names), names
        assert any(name.endswith(".jpg") for name in names), names
        assert any(name.endswith("clips.json") for name in names), names
        assert all(".work" not in Path(name).parts for name in names), names
        for name in names:
            target = tmp_path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(name))
    extracted = tmp_path / short_clip
    info = probe(extracted)
    assert info.width == 320, (info.width, info.height)
    assert 4.5 <= info.duration <= 10.5, info.duration
    rows = json.loads((extracted.parent / "clips.json").read_text(encoding="utf-8"))
    assert len(rows) == 1 and rows[0]["scene"] == "custom", rows  # ranges always render the custom scene

    # Deleting removes the job from the registry and its files from the disk.
    status, deleted, _ = _request(f"{live_server.base_url}/api/jobs/{job_id}", method="DELETE")
    assert status == 200, deleted[:2000]
    assert json.loads(deleted) == {"deleted": job_id}
    status, _, _ = _request(f"{live_server.base_url}/api/jobs/{job_id}")
    assert status == 404
    status, _, _ = _request(f"{live_server.base_url}/view/jobs/{job_id}")
    assert status == 404
    assert not (live_server.output_dir / "jobs" / job_id / "out").exists()
    leftovers = live_server.output_dir / "jobs" / job_id
    assert not leftovers.exists() or not any(leftovers.iterdir())


def test_the_mobile_client_round_trip(live_server: LiveServer, media: Media, tmp_path: Path) -> None:
    """The thin client's whole journey: submit -> poll -> download -> delete against the real server."""
    client = Client(live_server.base_url)
    config = {"clips": {"preset": "shorts", "scenes": "best", "ranges": ["00:00:04-00:00:10"]}}
    job_id = client.submit(media.video, config)

    deadline = time.monotonic() + JOB_TIMEOUT
    status = client.status(job_id)
    while not status.finished:
        assert time.monotonic() < deadline, f"job {job_id} still {status.state} after {JOB_TIMEOUT:.0f}s"
        time.sleep(0.25)
        status = client.status(job_id)
    assert status.state == "completed", status
    assert status.error is None, status
    assert status.outputs and all(name for name in status.outputs), status

    archive = client.download(job_id, tmp_path / "results.zip")
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
    assert any(name.endswith(".mp4") for name in names), names
    assert any(name.endswith("clips.json") for name in names), names

    client.delete(job_id)
    with pytest.raises(ServerError) as error:
        client.status(job_id)
    assert error.value.status == 404
