"""The mobile thin client of the server: URL handling, multipart framing and the HTTP calls.

The pure parts are tested directly; :class:`Client` runs against a real local HTTP server (the
same pattern as the LLM fixture), so the requests it really sends are checked, not mocked.
"""

from __future__ import annotations

import base64
import http.client
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from autoclip_mobile.api import (
    Client,
    Credentials,
    JobStatus,
    Multipart,
    ServerError,
    multipart,
    normalize_base_url,
    quote_header,
)

# -- pure helpers ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        ("192.168.1.10:8000", "http://192.168.1.10:8000"),
        ("  http://box.local:8000/ ", "http://box.local:8000"),
        ("https://clips.example.com/autoclip/", "https://clips.example.com/autoclip"),
        ("http://127.0.0.1:4000", "http://127.0.0.1:4000"),
    ],
)
def test_a_typed_address_becomes_an_http_url(typed: str, expected: str) -> None:
    assert normalize_base_url(typed) == expected


@pytest.mark.parametrize("typed", ["", "   ", "ftp://host/file", "http://", "file:///etc/passwd", "http://me:secret@host:8000"])
def test_an_address_that_is_not_http_is_rejected(typed: str) -> None:
    with pytest.raises(ValueError):
        normalize_base_url(typed)


def test_a_header_value_cannot_break_out_of_its_line() -> None:
    assert quote_header('a"b\r\nc', fallback="x") == "a_b__c"
    # a trailing backslash would escape the closing quote of a quoted header value
    assert quote_header("a\\b", fallback="x") == "a_b"
    assert quote_header("", fallback="upload.bin") == "upload.bin"


def test_multipart_streams_the_file_between_head_and_tail() -> None:
    part = multipart({"config_json": '{"a": 1}'}, "file", "clip.mp4", "video/mp4")
    assert part.content_type == f"multipart/form-data; boundary={part.boundary}"
    assert b'name="config_json"' in part.head
    assert b'{"a": 1}' in part.head
    assert b'name="file"; filename="clip.mp4"' in part.head
    assert b"Content-Type: video/mp4" in part.head
    # the file bytes go between head and tail: the head never contains them
    body = part.head + b"FILE" + part.tail
    assert body.startswith(f"--{part.boundary}\r\n".encode())
    assert body.endswith(f"\r\n--{part.boundary}--\r\n".encode())


def test_multipart_sanitises_the_names_it_quotes() -> None:
    part = multipart({}, "file", 'evil"\r\nX-Injected: 1.mp4', "video/mp4")
    assert b"X-Injected" in part.head  # the text is kept, but as part of the quoted name
    assert b'filename="evil___X-Injected: 1.mp4"' in part.head


def test_a_multipart_with_no_fields_still_has_the_file_part() -> None:
    part = multipart({}, "file", "a.mkv", "video/x-matroska")
    assert b"config_json" not in part.head
    assert isinstance(part, Multipart)


# -- job status parsing ------------------------------------------------------------------------


def test_a_job_status_is_parsed_from_the_server_json() -> None:
    status = JobStatus.from_json(
        {
            "job_id": "abc",
            "state": "running",
            "step": "rendering",
            "percent": 61.5,
            "message": "clip 2/3",
            "error": None,
            "outputs": [{"name": "short/a.mp4", "size_bytes": 10}, {"name": "short/b.mp4", "size_bytes": 20}],
        }
    )
    assert (status.job_id, status.state, status.step) == ("abc", "running", "rendering")
    assert status.percent == 61.5
    assert status.outputs == ("short/a.mp4", "short/b.mp4")
    assert not status.finished


def test_a_job_status_tolerates_missing_and_mistyped_fields() -> None:
    status = JobStatus.from_json({"job_id": "abc", "state": "completed", "percent": "high", "outputs": "none"})
    assert status.percent == 0.0
    assert status.outputs == ()
    assert status.error is None
    assert status.finished


def test_a_job_status_without_id_or_state_is_rejected() -> None:
    with pytest.raises(ValueError):
        JobStatus.from_json({"state": "running"})
    with pytest.raises(ValueError):
        JobStatus.from_json({"job_id": "abc"})


@pytest.mark.parametrize(
    ("state", "finished"), [("queued", False), ("running", False), ("completed", True), ("failed", True), ("cancelled", True)]
)
def test_only_final_states_are_finished(state: str, finished: bool) -> None:
    assert JobStatus("j", state, "", 0, "").finished is finished


# -- the client against a real local server ----------------------------------------------------


class Recorder(BaseHTTPRequestHandler):
    """A scripted stand-in for the autoclip API that records what the client sends."""

    requests: list[dict[str, object]] = []
    submit_payload: dict[str, object] = {"job_id": "job-1"}

    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output quiet."""

    def _record(self, body: bytes) -> None:
        type(self).requests.append({"method": self.command, "path": self.path, "body": body, "auth": self.headers.get("Authorization")})

    def _send(self, status: int, body: bytes = b"", content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        self._record(body)
        if self.path == "/api/jobs":
            self._send(201, json.dumps(type(self).submit_payload).encode())
        else:
            self._send(404, b'{"detail": "not found"}')

    def do_GET(self) -> None:
        self._record(b"")
        if self.path == "/api/jobs/job-1":
            self._send(200, json.dumps({"job_id": "job-1", "state": "running", "step": "rendering", "percent": 40}).encode())
        elif self.path == "/api/jobs/job-1/download":
            self._send(200, b"PK\x05\x06" + b"zip", "application/zip")
        elif self.path == "/api/jobs/missing":
            self._send(404, b'{"detail": "job not found"}')
        elif self.path == "/api/jobs/bad-json":
            self._send(200, b"[]")
        elif self.path == "/api/jobs/redirect":
            self.send_response(308)
            self.send_header("Location", "https://clips.example.com/api/jobs/redirect")
            self.end_headers()
        elif self.path == "/api/jobs/truncated/download":
            # promises 1000 bytes and closes after 10: the failure a dropped Wi-Fi produces
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"short-body")
            self.wfile.flush()
            self.close_connection = True
        elif self.path in {"/api/jobs/slow", "/api/jobs/slow/download"}:
            # answers only after the client's default timeout: a download waits, a status does not
            time.sleep(1.2)
            try:
                if self.path.endswith("/download"):
                    self._send(200, b"zip", "application/zip")
                else:
                    self._send(200, json.dumps({"job_id": "slow", "state": "running", "percent": 1}).encode())
            except OSError:  # the client already gave up on the status call
                pass
        else:
            self._send(409, b'{"detail": "job not completed"}')

    def do_DELETE(self) -> None:
        self._record(b"")
        self._send(200, json.dumps({"deleted": "job-1"}).encode())


@pytest.fixture
def server() -> Iterator[str]:
    """The base URL of a running recorder server."""
    Recorder.requests = []
    Recorder.submit_payload = {"job_id": "job-1"}
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Recorder)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=10)


def test_submit_streams_the_video_and_the_config(server: str, tmp_path: Path) -> None:
    video = tmp_path / "my clip.mp4"
    video.write_bytes(b"\x00\x01video-bytes")
    client = Client(server)
    assert client.submit(video, {"clips": {"preset": "shorts"}}) == "job-1"

    sent = Recorder.requests[-1]
    assert sent["method"] == "POST"
    assert sent["path"] == "/api/jobs"
    body = sent["body"]
    assert isinstance(body, bytes)
    assert b'name="file"; filename="my clip.mp4"' in body
    assert b"Content-Type: video/mp4" in body
    assert b"\x00\x01video-bytes" in body
    assert b'"config_json"' in body and b'{"clips": {"preset": "shorts"}}' in body
    assert body.endswith(b"--\r\n")  # the closing boundary made it
    assert sent["auth"] is None


def test_submit_without_a_config_and_with_credentials(server: str, tmp_path: Path) -> None:
    video = tmp_path / "a.mkv"
    video.write_bytes(b"x")
    client = Client(server, credentials=Credentials("me", "secret"))
    assert client.submit(video) == "job-1"

    sent = Recorder.requests[-1]
    body = sent["body"]
    assert isinstance(body, bytes)
    assert b"config_json" not in body
    expected = base64.b64encode(b"me:secret").decode()
    assert sent["auth"] == f"Basic {expected}"


def test_status_parses_and_an_error_status_raises(server: str) -> None:
    client = Client(server)
    status = client.status("job-1")
    assert (status.job_id, status.state) == ("job-1", "running")
    assert status.percent == 40.0
    with pytest.raises(ServerError) as error:
        client.status("missing")
    assert error.value.status == 404
    assert "job not found" in error.value.message


def test_download_writes_the_archive_and_leaves_nothing_on_error(server: str, tmp_path: Path) -> None:
    client = Client(server)
    target = tmp_path / "out" / "results.zip"
    assert client.download("job-1", target) == target
    assert target.read_bytes() == b"PK\x05\x06zip"
    assert not list(target.parent.glob("*.part"))

    refused = tmp_path / "refused.zip"
    with pytest.raises(ServerError) as error:
        client.download("unfinished", refused)
    assert error.value.status == 409
    assert not refused.exists()


def test_delete_removes_the_job(server: str) -> None:
    Client(server).delete("job-1")
    assert Recorder.requests[-1]["method"] == "DELETE"
    assert Recorder.requests[-1]["path"] == "/api/jobs/job-1"


def test_a_response_that_is_not_a_json_object_is_an_error(server: str) -> None:
    with pytest.raises(ValueError, match="not an object"):
        Client(server).status("bad-json")


def test_a_submit_response_without_a_job_id_is_an_error(server: str, tmp_path: Path) -> None:
    Recorder.submit_payload = {"job_id": 3}
    video = tmp_path / "a.mp4"
    video.write_bytes(b"x")
    with pytest.raises(ValueError, match="job id"):
        Client(server).submit(video)


def test_a_truncated_download_is_rejected(server: str, tmp_path: Path) -> None:
    """A body shorter than Content-Length (the dropped-Wi-Fi case) must never look complete."""
    destination = tmp_path / "short.zip"
    with pytest.raises(http.client.IncompleteRead):
        Client(server).download("truncated", destination)
    assert not destination.exists()
    assert not (tmp_path / "short.zip.part").exists()


def test_a_download_waits_longer_than_a_status(server: str, tmp_path: Path) -> None:
    """The server builds the ZIP before answering: the download timeout must outlast that."""
    client = Client(server, timeout=1.0)
    with pytest.raises(TimeoutError):
        client.status("slow")
    assert client.download("slow", tmp_path / "slow.zip").read_bytes() == b"zip"


def test_a_redirect_names_the_address(server: str) -> None:
    with pytest.raises(ServerError) as error:
        Client(server).status("redirect")
    assert error.value.status == 308
    assert "https://clips.example.com/api/jobs/redirect" in error.value.message


def test_the_job_id_is_quoted_in_the_path(server: str) -> None:
    with pytest.raises(ServerError):
        Client(server).status("a/b c")
    assert Recorder.requests[-1]["path"] == "/api/jobs/a%2Fb%20c"


def test_every_request_carries_the_credentials(server: str) -> None:
    client = Client(server, credentials=Credentials("me", "secret"))
    expected = f"Basic {base64.b64encode(b'me:secret').decode()}"
    client.status("job-1")
    assert Recorder.requests[-1]["auth"] == expected
    client.delete("job-1")
    assert Recorder.requests[-1]["auth"] == expected
