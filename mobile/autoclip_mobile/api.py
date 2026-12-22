"""The autoclip server API as the mobile client sees it - standard library only.

This module is deployed to Android and iOS, so it must stay importable on a phone: no
``autoclip.core`` imports (the engine needs pydantic, numpy, OpenCV and ffmpeg, which have no
mobile wheels) and nothing beyond the standard library. The Qt window drives it from worker
threads; it is deliberately free of Qt so it can be tested without a display.

A video is uploaded and downloaded in 1 MiB chunks: a phone films in gigabytes, and reading the
whole file into memory would kill the app on the first real video.
"""

from __future__ import annotations

import base64
import http.client
import json
import mimetypes
import shutil
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit

#: Streaming granularity for uploads and downloads.
CHUNK = 1 << 20
#: How much of an error response is kept for the message (an HTML error page is not shown whole).
MAX_ERROR_BODY = 500
#: Longer than a normal request: the server builds the ZIP before it answers the download.
DOWNLOAD_TIMEOUT = 900.0


class ServerError(Exception):
    """The server answered with an error status (``status`` is the HTTP code)."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"{status}: {message}")
        self.status = status
        self.message = message


@dataclass(frozen=True, slots=True)
class Credentials:
    """HTTP Basic credentials (the server enforces them only when it is configured with both)."""

    username: str
    password: str


@dataclass(frozen=True, slots=True)
class JobStatus:
    """The part of the server's job record the client shows."""

    job_id: str
    state: str
    step: str
    percent: float
    message: str
    error: str | None = None
    outputs: tuple[str, ...] = ()

    #: The states after which a job never changes again.
    FINISHED = frozenset({"completed", "failed", "cancelled"})

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> JobStatus:
        """Parse the server's ``JobStatus`` JSON, enforcing the types we rely on."""
        job_id = payload.get("job_id")
        state = payload.get("state")
        if not isinstance(job_id, str) or not isinstance(state, str):
            raise ValueError("the server returned a job status without an id or a state")
        percent = payload.get("percent")
        outputs = payload.get("outputs")
        error = payload.get("error")
        return cls(
            job_id=job_id,
            state=state,
            step=str(payload.get("step", "")),
            percent=float(percent) if isinstance(percent, int | float) else 0.0,
            message=str(payload.get("message", "")),
            error=error if isinstance(error, str) else None,
            outputs=tuple(str(item["name"]) for item in outputs if isinstance(item, dict) and isinstance(item.get("name"), str))
            if isinstance(outputs, list)
            else (),
        )

    @property
    def finished(self) -> bool:
        """Whether the job reached a final state."""
        return self.state in self.FINISHED


def normalize_base_url(text: str) -> str:
    """Turn what the user typed into an http(s) base URL.

    ``192.168.1.10:8000`` becomes ``http://192.168.1.10:8000``; trailing slashes are dropped. Any
    other scheme is rejected: credentials must never travel over something that is not http(s).
    """
    value = text.strip()
    if not value:
        raise ValueError("enter the server address")
    if "://" not in value:
        value = f"http://{value}"
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"}:
        raise ValueError(f"unsupported scheme {parts.scheme!r}: use http or https")
    if not parts.hostname:
        raise ValueError(f"no host in {text!r}")
    if parts.username or parts.password:
        raise ValueError("put the credentials in the user and password fields, not in the URL")
    return value.rstrip("/")


#: Characters that would end a quoted multipart header value or inject a header line.
#: A trailing backslash is included: it would escape the closing quote.
_HEADER_UNSAFE = str.maketrans({'"': "_", "\\": "_", "\r": "_", "\n": "_"})


def quote_header(value: str, *, fallback: str) -> str:
    """A value that cannot break out of its quoted header line (names come from the user's file)."""
    return value.translate(_HEADER_UNSAFE) or fallback


@dataclass(frozen=True, slots=True)
class Multipart:
    """A streamed multipart/form-data request: the head, then the file, then the tail."""

    boundary: str
    head: bytes
    tail: bytes

    @property
    def content_type(self) -> str:
        """The ``Content-Type`` header of the request."""
        return f"multipart/form-data; boundary={self.boundary}"


def multipart(fields: Mapping[str, str], file_field: str, filename: str, content_type: str) -> Multipart:
    """Build the head and tail of a multipart body whose file part is streamed between them.

    Keeping the file out of the returned bytes is the point: the caller sends ``head``, copies the
    file, then sends ``tail``, so a 4 GB video never sits in memory.
    """
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for name, value in fields.items():
        quoted = quote_header(name, fallback="field")
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{quoted}"\r\n\r\n'.encode())
        parts.append(value.encode() + b"\r\n")
    head = b"".join(parts)
    field = quote_header(file_field, fallback="file")
    name = quote_header(filename, fallback="upload.bin")
    head += (
        f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{name}"\r\nContent-Type: {content_type}\r\n\r\n'
    ).encode()
    return Multipart(boundary=boundary, head=head, tail=f"\r\n--{boundary}--\r\n".encode())


def _content_type_of(path: Path) -> str:
    """The MIME type of an upload, guessed from its name."""
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def _error_text(response: http.client.HTTPResponse) -> str:
    """The first bytes of an error body, decoded for the message."""
    body = response.read(MAX_ERROR_BODY).decode("utf-8", "replace").strip()
    return body or response.reason or "request failed"


class Client:
    """One autoclip server, addressed by its base URL."""

    def __init__(self, base_url: str, *, credentials: Credentials | None = None, timeout: float = 60.0) -> None:
        self.base_url = normalize_base_url(base_url)
        self.credentials = credentials
        self.timeout = timeout
        parts = urlsplit(self.base_url)
        self._https = parts.scheme == "https"
        self._host = parts.hostname or ""
        self._port = parts.port
        self._prefix = parts.path.rstrip("/")

    # -- transport -----------------------------------------------------------------------------

    def _path(self, endpoint: str) -> str:
        """The request target: the optional sub-path prefix plus the endpoint."""
        return f"{self._prefix}{endpoint}"

    def _connect(self, timeout: float | None = None) -> http.client.HTTPConnection:
        """A fresh connection (short-lived: a phone sleeps and sockets go stale)."""
        # HTTPSConnection verifies the certificate by default - never pass an unverified context.
        cls = http.client.HTTPSConnection if self._https else http.client.HTTPConnection
        return cls(self._host, self._port, timeout=self.timeout if timeout is None else timeout)

    def _headers(self) -> dict[str, str]:
        """The headers every request carries (authentication when configured)."""
        if self.credentials is None:
            return {}
        token = base64.b64encode(f"{self.credentials.username}:{self.credentials.password}".encode()).decode()
        return {"Authorization": f"Basic {token}"}

    def _check(self, response: http.client.HTTPResponse) -> http.client.HTTPResponse:
        """Return a successful response, raise :class:`ServerError` otherwise."""
        if 200 <= response.status < 300:
            return response
        status = response.status
        text = _error_text(response)
        location = response.headers.get("Location")
        if 300 <= status < 400 and location:
            # _check never follows a redirect: say where it went so the user can fix the address
            text = f"{text} (redirected to {location}; use that address)"
        raise ServerError(status, text)

    def _json(self, response: http.client.HTTPResponse) -> dict[str, object]:
        """Decode a JSON object body."""
        payload = json.loads(response.read())
        if not isinstance(payload, dict):
            raise ValueError("the server returned JSON that is not an object")
        return payload

    # -- endpoints -----------------------------------------------------------------------------

    def submit(self, video: Path, config: Mapping[str, object] | None = None) -> str:
        """Upload a video (and an optional config) and return the new job id."""
        fields: dict[str, str] = {}
        if config is not None:
            fields["config_json"] = json.dumps(config)
        part = multipart(fields, "file", video.name, _content_type_of(video))
        length = len(part.head) + video.stat().st_size + len(part.tail)
        connection = self._connect()
        try:
            connection.putrequest("POST", self._path("/api/jobs"))
            connection.putheader("Content-Type", part.content_type)
            connection.putheader("Content-Length", str(length))
            for name, value in self._headers().items():
                connection.putheader(name, value)
            connection.endheaders()
            connection.send(part.head)
            with video.open("rb") as handle:
                while chunk := handle.read(CHUNK):
                    connection.send(chunk)
            connection.send(part.tail)
            payload = self._json(self._check(connection.getresponse()))
        finally:
            connection.close()
        job_id = payload.get("job_id")
        if not isinstance(job_id, str):
            raise ValueError("the server did not return a job id")
        return job_id

    def status(self, job_id: str) -> JobStatus:
        """The current record of a job."""
        connection = self._connect()
        try:
            connection.request("GET", self._path(f"/api/jobs/{quote(job_id, safe='')}"), headers=self._headers())
            return JobStatus.from_json(self._json(self._check(connection.getresponse())))
        finally:
            connection.close()

    def download(self, job_id: str, destination: Path) -> Path:
        """Stream the result ZIP of a completed job to ``destination``.

        The archive is written next to the destination first and moved into place only when it is
        complete: an interrupted transfer (Wi-Fi drops, the app is suspended) raises and removes the
        partial file instead of leaving a truncated archive that looks like a real one.
        """
        connection = self._connect(DOWNLOAD_TIMEOUT)
        partial = destination.with_name(destination.name + ".part")
        try:
            connection.request("GET", self._path(f"/api/jobs/{quote(job_id, safe='')}/download"), headers=self._headers())
            response = self._check(connection.getresponse())
            destination.parent.mkdir(parents=True, exist_ok=True)
            with partial.open("wb") as handle, response:
                shutil.copyfileobj(response, handle, CHUNK)
                # read(amt) returns b"" on an early close instead of raising, so a short body
                # would otherwise be accepted as the whole archive: check the remaining length.
                if response.length:
                    raise http.client.IncompleteRead(b"", response.length)
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        finally:
            connection.close()
        return destination

    def delete(self, job_id: str) -> None:
        """Remove a job, its input and its output from the server."""
        connection = self._connect()
        try:
            connection.request("DELETE", self._path(f"/api/jobs/{quote(job_id, safe='')}"), headers=self._headers())
            self._check(connection.getresponse()).read()
        finally:
            connection.close()
