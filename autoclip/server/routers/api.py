"""JSON API routes: upload, run, progress WebSocket, download, delete, preview."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import shutil
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import FileResponse, JSONResponse

from ...core.errors import AutoclipError, ConfigError
from ...core.preview import preview_image
from ...core.process import terminate_tree
from ..auth import require_auth
from ..config import get_settings
from ..progress import progress_manager
from ..schemas import JobCreated, JobState, JobStatus, OutputFile
from ..service import build_config, run_job, zip_outputs
from ..state import Job, job_zip_path, registry
from ..tickets import issue as issue_ticket
from ..tickets import redeem as redeem_ticket

log = logging.getLogger("autoclip.server")

router = APIRouter(prefix="/api", tags=["api"], dependencies=[])


# How long an idle websocket waits before a keepalive frame. A module constant (not a literal in the
# loop) so tests can shrink it instead of patching asyncio.sleep globally.
KEEPALIVE_SECONDS = 30.0


class _UploadTooLarge(Exception):
    """Upload exceeded MAX_FILE_SIZE."""


#: A real config is a few KB; 1 MiB is generous headroom that still bounds the in-RAM parse.
MAX_CONFIG_BYTES = 1 << 20


async def _read_custom_config(config: UploadFile | None, config_json: str | None) -> dict[str, Any] | None:
    """The optional user config from the multipart form (a JSON file or a raw JSON string).

    ``config`` (the file) is read first, ``config_json`` (the string) overrides it — the same precedence
    for every endpoint that accepts one. Never-trusted keys (``input``/``output_dir``) are dropped.
    Both forms are capped at ``MAX_CONFIG_BYTES`` (413 beyond it): ``MAX_FILE_SIZE`` bounds the video,
    not a config someone uploads alongside it.
    """
    custom: dict[str, Any] | None = None
    if config is not None:
        raw = await config.read(MAX_CONFIG_BYTES + 1)  # one extra byte is how oversize is detected
        if len(raw) > MAX_CONFIG_BYTES:
            raise HTTPException(status_code=413, detail=f"config file exceeds {MAX_CONFIG_BYTES} bytes")
        try:
            custom = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise HTTPException(status_code=400, detail=f"invalid config JSON: {e}") from e
    if config_json:
        # Character count first (cheap rejection); byte length second for multibyte text. The
        # string form is already materialised by multipart parsing — a transport-level bound
        # would need an ASGI body cap (see the audit doc's future suggestions).
        if len(config_json) > MAX_CONFIG_BYTES or len(config_json.encode("utf-8")) > MAX_CONFIG_BYTES:
            raise HTTPException(status_code=413, detail=f"config_json exceeds {MAX_CONFIG_BYTES} bytes")
        try:
            custom = json.loads(config_json)
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail=f"invalid config_json: {e}") from e
    if custom is not None and not isinstance(custom, dict):
        raise HTTPException(status_code=400, detail="config must be a JSON object")
    if custom is not None:
        custom.pop("input", None)
        custom.pop("output_dir", None)
    return custom


def _check_pending_capacity(max_pending_jobs: int) -> None:
    """Reject with 429 when queued-and-running jobs already fill the ceiling."""
    if registry.active_count() >= max_pending_jobs:
        raise HTTPException(status_code=429, detail="too many pending jobs; wait for one to finish")


#: Windows refuses these device names (with or without an extension), and some tools choke too.
_WINDOWS_DEVICES = frozenset({"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))})
#: A byte-sized budget that every common filesystem accepts, suffix preserved.
_MAX_NAME = 200


def _safe_filename(name: str | None) -> str:
    """The client's filename as a bare basename; never trusted as a path component."""
    # NFKC first: it folds compatibility forms (full-width punctuation and letters become their
    # ASCII equivalents), so the basename and the filter below see what a filesystem or tool sees.
    normalized = unicodedata.normalize("NFC", unicodedata.normalize("NFKC", name or "upload.bin"))
    filename = Path(normalized).name
    # Drop control characters, NUL bytes and path separators that could confuse downstream tools,
    # logs, or escape the job folder when a name is joined onto a path.
    cleaned = "".join(ch for ch in filename if unicodedata.category(ch) not in ("Cc", "Cf") and ch.isprintable() and ch not in "/\\")
    if cleaned in ("", ".", ".."):
        return "upload.bin"
    # Keep the extension while bounding the length (a 400-character upload name would be ENAMETOOLONG).
    if len(cleaned) > _MAX_NAME:
        stem, ext = Path(cleaned).stem, Path(cleaned).suffix
        cleaned = stem[: _MAX_NAME - len(ext)] + ext
    # CON, NUL, COM1... cannot be opened on Windows: prefix them instead of failing the upload.
    if cleaned.split(".")[0].lower() in _WINDOWS_DEVICES:
        cleaned = f"_{cleaned}"
    return cleaned


async def _spool_upload(file: UploadFile, dest: Path, max_size: int) -> int:
    """Stream ``file`` to ``dest`` enforcing ``max_size`` as a hard cap; returns bytes written.

    Raises ``_UploadTooLarge`` when the cap is exceeded (the partial file is removed).
    """
    written = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(dest, "wb") as out:
            while chunk := await file.read(1 << 20):
                written += len(chunk)
                if written > max_size:
                    raise _UploadTooLarge
                out.write(chunk)
    except _UploadTooLarge:
        dest.unlink(missing_ok=True)
        raise
    return written


@router.post("/jobs", response_model=JobCreated, status_code=status.HTTP_201_CREATED)
async def create_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),  # noqa: B008
    config_json: str | None = Form(default=None),
    config: UploadFile | None = File(default=None),  # noqa: B008
    _user: str = Depends(require_auth),
) -> JobCreated:
    settings = get_settings()
    _check_pending_capacity(settings.max_pending_jobs)
    if file.size is not None and file.size > settings.max_file_size:
        raise HTTPException(status_code=413, detail=f"file exceeds MAX_FILE_SIZE ({settings.max_file_size} bytes)")

    custom = await _read_custom_config(config, config_json)

    settings.output_dir.mkdir(parents=True, exist_ok=True)
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    job_dir = settings.output_dir / "jobs"
    job_dir.mkdir(parents=True, exist_ok=True)
    filename = _safe_filename(file.filename)
    # Re-check the pending ceiling at reservation time: the await above let other uploads in,
    # and between this check and create() there is no await, so the reservation is atomic here.
    _check_pending_capacity(settings.max_pending_jobs)
    job = registry.create(
        filename=filename,
        input_path=Path(),  # set below
        output_dir=Path(),  # set below
        config={"_custom": custom} if custom else {},
    )
    # The "in-" prefix keeps the input file from ever colliding with the "out" output folder
    # (an upload literally named "out" used to spool onto the directory path).
    job.input_path = job_dir / job.job_id / f"in-{filename}"
    job.output_dir = job_dir / job.job_id / "out"

    def _discard() -> None:
        """Remove every trace of a job whose setup failed after registration."""
        shutil.rmtree(job_dir / job.job_id, ignore_errors=True)
        registry.remove(job.job_id)

    try:
        job.input_path.parent.mkdir(parents=True, exist_ok=True)
        job.output_dir.mkdir(parents=True, exist_ok=True)
        size = await _spool_upload(file, job.input_path, settings.max_file_size)
    except _UploadTooLarge as e:
        _discard()
        raise HTTPException(status_code=413, detail=f"file exceeds MAX_FILE_SIZE ({settings.max_file_size} bytes)") from e
    except Exception:
        _discard()  # a spool/mkdir failure must not strand a registered job with no files
        raise
    if size == 0:
        _discard()
        raise HTTPException(status_code=400, detail="empty upload")

    background_tasks.add_task(_run_job_task, job.job_id)
    # ws_url is the bare path on purpose: the ticket is single-use with a 60 s TTL, so embedding
    # one here would hand clients an expiring URL (and burn a ticket slot). Clients mint a fresh
    # ticket via POST /api/jobs/{id}/ticket when auth is enabled (see the README server table).
    return JobCreated(
        job_id=job.job_id,
        status_url=f"/api/jobs/{job.job_id}",
        ws_url=f"/api/jobs/{job.job_id}/ws",
        download_url=f"/api/jobs/{job.job_id}/download",
    )


@router.post("/preview")
async def preview(
    file: UploadFile = File(...),  # noqa: B008
    kind: str = Form(default="short"),
    config_json: str | None = Form(default=None),
    config: UploadFile | None = File(default=None),  # noqa: B008
    _user: str = Depends(require_auth),
) -> Response:
    """A PNG of one representative frame with the configured layout and captions (mock caption text).

    Nothing is persisted and no job is created: the upload is written to a throwaway folder under the
    cache dir, one frame is rendered and the folder is deleted before the response is returned.
    """
    settings = get_settings()
    if kind not in ("short", "long", "raw"):
        raise HTTPException(status_code=400, detail="kind must be 'short', 'long' or 'raw'")
    if file.size is not None and file.size > settings.max_file_size:
        raise HTTPException(status_code=413, detail=f"file exceeds MAX_FILE_SIZE ({settings.max_file_size} bytes)")

    custom = await _read_custom_config(config, config_json)
    root = settings.cache_dir / "preview" / uuid4().hex
    root.mkdir(parents=True, exist_ok=True)
    try:
        src = root / _safe_filename(file.filename)
        try:
            size = await _spool_upload(file, src, settings.max_file_size)
        except _UploadTooLarge as e:
            raise HTTPException(status_code=413, detail=f"file exceeds MAX_FILE_SIZE ({settings.max_file_size} bytes)") from e
        if size == 0:
            raise HTTPException(status_code=400, detail="empty upload")
        try:
            cfg = build_config(custom, src, root / "out")
        except ConfigError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        try:
            png = await asyncio.to_thread(preview_image, src, cfg, kind)
        except AutoclipError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            log.warning("preview failed: %s: %s", type(e).__name__, e)
            raise HTTPException(status_code=500, detail="preview failed") from e
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})
    finally:
        shutil.rmtree(root, ignore_errors=True)


async def _run_job_task(job_id: str) -> None:
    settings = get_settings()
    job = registry.get(job_id)
    if job is None:
        return
    # The lifespan binds the loop for a normally-started server; bind it lazily here too so a job
    # driven without the lifespan (a test, an embedded app) still delivers progress events.
    progress_manager.ensure_loop(asyncio.get_running_loop())
    try:
        sem = _get_semaphore()
    except Exception as e:  # deriving the ceiling must never strand a queued job forever
        log.exception("could not derive the job ceiling for job %s: %s", job_id, e)
        job.update(state=JobState.failed, error=f"the server could not plan job capacity ({type(e).__name__})")
        return
    async with sem:
        if job.cancel_requested:
            job.update(state=JobState.cancelled, error="cancelled")
            return
        job.state = JobState.running
        job.step = "queued"
        job.message = "Starting"
        try:
            await asyncio.to_thread(run_job, job, None)
        except Exception as e:  # run_job publishes its own failures; this is only the last-resort net
            log.exception("job %s worker crashed", job_id)
            if job.finished_at is None:  # never strand a job in "running" because its worker raised
                message = f"worker crashed ({type(e).__name__})"
                job.update(state=JobState.failed, error=message)
                progress_manager.publish(
                    job.job_id,
                    {"job_id": job.job_id, "step": "failed", "message": message, "percent": 100.0, "state": "failed"},
                )
        await asyncio.to_thread(registry.evict_expired, settings.job_ttl_seconds)
        prune_download_locks()


@router.get("/jobs/{job_id}", response_model=JobStatus)
async def get_job(job_id: str, _user: str = Depends(require_auth)) -> JobStatus:
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")

    return JobStatus(
        job_id=job.job_id,
        state=job.state,
        step=job.step,
        message=job.message,
        percent=job.percent,
        error=job.error,
        outputs=[OutputFile(name=p.name, size_bytes=p.stat().st_size if p.is_file() else 0) for p in job.outputs],
        created_at=datetime.fromtimestamp(job.created_at),
        finished_at=datetime.fromtimestamp(job.finished_at) if job.finished_at else None,
    )


_download_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


def prune_download_locks() -> None:
    """Drop per-job download locks whose job is no longer registered (deleted or evicted)."""
    for job_id in set(_download_locks) - registry.job_ids():
        _download_locks.pop(job_id, None)


async def _archive_zip(job: Job) -> Path:
    """Return a fresh archive for ``job``; rebuild it under the per-job lock when stale.

    Split out so arcs leaving the ``async with`` land on a traced line on every platform and
    Python version (3.11's settrace misattributes branch arcs that exit an async-with body).
    """
    zip_path = job_zip_path(job.job_id)
    async with _download_locks[job.job_id]:  # one rebuild per job: concurrent clicks share the archive
        finished = job.finished_at if job.finished_at is not None else 0.0
        if zip_path.is_file() and zip_path.stat().st_mtime >= finished:  # reuse archive built for this completion
            return zip_path
        return await asyncio.to_thread(zip_outputs, job)


@router.get("/jobs/{job_id}/download")
async def download_job(job_id: str, _user: str = Depends(require_auth)) -> FileResponse:
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job.state != JobState.completed:
        raise HTTPException(status_code=409, detail="job not completed")
    # registry.get returns a Job keyed by its own job_id, so the route parameter and job.job_id agree
    zip_path = await _archive_zip(job)
    if not zip_path.is_file():
        raise HTTPException(status_code=500, detail="output archive missing")
    return FileResponse(zip_path, media_type="application/zip", filename=f"{job_id}.zip")


@router.post("/jobs/{job_id}/ticket")
async def job_ticket(job_id: str, _user: str = Depends(require_auth)) -> dict[str, str | int]:
    """Mint a short-lived, single-use ticket for the WebSocket of this job (preferred over ?token=)."""
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    ticket, ttl = issue_ticket(job_id)
    return {"ticket": ticket, "expires_in": ttl}


@router.websocket("/jobs/{job_id}/ws")
async def job_websocket(websocket: WebSocket, job_id: str) -> None:
    # Auth for WS is best-effort via query param token (?token=) when enabled.
    settings = get_settings()
    if settings.auth_enabled:
        # Browsers cannot set an Authorization header on a WebSocket, so accept a one-time ticket minted
        # by /api/jobs/{id}/ticket; ?token= is kept for backwards compatibility but logs credentials.
        ticket = websocket.query_params.get("ticket", "")
        ok = bool(ticket) and redeem_ticket(job_id, ticket)
        if not ok:
            token = websocket.query_params.get("token", "")
            expected = f"{settings.auth_username}:{settings.auth_password}"
            # compare in constant time; both sides are non-empty strings only here
            ok = bool(token) and secrets.compare_digest(token.encode(), expected.encode())
        if not ok:
            await websocket.close(code=1008)
            return
    job = registry.get(job_id)
    if job is None:
        await websocket.close(code=1008)
        return
    await progress_manager.register(job_id, websocket)
    try:
        # send current state immediately
        await websocket.send_text(
            json.dumps(
                {
                    "job_id": job_id,
                    "step": job.step,
                    "message": job.message,
                    "percent": job.percent,
                    "state": job.state.value,
                }
            )
        )
        while True:
            await asyncio.sleep(KEEPALIVE_SECONDS)
            await websocket.send_text(json.dumps({"job_id": job_id, "keepalive": True}))
    except WebSocketDisconnect:
        pass
    finally:
        await progress_manager.unregister(job_id, websocket)


@router.delete("/jobs/{job_id}")
async def delete_job(job_id: str, _user: str = Depends(require_auth)) -> JSONResponse:
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job.process is not None:
        job.cancel_requested = True
        await asyncio.to_thread(terminate_tree, job.process)
        job.process = None
    # give the worker a moment to release handles before removing the folder
    await asyncio.sleep(0.2)
    shutil.rmtree(job.output_dir, ignore_errors=True)
    if job.input_path.exists():
        job.input_path.unlink(missing_ok=True)
    # the cached ZIP must not outlive the job it packages (eviction does the same)
    zip_path = job_zip_path(job_id)
    zip_path.unlink(missing_ok=True)
    registry.remove(job_id)
    _download_locks.pop(job_id, None)
    return JSONResponse({"deleted": job_id})


_sem: asyncio.Semaphore | None = None
_sem_loop: asyncio.AbstractEventLoop | None = None


def _auto_job_limit() -> int:
    """The engine-derived ceiling of concurrent jobs, from this machine's cores and free RAM (measured at semaphore creation).

    Falls back to 1 (the historical default) if the machine cannot be measured.
    """
    try:
        from autoclip.core.derive.policy import auto_max_concurrent_jobs, detect_cpu_count, free_ram_mb

        limit = auto_max_concurrent_jobs(cpus=detect_cpu_count(), free_ram_mb=free_ram_mb())
    except Exception as e:  # best effort: the floor is always safe
        log.debug("deriving the job ceiling failed: %s", e)
        return 1
    log.info("automation max_concurrent_jobs=%d | source=derived-from-cpus-and-free-ram", limit)
    return limit


def _get_semaphore() -> asyncio.Semaphore:
    # A Semaphore belongs to the loop that first waits on it. Tests (and a restarted loop) would
    # otherwise reuse one bound to a closed loop, so recreate it whenever the running loop changes.
    global _sem, _sem_loop  # noqa: PLW0603
    loop = asyncio.get_running_loop()
    if _sem is None or _sem_loop is not loop:
        _sem = asyncio.Semaphore(_auto_job_limit())
        _sem_loop = loop
    return _sem
