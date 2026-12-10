"""Job + JobRegistry (in-memory, lock-protected, TTL expiry)."""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.config import JsonValue
from .config import get_settings
from .schemas import JobState

log = logging.getLogger("autoclip")


class _UnsetType:
    """Sentinel type distinguishing "argument omitted" from an explicit ``None``."""


_UNSET = _UnsetType()


def job_zip_path(job_id: str) -> Path:
    """The cache zip for a job. One home for the writer (service.zip_outputs), the download route, both deleters and the test doubles."""
    return get_settings().cache_dir / f"{job_id}.zip"


@dataclass
class Job:
    job_id: str
    filename: str
    input_path: Path
    output_dir: Path
    config: dict[str, JsonValue]
    created_at: float = field(default_factory=time.time)
    state: JobState = JobState.queued
    step: str = "queued"
    message: str = "Queued"
    percent: float = 0.0
    error: str | None = None
    finished_at: float | None = None
    outputs: list[Path] = field(default_factory=list)
    work_dir: Path | None = None
    process: subprocess.Popen[str] | None = None
    cancel_requested: bool = False

    def update(
        self,
        *,
        step: str | None = None,
        message: str | None = None,
        percent: float | None = None,
        state: JobState | None = None,
        error: str | _UnsetType | None = _UNSET,
    ) -> None:
        if step is not None:
            self.step = step
        if message is not None:
            self.message = message
        if percent is not None:
            self.percent = percent
        if state is not None:
            self.state = state
        if not isinstance(error, _UnsetType):  # omitted leaves the error alone; explicit None clears it
            self.error = error
        if state in (JobState.completed, JobState.failed, JobState.cancelled):
            self.finished_at = time.time()

    def to_status(self) -> dict[str, object]:
        return {
            "job_id": self.job_id,
            "state": self.state.value,
            "step": self.step,
            "message": self.message,
            "percent": self.percent,
            "error": self.error,
            "outputs": [{"name": p.name, "size_bytes": p.stat().st_size if p.is_file() else 0} for p in self.outputs],
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }


class JobRegistry:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()

    def create(self, **kwargs: Any) -> Job:
        job = Job(job_id=str(uuid.uuid4()), **kwargs)
        with self._lock:
            self._jobs[job.job_id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())

    def remove(self, job_id: str) -> None:
        """Drop a job from the registry (the caller has already deleted its files)."""
        with self._lock:
            self._jobs.pop(job_id, None)

    def evict_expired(self, ttl_seconds: int) -> None:
        now = time.time()
        with self._lock:
            expired_ids = [jid for jid, j in self._jobs.items() if j.finished_at and now - j.finished_at > ttl_seconds]
            expired_jobs = [self._jobs.pop(jid) for jid in expired_ids]
        # Delete files outside the lock so a slow rmtree never stalls the registry. One job's
        # failure must not skip the files of the others.
        for j in expired_jobs:
            try:
                self._delete_job_files(j)
            except OSError as exc:
                log.warning("could not delete the files of expired job %s: %s", j.job_id, exc)

    def active_count(self) -> int:
        """Jobs still queued or running (what a new POST would have to fit behind)."""
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.finished_at is None)

    def job_ids(self) -> set[str]:
        """The currently registered job ids (for pruning per-job side tables on eviction)."""
        with self._lock:
            return set(self._jobs)

    @staticmethod
    def _delete_job_files(j: Job) -> None:
        if j.output_dir.exists():
            shutil.rmtree(j.output_dir, ignore_errors=True)
        if j.input_path.exists():
            j.input_path.unlink(missing_ok=True)
        zip_path = job_zip_path(j.job_id)
        if zip_path.is_file():
            zip_path.unlink()


registry = JobRegistry()
