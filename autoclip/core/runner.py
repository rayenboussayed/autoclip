"""Running render jobs: one clip per job, in this process or in a pool whose size follows free CPU and RAM."""

from __future__ import annotations

import contextlib
import gc
import logging
import multiprocessing
import os
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace

from .derive.constants import profile_for
from .events import CancelToken, Reporter
from .hardware import HW_MAX_WORKERS
from .io import srt_time as _srt_time
from .log import default_level, safe_path_text, setup_logging, traced
from .models import RenderJob
from .render import render_clip
from .resources import RESOURCES
from .store import Cache, Store

log = logging.getLogger("autoclip")


@traced
def render_job(job: RenderJob) -> bool:
    """Render one clip and record the outcome in SQLite. Never raises (a failed clip must not stop the batch)."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.perf_counter()
    # Everything below is inside the try: even worker bootstrap (logging, resource monitor,
    # thread budget, database) must fail the clip, never the batch.
    store: Store | None = None
    cache: Cache | None = None
    vclip = None
    m = job.moment
    try:
        if os.getpid() != job.parent_pid:  # fresh interpreter: rebuild logging and the resource monitor
            setup_logging(job.log_file, default_level(), None)
            RESOURCES.configure(job.cfg)
        threads = min(job.threads or RESOURCES.encoding_thread_budget(), RESOURCES.encoding_thread_budget())
        job = replace(job, threads=threads)
        store = Store(job.db_path)
        cache = Cache(store, RESOURCES)
        from moviepy import VideoFileClip

        log.info("[%d] rendering %s (%.1f-%.1fs, %d threads)", job.clip_id, safe_path_text(job.dst), m.start, m.end, threads)
        vclip = VideoFileClip(str(job.src), audio=False)
        size, lines = render_clip(vclip, job, store, cache)
        sidecar = job.dst.with_suffix(".srt")
        if lines and not job.cfg.skip.stt:
            blocks = [f"{k}\n{_srt_time(c.start)} --> {_srt_time(c.end)}\n{c.text}\n" for k, c in enumerate(lines, 1)]
            sidecar.write_text("\n".join(blocks), encoding="utf-8")
        else:
            sidecar.unlink(missing_ok=True)  # skip.stt or no cues: never leave a stale sidecar behind
        wall = time.perf_counter() - t0
        store.finish_clip(job.clip_id, ok=True, file=job.dst.name, size=size, trimmed=m.trimmed, wall=wall, peak_rss=RESOURCES.peak_rss)
        log.info(
            "[%d] done in %.1fs: %.1fs -> %.1fs after trimming (output=%s; sidecars=%s,%s)",
            job.clip_id,
            wall,
            m.end - m.start,
            job.moment.trimmed,
            safe_path_text(job.dst),
            safe_path_text(job.dst.with_suffix(".srt")),
            safe_path_text(job.dst.with_suffix(".jpg")),
        )
        return True
    except Exception as e:
        log.exception("[%d] render failed", job.clip_id)
        if store is not None:  # without an open database there is nowhere to record the failure
            try:
                store.finish_clip(
                    job.clip_id,
                    ok=False,
                    file=job.dst.name,
                    wall=time.perf_counter() - t0,
                    error=f"{type(e).__name__}: {e}",
                    peak_rss=RESOURCES.peak_rss,
                )
            except Exception:  # recording the failure must not break the never-raises contract either
                log.warning("[%d] could not record the failure in the database", job.clip_id, exc_info=True)
        return False
    finally:
        # Each close is isolated: a failing close must neither escape nor skip the remaining closes.
        if vclip is not None:
            _close_quietly(vclip.close, "the source clip")
        if cache is not None:
            _close_quietly(cache.close, "the cache")
        if store is not None:
            _close_quietly(store.close, "the database")
        gc.collect()


def _close_quietly(close: Callable[[], None], what: str) -> None:
    """Run one teardown close, logging (never raising) a failure: render_job must not raise."""
    try:
        close()
    except Exception:
        log.warning("could not close %s after rendering", what, exc_info=True)


@traced("render_all")
def render_all(
    jobs: list[RenderJob],
    est_bytes: int,
    *,
    report: Reporter | None = None,
    cancel: CancelToken | None = None,
) -> None:
    """Run the jobs with adaptive parallelism; outcomes end up in the ``clips`` table.

    Before *every* submission the plan is recomputed from the CPU budget and the RAM free at that moment, so
    concurrency grows when memory is plentiful and shrinks when it gets tight. With one usable core (or one
    job) everything runs in-process. A worker killed by the OS (usually out of memory) is retried alone. When
    ``cancel`` is set, pending submissions stop as soon as the token is tripped and the pool is shut down; when
    ``report`` is set, it reports (render, finished/total, ...) after every finished clip.
    """
    if not jobs:
        return
    total = len(jobs)
    finished = 0
    pending = deque(jobs)
    started_at: dict[Future[bool], float] = {}
    limit = HW_MAX_WORKERS if jobs[0].encoder.hardware else 1 << 30  # GPUs allow only a few encode sessions
    plan = RESOURCES.plan_workers(est_bytes, len(jobs), limit)
    log.info("parallel plan: up to %d worker(s) x %d thread(s) for %d clip(s)", plan.workers, plan.threads, len(jobs))
    mode_name = RESOURCES.mode if isinstance(getattr(RESOURCES, "mode", None), str) else "balance"
    try:
        profile = RESOURCES.profile
    except AttributeError:  # pragma: no cover
        profile = profile_for(mode_name)  # pragma: no cover
    capacity = 1 if not getattr(profile, "parallel", True) else min(RESOURCES.cpu_budget(), len(jobs), limit)
    if cancel is not None and cancel.cancelled:
        return
    if capacity <= 1:
        for job in jobs:
            if cancel is not None and cancel.cancelled:
                break
            t0 = time.perf_counter()
            render_job(replace(job, threads=RESOURCES.encoding_thread_budget()))
            rss = RESOURCES.snapshot().rss
            RESOURCES.record_job(time.perf_counter() - t0, peak_rss=rss, threads=RESOURCES.encoding_thread_budget(), workers=1)
            finished += 1
            if report is not None:
                report("render", finished / total, f"clip {finished}/{total}")
        return
    running: dict[Future[bool], RenderJob] = {}
    retry: list[RenderJob] = []
    pool: ProcessPoolExecutor | None = None
    try:
        pool = ProcessPoolExecutor(max_workers=capacity, mp_context=multiprocessing.get_context("spawn"))
        with pool:  # context exit waits for outstanding tasks
            while (pending or running) and (cancel is None or not cancel.cancelled):
                plan = RESOURCES.plan_workers(est_bytes, len(pending) + len(running), limit)
                while pending and len(running) < plan.workers and (cancel is None or not cancel.cancelled):
                    if running and RESOURCES.admission("render", est_bytes).value != "go":
                        # a busy pool may free memory; do not pile more on a starved one (never starve the batch)
                        break
                    job = replace(pending.popleft(), threads=min(plan.threads, RESOURCES.encoding_thread_budget()))
                    log.info(
                        "submit clip %d (running=%d allowed=%d threads=%d | %s)",
                        job.clip_id,
                        len(running) + 1,
                        plan.workers,
                        job.threads,
                        RESOURCES.brief(),
                    )
                    try:
                        fut = pool.submit(render_job, job)
                    except BrokenProcessPool:
                        # the pool is dead (a worker was OOM-killed): do not drop the popped job, retry it alone later
                        log.warning("the render pool is broken before clip %d started: it will be retried alone", job.clip_id)
                        RESOURCES.notify_oom()
                        retry.append(job)
                        break
                    running[fut] = job
                    started_at[fut] = time.perf_counter()
                if not running:
                    break  # pragma: no cover
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    job = running.pop(future)
                    wall = time.perf_counter() - started_at.pop(future, time.perf_counter())
                    try:
                        future.result()
                        RESOURCES.record_job(wall, peak_rss=RESOURCES.snapshot().rss, threads=job.threads, workers=plan.workers)
                    except BrokenProcessPool:
                        log.warning("worker for clip %d died (probably out of memory): retrying it alone", job.clip_id)
                        RESOURCES.notify_oom()
                        retry.append(job)
                    else:
                        finished += 1
                    if report is not None:
                        report("render", finished / total, f"clip {finished}/{total}")
                if retry and not running:
                    break
    except Exception as exc:
        log.warning("render pool failed (%s); falling back to in-process rendering", exc)
        for future in list(running):
            future.cancel()
        if pool is not None:
            with contextlib.suppress(Exception):
                pool.shutdown(wait=False, cancel_futures=True)
        # never drop a popped-but-unsubmitted clip: it must be retried, not silently lost
        for future in list(running):
            job = running.pop(future)
            retry.append(job)
        retry.extend(list(pending))
        pending.clear()
    if cancel is not None and cancel.cancelled:
        for future in running:
            future.cancel()
        return
    finished = _run_retry_queue(
        retry=retry,
        pending=pending,
        report=report,
        cancel=cancel,
        total=total,
        finished=finished,
    )
    with contextlib.suppress(Exception):
        RESOURCES.adapt()


def _run_retry_queue(
    *,
    retry: list[RenderJob],
    pending: deque[RenderJob],
    report: Reporter | None,
    cancel: CancelToken | None,
    total: int,
    finished: int,
) -> int:
    """Run jobs that were popped but not completed, preserving cancellation and reporting."""
    for job in retry + list(pending):
        gc.collect()
        if cancel is not None and cancel.cancelled:
            break  # pragma: no cover
        t0 = time.perf_counter()
        render_job(replace(job, threads=RESOURCES.encoding_thread_budget()))
        rss = RESOURCES.snapshot().rss
        RESOURCES.record_job(time.perf_counter() - t0, peak_rss=rss, threads=RESOURCES.encoding_thread_budget(), workers=1)
        finished += 1
        if report is not None:
            report("render", finished / total, f"clip {finished}/{total}")  # pragma: no cover
    return finished
