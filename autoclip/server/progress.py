"""ProgressManager: per-job queues to WebSocket frames (loop-safe publish)."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections import defaultdict
from typing import Protocol


class SocketLike(Protocol):
    async def accept(self) -> None: ...

    async def send_text(self, data: str) -> None: ...


class ProgressManager:
    """Fan-out progress events to every browser tab watching a job."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._sockets: dict[str, set[SocketLike]] = defaultdict(set)
        self._tasks: set[asyncio.Task[None]] = set()
        self._lock = asyncio.Lock()

    def bind_loop(self, loop: asyncio.AbstractEventLoop | None) -> None:
        self._loop = loop

    def ensure_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind ``loop`` when none is bound yet (or the bound one is closed).

        The lifespan binds the app's loop, but some client paths never run it; a job task then
        binds lazily so progress delivery does not depend on the lifespan having run. A closed
        loop can no longer schedule callbacks, so it is replaced.
        """
        if self._loop is None or self._loop.is_closed():
            self._loop = loop

    async def register(self, job_id: str, ws: SocketLike) -> None:
        await ws.accept()
        async with self._lock:
            self._sockets[job_id].add(ws)

    async def unregister(self, job_id: str, ws: SocketLike) -> None:
        async with self._lock:
            sockets = self._sockets.get(job_id)
            if sockets is None:  # nothing registered for this job (already removed or never watched)
                return
            sockets.discard(ws)
            if sockets:  # other watchers remain on this job; keep the set
                return
            del self._sockets[job_id]  # stop accumulating empty per-job sets; one watcher at most needs them

    async def broadcast(self, job_id: str, payload: dict[str, object]) -> None:
        async with self._lock:
            targets = list(self._sockets.get(job_id, ()))
        for ws in targets:
            try:
                await ws.send_text(json.dumps(payload))
            except Exception:
                await self.unregister(job_id, ws)

    def publish(self, job_id: str, payload: dict[str, object]) -> None:
        """Thread-safe publish from background workers."""
        loop = self._loop
        if loop is None:
            return
        # Build the coroutine only once the callback runs: if the loop is already closed,
        # call_soon_threadsafe raises first and no coroutine is left un-awaited.
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._start_broadcast, job_id, payload)

    def _start_broadcast(self, job_id: str, payload: dict[str, object]) -> None:
        task = asyncio.ensure_future(self.broadcast(job_id, payload))
        # Keep a strong reference: the event loop only holds weak ones, so an unreferenced
        # task can be garbage-collected mid-flight.
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


progress_manager = ProgressManager()
