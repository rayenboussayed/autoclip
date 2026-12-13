"""Global storage: a SQLite database (WAL) plus a two-tier cache (bounded RAM LRU in front of SQLite).

Each process opens its own connection to the same file. Large data (transcript words, candidate windows,
cached arrays) lives on disk; callers load only the rows they need so RAM stays free.
"""

from __future__ import annotations

import io
import logging
import sqlite3
import time
import zlib
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TypedDict, TypeVar, cast

import numpy as np
from numpy.typing import NDArray

from .derive.constants import CACHE_DISK_MB
from .models import Moment, Segment, Word
from .resources import MB, ResourceMonitor

log = logging.getLogger("autoclip")

_DType = TypeVar("_DType", bound=np.generic)


class ClipRow(TypedDict):
    """One row of the ``clips`` table (typed so call sites need no ``Any`` or casts)."""

    id: int
    kind: str
    scene: str
    n: int
    start: float
    end: float
    source_start: float | None
    source_end: float | None
    score: float | None
    llm_score: float | None
    title: str
    caption: str
    text: str
    status: str
    file: str
    width: int
    height: int
    trimmed: float
    wall: float
    error: str | None
    peak_rss: int


SCHEMA = """
CREATE TABLE IF NOT EXISTS segments(id INTEGER PRIMARY KEY, start REAL, end REAL, source_start REAL, source_end REAL, text TEXT,
                                    boundary INTEGER);
CREATE TABLE IF NOT EXISTS words(start REAL, end REAL, source_start REAL, source_end REAL, text TEXT, pseudo INTEGER);
CREATE INDEX IF NOT EXISTS ix_words_start ON words(start);
CREATE TABLE IF NOT EXISTS clips(id INTEGER PRIMARY KEY, kind TEXT, scene TEXT, n INTEGER, start REAL, end REAL,
                                 source_start REAL, source_end REAL,
                                 score REAL, llm_score REAL, title TEXT, caption TEXT, text TEXT, status TEXT, file TEXT,
                                 width INTEGER, height INTEGER, trimmed REAL, wall REAL, error TEXT, peak_rss INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v BLOB NOT NULL, size INTEGER, atime REAL);
CREATE INDEX IF NOT EXISTS ix_kv_atime ON kv(atime);
CREATE TABLE IF NOT EXISTS checkpoint(k TEXT PRIMARY KEY, v TEXT NOT NULL);
"""
#: Words and segments are shorter than this, so a window query only needs to look this far back.
MAX_SPAN = 120.0
#: Pipeline stages in order; reaching one means every earlier stage finished.
CHECKPOINT_STAGES = ("prepared", "transcribed", "selected", "rendered")


class Store:
    """The SQLite database: transcript, clip results and cached blobs."""

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """``BEGIN IMMEDIATE`` ... ``COMMIT`` around a block (rolled back on error)."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            try:
                self.conn.execute("ROLLBACK")
            except sqlite3.Error as err:
                # The rollback can fail when the connection is gone; the original error below matters more.
                log.debug("transaction: rollback failed: %s", err)
            raise
        self.conn.execute("COMMIT")

    def __init__(self, path: Path, fresh: bool = False, cache_kb: int = 16384) -> None:
        """Open the database, optionally deleting any previous one (and its WAL/SHM files) first."""
        self.path = path
        self._closed = False
        if fresh:
            for suffix in ("", "-wal", "-shm", "-journal"):
                Path(f"{path}{suffix}").unlink(missing_ok=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=60, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        for pragma in (
            "journal_mode=WAL",
            "synchronous=NORMAL",
            "temp_store=FILE",  # sorts / temp tables spill to disk, not RAM
            f"cache_size=-{cache_kb}",
            "mmap_size=67108864",  # 64 MiB may use the OS page cache for the WAL sidecar, when the host allows it
            "busy_timeout=60000",
        ):
            self.conn.execute(f"PRAGMA {pragma}")
        self.conn.executescript(SCHEMA)
        # The database now survives runs, so add columns from older schemas instead of recreating it.
        columns = {str(row["name"]) for row in self.conn.execute("PRAGMA table_info(clips)")}
        if "peak_rss" not in columns:
            self.conn.execute("ALTER TABLE clips ADD COLUMN peak_rss INTEGER NOT NULL DEFAULT 0")

    def close(self) -> None:
        """Checkpoint the WAL (so the file shrinks) and close (idempotent)."""
        if self._closed:
            return
        self._closed = True
        with suppress(sqlite3.Error):
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- checkpoints ----------------------------------------------------------------------------
    def checkpoint(self) -> tuple[str, str]:
        """The ``(run_key, stage)`` saved by the last run on this database (empty when none)."""
        rows = self.conn.execute("SELECT k, v FROM checkpoint WHERE k IN ('run_key', 'stage')").fetchall()
        values = {str(row["k"]): str(row["v"]) for row in rows}
        return values.get("run_key", ""), values.get("stage", "")

    def set_checkpoint(self, run_key: str, stage: str) -> None:
        """Save the run identity and its furthest completed stage in one transaction."""
        with self.transaction():
            self.conn.executemany(
                "INSERT OR REPLACE INTO checkpoint(k, v) VALUES (?,?)",
                (("run_key", run_key), ("stage", stage)),
            )

    def reset_pipeline(self) -> None:
        """Clear transcript, clip and checkpoint rows; content-keyed cache blobs survive."""
        with self.transaction():
            for table in ("segments", "words", "clips", "checkpoint"):
                self.conn.execute(f"DELETE FROM {table}")  # noqa: S608  # the names are literals above

    def clear_clips(self) -> None:
        """Drop every clip row (orphans of an interrupted selection would otherwise be selected again)."""
        with self.transaction():
            self.conn.execute("DELETE FROM clips")

    def requeue_clip(self, clip_id: int) -> None:
        """Make an unfinished clip row eligible for rendering again (never touch a finished row)."""
        with self.transaction():
            self.conn.execute(
                "UPDATE clips SET status='pending', file='', width=0, height=0, trimmed=0, wall=0, error=NULL, peak_rss=0 "
                "WHERE id=? AND status!='done'",
                (clip_id,),
            )

    # -- transcript -----------------------------------------------------------------------------
    def put_segments(self, segments: list[Segment]) -> None:
        """Replace the stored transcript, precomputing each segment's sentence-boundary flag."""
        rows = []
        for idx, seg in enumerate(segments):
            gap = segments[idx + 1].start - seg.end if idx + 1 < len(segments) else None
            rows.append(
                (
                    idx,
                    seg.start,
                    seg.end,
                    seg.source_start if seg.source_start is not None else seg.start,
                    seg.source_end if seg.source_end is not None else seg.end,
                    seg.text,
                    int(is_boundary(seg.text, gap)),
                )
            )

        def word_rows() -> Iterator[tuple[float, float, float, float, str, int]]:
            # Yielded lazily into executemany: a long transcript's words are never all materialised.
            for seg in segments:
                for w in seg.words:
                    yield (
                        w.start,
                        w.end,
                        w.source_start if w.source_start is not None else w.start,
                        w.source_end if w.source_end is not None else w.end,
                        w.text,
                        int(w.pseudo),
                    )

        with self.transaction():
            self.conn.execute("DELETE FROM segments")
            self.conn.execute("DELETE FROM words")
            self.conn.executemany(
                "INSERT INTO segments(id, start, end, source_start, source_end, text, boundary) VALUES (?,?,?,?,?,?,?)", rows
            )
            self.conn.executemany("INSERT INTO words(start, end, source_start, source_end, text, pseudo) VALUES (?,?,?,?,?,?)", word_rows())

    def light_segments(self) -> list[tuple[float, float, str, bool]]:
        """``(start, end, text, ends_sentence)`` of every segment - without the (large) word table."""
        rows = self.conn.execute("SELECT start, end, text, boundary FROM segments ORDER BY id")
        return [(r["start"], r["end"], r["text"], bool(r["boundary"])) for r in rows]

    def has_transcript(self) -> bool:
        """Whether any segments are stored (an EXISTS probe, not a full transcript load)."""
        row = self.conn.execute("SELECT EXISTS(SELECT 1 FROM segments LIMIT 1)").fetchone()
        return bool(row and row[0])

    def segment_text(self, i: int, j: int) -> str:
        """Joined text of segments ``i..j`` (inclusive).

        Guards against inverted or negative ranges, which SQLite's ``BETWEEN`` would
        otherwise silently turn into a (possibly wrong) partial result.
        """
        if i < 0 or j < 0 or i > j:
            return ""
        rows = self.conn.execute("SELECT text FROM segments WHERE id BETWEEN ? AND ? ORDER BY id", (i, j))
        return " ".join(r["text"] for r in rows)

    def window_text(self, a: float, b: float) -> str:
        """Joined text of every segment overlapping ``[a, b]``."""
        rows = self.conn.execute("SELECT text FROM segments WHERE start >= ? AND start < ? AND end > ? ORDER BY id", (a - MAX_SPAN, b, a))
        return " ".join(r["text"] for r in rows)

    def window_words(self, a: float, b: float) -> list[Word]:
        """Words overlapping ``[a, b]`` with times clamped to the window (absolute seconds)."""
        rows = self.conn.execute(
            "SELECT start, end, source_start, source_end, text, pseudo "
            "FROM words WHERE start >= ? AND start < ? AND end > ? ORDER BY start, rowid",
            (a - MAX_SPAN, b, a),
        )
        return [Word(max(r["start"], a), min(r["end"], b), r["text"], bool(r["pseudo"]), r["source_start"], r["source_end"]) for r in rows]

    # -- clips ----------------------------------------------------------------------------------
    def save_moment(self, kind: str, scene: str, n: int, m: Moment) -> int:
        """Register a selected clip as ``pending`` and return its id."""
        cur = self.conn.execute(
            "INSERT INTO clips(kind, scene, n, start, end, source_start, source_end, score, llm_score, title, caption, text, status) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?, 'pending')",
            (
                kind,
                scene,
                n,
                m.start,
                m.end,
                m.source_start if m.source_start is not None else m.start,
                m.source_end if m.source_end is not None else m.end,
                m.score,
                m.llm_score,
                m.title,
                m.caption,
                m.text,
            ),
        )
        assert cur.lastrowid is not None
        return cur.lastrowid

    def finish_clip(
        self,
        clip_id: int,
        *,
        ok: bool,
        file: str = "",
        size: tuple[int, int] = (0, 0),
        trimmed: float = 0.0,
        wall: float = 0.0,
        error: str = "",
        peak_rss: int = 0,
    ) -> None:
        """Record the render outcome of a clip (plus the worker's own peak RSS when known)."""
        self.conn.execute(
            "UPDATE clips SET status=?, file=?, width=?, height=?, trimmed=?, wall=?, error=?, peak_rss=? WHERE id=?",
            ("done" if ok else "failed", file, size[0], size[1], trimmed, wall, error, int(max(peak_rss, 0)), clip_id),
        )

    def max_peak_rss(self) -> int:
        """Peak RSS (bytes) of any clip rendered in this database, 0 when none did."""
        row = self.conn.execute("SELECT COALESCE(MAX(peak_rss), 0) FROM clips").fetchone()
        return int(row[0]) if row else 0

    def clips(self, kind: str | None = None) -> list[ClipRow]:
        """Clip rows (optionally of one kind) in creation order."""
        where, args = ("WHERE kind=?", (kind,)) if kind else ("", ())
        return [cast(ClipRow, dict(r)) for r in self.conn.execute(f"SELECT * FROM clips {where} ORDER BY id", args)]  # noqa: S608

    # -- cache blobs ----------------------------------------------------------------------------
    def kv_get(self, key: str) -> bytes | None:
        """A cached blob (its access time is refreshed only past a 30 s grace window) or ``None``."""
        row = self.conn.execute("SELECT v, atime FROM kv WHERE k=?", (key,)).fetchone()
        if row is None:
            return None
        now = time.time()
        if now - float(row[1]) > 30.0:  # one write per blob per half-minute, not one per read
            self.conn.execute("UPDATE kv SET atime=? WHERE k=?", (now, key))
        return bytes(row["v"])

    def kv_put(self, key: str, value: bytes) -> None:
        """Store or replace a blob."""
        self.conn.execute("INSERT OR REPLACE INTO kv(k, v, size, atime) VALUES (?,?,?,?)", (key, value, len(value), time.time()))

    def kv_evict(self, max_bytes: int) -> None:
        """Delete least-recently-used blobs until the total size is at most ``max_bytes``. Batched in one transaction."""
        excess = self.conn.execute("SELECT COALESCE(SUM(size), 0) - ? FROM kv", (max_bytes,)).fetchone()[0]
        if excess <= 0:
            return
        doomed: list[tuple[str]] = []
        for row in self.conn.execute("SELECT k, size FROM kv ORDER BY atime").fetchall():
            doomed.append((row["k"],))
            excess -= row["size"]
            if excess <= 0:
                break
        with self.transaction():
            self.conn.executemany("DELETE FROM kv WHERE k=?", doomed)


#: Sentence-final punctuation (Latin, CJK, Arabic, Devanagari).
SENTENCE_ENDERS = (".", "?", "!", "\u2026", "\u3002", "\uff01", "\uff1f", "\u061f", "\u0964", "\u0965")
#: Closing marks that may follow the final punctuation ("Done.", "Done.)", "Done.]").
_CLOSERS = " \"'\u201d\u2019)]\u00bb\u300d\u300f}\u3011\u3009\u300b\uff09"


def ends_sentence(text: str) -> bool:
    """Whether ``text`` ends a sentence (terminal punctuation, ignoring closing quotes/brackets)."""
    return text.strip().rstrip(_CLOSERS).endswith(SENTENCE_ENDERS)


def is_boundary(text: str, gap_to_next: float | None) -> bool:
    """Does a segment end a sentence? (terminal punctuation, a pause >= 0.6 s, or the last segment)."""
    return ends_sentence(text) or gap_to_next is None or gap_to_next >= 0.6


class MemoryLRU:
    """A dictionary of bytes limited by total size; least recently used entries are evicted first."""

    def __init__(self, budget: int) -> None:
        self.budget = budget
        self.size = 0
        self._items: OrderedDict[str, bytes] = OrderedDict()

    def get(self, key: str) -> bytes | None:
        """The value, marked most recently used. Empty values are first-class entries, so membership is used."""
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]
        return None

    def put(self, key: str, value: bytes) -> None:
        """Insert ``value``; one larger than the whole budget is not kept."""
        old = self._items.pop(key, None)
        self.size -= len(old) if old is not None else 0
        if len(value) <= self.budget:
            self._items[key] = value
            self.size += len(value)
        if self.size > self.budget:
            self.resize(self.budget)

    def resize(self, budget: int) -> None:
        """Set a new budget, evicting immediately if it shrank."""
        self.budget = budget
        while self._items and self.size > budget:
            self.size -= len(self._items.popitem(last=False)[1])


class Cache:
    """Bytes / NumPy-array cache: RAM LRU in front of the SQLite ``kv`` table.

    The RAM budget follows :meth:`ResourceMonitor.cache_budget`, re-evaluated by :meth:`trim` after every
    traced operation.
    """

    def __init__(self, store: Store, monitor: ResourceMonitor) -> None:
        self.store, self.monitor = store, monitor
        self._closed = False
        self.mem = MemoryLRU(monitor.cache_budget())
        monitor.register_trim_hook(self.trim)

    def close(self) -> None:
        """Detach from the monitor (call before closing the :class:`Store`); safe to call twice."""
        if self._closed:
            return
        self._closed = True
        self.monitor.unregister_trim_hook(self.trim)

    def trim(self) -> None:
        """Re-balance: resize the RAM tier to the current budget and cap the blob space in SQLite."""
        budget = self.monitor.cache_budget()
        self.mem.resize(budget)
        self.store.kv_evict(CACHE_DISK_MB * MB)

    def memoize_array(self, key: str, producer: Callable[[], NDArray[_DType]]) -> NDArray[_DType]:
        """The cached array for ``key``, computing (and caching, zlib-compressed) it with ``producer`` on a miss."""
        blob = self.mem.get(key)
        if blob is None:
            blob = self.store.kv_get(key)
            if blob is None:
                buf = io.BytesIO()
                np.save(buf, producer(), allow_pickle=False)
                blob = zlib.compress(buf.getvalue(), 1)
                self.store.kv_put(key, blob)
            self.mem.put(key, blob)
        return cast(NDArray[_DType], np.load(io.BytesIO(zlib.decompress(blob)), allow_pickle=False))
