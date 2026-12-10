"""Report-only performance smoke checks over fixed fixtures (opt-in: ``AUTOCLIP_PERF_TESTS=1``).

These are not timing gates: CI hardware varies too much for a wall-clock assertion. Each check
runs a real hotspot (the silence scan, moment scoring, caption chunking) over deterministic
input, prints its elapsed time (run with ``-s`` to see it), asserts the result is well-formed,
and only fails on an order-of-magnitude blowup (60 s), which is the signature of an accidental
quadratic (or worse) regression. Trends belong in the printed numbers, not in assertions.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from autoclip.core.captions import Chunk, make_chunks
from autoclip.core.media import probe
from autoclip.core.moments import audio_features, build_lexicons, scene_score, text_candidates, text_features
from autoclip.core.speech import SpeechScan, scan_audio
from autoclip.core.transcript import load_transcript_file
from tests.support import Media, make_cfg

pytestmark = pytest.mark.perf

#: Generous ceiling: only an algorithmic blowup (seconds -> minutes) trips it.
_LIMIT_SECONDS = 60.0


def _timed(label: str, work: Callable[[], None]) -> None:
    """Run ``work``, print its wall time, and fail only on a blowup past the ceiling."""
    start = time.perf_counter()
    work()
    elapsed = time.perf_counter() - start
    print(f"perf {label}: {elapsed:.3f}s")
    assert elapsed < _LIMIT_SECONDS, f"{label} took {elapsed:.1f}s (limit {_LIMIT_SECONDS:.0f}s) — possible algorithmic regression"


def test_scan_audio_perf(media: Media) -> None:
    info = probe(media.video)
    scan: SpeechScan | None = None

    def work() -> None:
        nonlocal scan
        scan = scan_audio(media.video, info)

    _timed("scan_audio(40s fixture)", work)
    assert scan is not None and scan.intervals and scan.energy_db.size > 0


def test_moments_scoring_perf(media: Media, tmp_path: Path) -> None:
    """Candidate generation + features + every scene's scoring over a long synthetic transcript."""
    cfg = make_cfg(media, tmp_path)
    # 2,000 half-second segments (~17 min): long enough that an accidental O(n^2) would show.
    segs = [
        (i * 0.5, i * 0.5 + 0.5, (f"Sentence number {i} is here and it is great?" if i % 7 == 0 else f"Sentence number {i} is here."), True)
        for i in range(2000)
    ]
    lex, kwfn = build_lexicons(cfg, None)
    n_cands = 0
    all_scores: list[NDArray[np.float64]] = []

    def work() -> None:
        nonlocal n_cands, all_scores
        cands = text_candidates(segs, cfg.clips.kind("long"), 1000.0)
        db = np.zeros(2000, dtype=np.float32)  # 0.5 s energy frames for 1,000 s (values are irrelevant here)
        feats = audio_features(cands, db) | text_features(cands, segs, lex, kwfn)
        n_cands = len(cands)
        all_scores = [scene_score(feats, scene, kwfn is not None) for scene in cfg.clips.scene_list()]

    _timed("moments scoring (2000 segments)", work)
    assert n_cands > 0
    for score_row in all_scores:
        assert np.all(np.isfinite(score_row))


def test_make_chunks_perf(media: Media, tmp_path: Path) -> None:
    cfg = make_cfg(media, tmp_path)
    words = [w for seg in load_transcript_file(media.transcript) for w in seg.words]
    chunks: list[Chunk] = []

    def work() -> None:
        for _ in range(20):
            chunks[:] = make_chunks(words, cfg.captions, 1080)

    _timed("make_chunks x20 (fixture words)", work)
    assert chunks
