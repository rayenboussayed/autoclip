"""Clip audio: decoding a window, denoise + loudness, pause / filler removal and the kept-ranges timeline."""

from __future__ import annotations

import bisect
import importlib.util
import logging
import os
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .derive.constants import AUDIO_HIGHPASS_HZ, AUDIO_TARGET_DBFS, DENOISE_STRENGTH, SILENCE_KEEP_PADDING, SILENCE_MIN_SECONDS
from .log import traced
from .media import AUDIO_SR, decode_audio
from .models import Word

F32 = NDArray[np.float32]
Keep = list[tuple[float, float]]


#: Noise reduction runs on pieces of this length so a long clip never needs one huge spectrogram in RAM.
DENOISE_CHUNK_SECONDS = 60


def load_window_audio(src: Path, start: float, dur: float, highpass: float = 0, fft_denoise: bool = False) -> F32:
    """``[start, start+dur]`` as mono float32 @ 44.1 kHz, optionally high-passed / FFT-denoised by ffmpeg."""
    filters = ([f"highpass=f={highpass}"] if highpass else []) + (["afftdn=nf=-30"] if fft_denoise else [])
    return decode_audio(src, start, dur, AUDIO_SR, filters)


def piece_bounds(n: int, step: int, minimum: int) -> list[tuple[int, int]]:
    """Split ``n`` samples into pieces of about ``step``; a tail shorter than ``minimum`` joins the previous piece."""
    edges = [*range(0, n, step), n]
    if len(edges) > 2 and n - edges[-2] < minimum:
        del edges[-2]
    return list(pairwise(edges))


def frame_db(x: F32, win: float = 0.02, sr: int = AUDIO_SR) -> NDArray[np.float64]:
    """RMS level in dB per ``win`` seconds at sample rate ``sr`` (always at least one frame)."""
    n = int(sr * win)
    k = max(len(x) // n, 1)
    frame = x[: k * n].reshape(k, n) if len(x) >= k * n else np.resize(x, k * n).reshape(k, n)
    rms = np.sqrt(np.mean(frame**2, axis=1) + 1e-12)
    return np.asarray(20 * np.log10(rms + 1e-9), dtype=np.float64)


log = logging.getLogger("autoclip")


def _noisereduce_available() -> bool:
    """Whether the optional ``noisereduce`` package can actually be imported."""
    if importlib.util.find_spec("noisereduce") is None:
        return False
    try:
        import noisereduce  # noqa: F401
    except Exception:  # pragma: no cover
        return False  # pragma: no cover
    return True


@traced("enhance_audio")
def enhance_audio(src: Path, start: float, dur: float, threads: int, *, enhance: bool = True, denoise: bool = True) -> F32:
    """Window audio, optionally high-passed, denoised, loudness-normalised (speech frames only) and soft-limited.

    ``enhance``/``denoise`` let the caller exercise either stage; muted clips never decode audio elsewhere.
    """
    if not enhance and not denoise:
        return load_window_audio(src, start, dur)
    have_nr = _noisereduce_available()
    use_nr = denoise and have_nr
    fft = denoise and not use_nr
    highpass = AUDIO_HIGHPASS_HZ if enhance else 0.0
    x: F32 = load_window_audio(src, start, dur, highpass, fft_denoise=fft)
    if use_nr and len(x) >= AUDIO_SR:  # clips under a second are too short to estimate noise from
        import noisereduce

        # Windows has no fork: joblib/loky pickles SpectralGate's bound method for the worker and
        # fails to un-serialize it there, killing every denoised clip. Serial is deterministic and
        # the chunks are seconds long, so the pool buys nothing on a CI runner anyway.
        n_jobs = 1 if os.name == "nt" else threads
        pieces = [
            noisereduce.reduce_noise(y=x[a:b], sr=AUDIO_SR, stationary=False, n_jobs=n_jobs, prop_decrease=DENOISE_STRENGTH)
            for a, b in piece_bounds(len(x), DENOISE_CHUNK_SECONDS * AUDIO_SR, AUDIO_SR)
        ]
        x = np.concatenate(pieces).astype(np.float32)
    if not enhance:
        return x
    db = frame_db(x)
    active = db > np.percentile(db, 95) - 25  # speech frames only
    n = int(AUDIO_SR * 0.02)
    frames = (x[: len(db) * n] if len(x) >= len(db) * n else np.resize(x, len(db) * n)).reshape(len(db), n)[active]
    if frames.size == 0:
        return x  # no speech frames detected: leave the level untouched
    rms_db = 20 * np.log10(np.sqrt(np.mean(frames**2)) + 1e-9)
    x = x * np.float32(10 ** (float(np.clip(AUDIO_TARGET_DBFS - rms_db, -12, 24)) / 20))
    knee, ceiling = 0.8, 0.95  # soft limiter: stays under -0.45 dBFS so AAC encoding cannot clip
    over = np.abs(x) > knee
    x[over] = np.sign(x[over]) * (knee + (ceiling - knee) * np.tanh((np.abs(x[over]) - knee) / (ceiling - knee)))
    return x


def is_filler(text: str, fillers: set[str]) -> bool:
    """Is ``text`` (ignoring case and punctuation) a filler word?"""
    return "".join(c for c in text.lower() if c.isalnum() or c == "_") in fillers


def _within_minimum(cut: list[tuple[float, float]], dur: float, min_out: float) -> list[tuple[float, float]]:
    """Give cuts back until what is left is at least ``min_out`` seconds long.

    The smallest cuts are given back first - the fillers (a few hundred milliseconds) before the
    long pauses - so the clip keeps the silence removal that matters most.
    """
    if min_out <= 0:
        return cut
    remaining = list(cut)
    while remaining and dur - sum(b - a for a, b in remaining) < min_out:
        remaining.remove(min(remaining, key=lambda c: c[1] - c[0]))
    return remaining


@traced("compute_keep", logging.DEBUG)
def compute_keep(
    x: F32,
    words: Sequence[Word],
    dur: float,
    fillers: Sequence[str] | set[str] | frozenset[str] = (),
    min_out: float = 0.0,
) -> Keep:
    """Ranges ``(a, b)`` of the window (seconds) to KEEP after shortening long pauses and cutting fillers.

    ``min_out`` is the length the clip must keep: when the trimming would go below it, the least
    important cuts are given back, so a clip never ends up shorter than the user asked for.
    """
    whole = [(0.0, dur)]
    db, step = frame_db(x), 0.02
    # 8 dB over the quiet tenth, at least 18 dB under the loud part, never below -70 dB
    quiet = float(min(np.percentile(db, 10) + 8, np.percentile(db, 95) - 18))
    thr = max(quiet, -70.0)
    edges = np.diff(np.concatenate([[0], (db < thr).astype(np.int8), [0]]))  # run-length encode the silent frames
    cut = [
        (float(i) * step + SILENCE_KEEP_PADDING, float(j) * step - SILENCE_KEEP_PADDING)
        for i, j in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
        if (j - i) * step >= SILENCE_MIN_SECONDS
    ]
    cut = [(a, b) for a, b in cut if b - a > 0.05]
    filler_set = {f.lower() for f in fillers}
    cut += [(max(0.0, w.start - 0.03), min(dur, w.end + 0.03)) for w in words if not w.pseudo and is_filler(w.text, filler_set)]
    cut = _within_minimum(sorted(cut), dur, min_out)
    keep: Keep = []
    t = 0.0
    for a, b in cut:  # sweep: the gaps between removed ranges are what we keep
        if a - t > 0.15:
            keep.append((t, a))
        t = max(t, b)
    if dur - t > 0.15:
        keep.append((t, dur))
    kept = sum(b - a for a, b in keep)
    return keep if kept >= max(3.0, 0.4 * dur) else whole


class Timeline:
    """Maps source-window time to trimmed-clip time for a sorted list of kept ranges."""

    def __init__(self, keep: Keep) -> None:
        self.keep = keep
        self.starts = [a for a, _b in keep]
        self.offsets = np.concatenate([[0.0], np.cumsum([b - a for a, b in keep])])
        self.total = float(self.offsets[-1])

    def map_range(self, s: float, e: float) -> tuple[float, float] | None:
        """``[s, e]`` on the trimmed timeline, or ``None`` if it lies entirely in removed parts.

        The kept ranges are sorted and disjoint, so binary search finds the first one that can
        overlap: rescanning every range per word made captions quadratic on long clips.
        """
        hits: list[tuple[float, float]] = []
        for index in range(max(bisect.bisect_right(self.starts, s) - 1, 0), len(self.keep)):
            a, b = self.keep[index]
            if a >= e:  # nothing later can overlap either
                break
            if min(e, b) - max(s, a) > 0.02:
                offset = self.offsets[index]
                hits.append((max(s, a) - a + offset, min(e, b) - a + offset))
        return (hits[0][0], hits[-1][1]) if hits else None


def build_audio(x: F32, keep: Keep, total_out: float) -> F32:
    """Concatenate the kept ranges with 4 ms de-click ramps, padded / cut to exactly ``total_out`` seconds."""
    fade = int(0.004 * AUDIO_SR)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    pieces = []
    for a, b in keep:
        piece = x[int(a * AUDIO_SR) : int(b * AUDIO_SR)]
        if len(keep) > 1 and len(piece) > 2 * fade:
            piece = piece.copy()  # a view would write the ramp back into the source audio
            piece[:fade] *= ramp
            piece[-fade:] *= ramp[::-1]
        pieces.append(piece)
    n = round(total_out * AUDIO_SR)
    out = np.zeros(n, dtype=np.float32)  # one destination buffer, not pad + slice + astype
    if not pieces:
        return out
    joined = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    count = min(len(joined), n)
    out[:count] = joined[:count]
    return out
