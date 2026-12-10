"""Media probing / analysis and the audio pipeline (real ffmpeg, tiny fixtures)."""

from __future__ import annotations

import builtins
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import autoclip.core.media as media_mod
from autoclip.core import audio, media
from autoclip.core.audio import Timeline, build_audio, compute_keep, enhance_audio, frame_db, is_filler, load_window_audio, piece_bounds
from autoclip.core.errors import AutoclipError
from autoclip.core.media import (
    AUDIO_SR,
    FRAME,
    decode_audio,
    ffmpeg_exe,
    frame_energy_db,
    probe,
    snap_to_quiet,
    trim_video,
)
from autoclip.core.models import Word

from ..support import Media

TONE = (0.3 * np.sin(2 * np.pi * 220 * np.arange(2 * AUDIO_SR) / AUDIO_SR)).astype(np.float32)


# ---- media ---------------------------------------------------------------------------------------
def test_ffmpeg_exe_prefers_path_then_bundle_then_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    media.ffmpeg_exe.cache_clear()
    monkeypatch.setattr(shutil, "which", lambda _n: "/usr/bin/ffmpeg")
    assert media.ffmpeg_exe() == "/usr/bin/ffmpeg"
    media.ffmpeg_exe.cache_clear()
    monkeypatch.setattr(shutil, "which", lambda _n: None)
    assert Path(media.ffmpeg_exe()).exists()  # imageio-ffmpeg's bundled binary
    media.ffmpeg_exe.cache_clear()
    media.bundled_ffmpeg_exe.cache_clear()
    real_import = builtins.__import__

    def no_imageio(name: str, *a: Any, **k: Any) -> Any:
        if name == "imageio_ffmpeg":
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_imageio)
    with pytest.raises(AutoclipError, match="ffmpeg not found"):
        media.ffmpeg_exe()
    monkeypatch.undo()
    media.ffmpeg_exe.cache_clear()


def test_probe(media: Media, tmp_path: Path) -> None:
    info = probe(media.video)
    assert (info.width, info.height, info.has_audio) == (320, 180, True)
    assert info.duration == pytest.approx(40, abs=0.5) and info.fps == pytest.approx(15)
    assert not probe(media.silent).has_audio
    wav = tmp_path / "a.wav"
    subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-f", "lavfi", "-i", "sine=d=1", str(wav)], check=True)
    with pytest.raises(AutoclipError, match="no video stream"):
        probe(wav)
    (tmp_path / "junk.mp4").write_text("not a video")
    with pytest.raises(AutoclipError, match="cannot read"):
        probe(tmp_path / "junk.mp4")


def test_trim_video_re_encodes_an_exact_range(media: Media, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = trim_video(media.video, tmp_path / "cut.mkv", 2.0, 5.5)
    assert out.exists() and probe(out).duration == pytest.approx(3.5, abs=0.35)
    assert probe(out).has_audio
    # the container duration alone can come from the audio stream, so check the video frames too
    import av

    with av.open(str(out)) as container:
        video = container.streams.video[0]
        time_base = video.time_base
        assert time_base is not None
        stamps = [frame.pts * float(time_base) for frame in container.decode(video=0) if frame.pts is not None]
    assert stamps and stamps[-1] - stamps[0] == pytest.approx(3.5, abs=0.35)
    with pytest.raises(AutoclipError, match="cannot trim"):
        trim_video(tmp_path / "missing.mp4", tmp_path / "x.mkv", 0.0, 1.0)
    monkeypatch.setattr(media_mod, "ffmpeg_exe", lambda: "false")
    with pytest.raises(AutoclipError, match="cannot trim"):
        trim_video(media.video, tmp_path / "bad.mkv", 0.0, 1.0)


def test_energy_track_sees_speech_and_pauses(media: Media, monkeypatch: pytest.MonkeyPatch) -> None:
    db = frame_energy_db(media.video)
    assert len(db) == pytest.approx(80, abs=2)
    assert db[1] > db[7] + 20  # 0.5-1 s is speech, 3.5-4 s is the pause
    # a file with no audio stream makes ffmpeg fail: that is a real error, not a flat track
    with pytest.raises(AutoclipError, match="cannot analyse"):
        frame_energy_db(media.silent)
    monkeypatch.setattr(media_mod, "ffmpeg_exe", lambda: "false")
    with pytest.raises(AutoclipError, match="cannot analyse"):
        frame_energy_db(media.video)


def test_external_env_strips_the_frozen_library_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """A frozen build must not leak its bundled libs (libssl) into a system ffmpeg subprocess."""
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("DYLD_LIBRARY_PATH", raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", None, raising=False)
    assert media.external_env() is None  # a normal run inherits the environment untouched
    monkeypatch.setattr(sys, "_MEIPASS", "/tmp/app/_internal")
    assert media.external_env() is None  # frozen, but nothing of it in the environment
    pathsep = os.pathsep
    monkeypatch.setenv("LD_LIBRARY_PATH", f"/usr/lib{pathsep}/tmp/app/_internal")
    monkeypatch.setenv("DYLD_LIBRARY_PATH", "/tmp/app/_internal")
    monkeypatch.setenv("PATH", f"/tmp/app/_internal{pathsep}/usr/bin")
    env = media.external_env()
    assert env is not None
    assert env["LD_LIBRARY_PATH"] == "/usr/lib"
    assert "DYLD_LIBRARY_PATH" not in env  # only the bundled folder was there
    assert env["PATH"] == "/usr/bin"


def test_snap_helpers() -> None:
    db = np.array([-10, -10, -50, -10, -10, -10], dtype=np.float32)
    assert snap_to_quiet(db, 1.2, 1.5, 3.0) == pytest.approx(2 * FRAME + FRAME / 2)
    assert snap_to_quiet(db, 0.0, 0.0, 3.0) == 0.0  # empty search range keeps t


# ---- audio ---------------------------------------------------------------------------------------
def test_load_window_audio_length_and_filters(media: Media) -> None:
    x = load_window_audio(media.video, 0.0, 2.0)
    assert x.dtype == np.float32 and len(x) == 2 * AUDIO_SR and np.abs(x).max() > 0.1
    assert len(load_window_audio(media.video, 0.0, 1.0, highpass=80, fft_denoise=True)) == AUDIO_SR
    assert len(load_window_audio(media.video, 39.5, 3.0)) == 3 * AUDIO_SR  # past the end: zero padded


def test_frame_db_handles_short_input() -> None:
    assert len(frame_db(np.zeros(5, np.float32))) == 1
    assert len(frame_db(np.zeros(AUDIO_SR, np.float32))) == 50
    assert len(frame_db(np.zeros(16000, np.float32), sr=16000)) == 50  # 20 ms frames at the caller's rate


def test_enhance_audio_normalises_loudness_and_limits_peaks(media: Media) -> None:
    x = enhance_audio(media.video, 0.0, 3.0, 1)
    assert len(x) == 3 * AUDIO_SR and np.abs(x).max() <= 0.95
    speech = x[: AUDIO_SR * 2]
    assert 20 * np.log10(np.sqrt(np.mean(speech**2))) == pytest.approx(-16, abs=4)


def test_enhance_audio_off_and_auto_without_noisereduce(media: Media, monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(enhance_audio(media.video, 0.0, 1.0, 1, enhance=False)) == AUDIO_SR
    monkeypatch.setattr(importlib.util, "find_spec", lambda _n: None)
    assert len(enhance_audio(media.video, 0.0, 1.0, 1)) == AUDIO_SR  # falls back to ffmpeg afftdn


def test_enhance_audio_respects_the_skip_switches(media: Media, monkeypatch: pytest.MonkeyPatch) -> None:
    """``skip.audio_enhance`` and ``skip.denoise`` are independent; ``cfg.enhance`` still turns both off."""
    calls: list[tuple[float, bool]] = []

    def fake(src: Any, start: float, dur: float, highpass: float = 0, fft_denoise: bool = False) -> Any:
        calls.append((highpass, fft_denoise))
        return TONE[: int(dur * AUDIO_SR)].copy()

    monkeypatch.setattr(audio, "load_window_audio", fake)
    monkeypatch.setattr(audio, "_noisereduce_available", lambda: False)  # deterministic: ffmpeg afftdn path
    raw = enhance_audio(media.video, 0.0, 2.0, 1, enhance=False, denoise=False)
    assert calls[-1] == (0.0, False) and np.array_equal(raw, TONE)
    denoised = enhance_audio(media.video, 0.0, 2.0, 1, enhance=False, denoise=True)
    assert calls[-1] == (0.0, True) and np.array_equal(denoised, TONE)  # denoised, but the level is untouched
    enhanced = enhance_audio(media.video, 0.0, 2.0, 1, enhance=True, denoise=False)
    assert calls[-1] == (80.0, False)
    assert 20 * np.log10(np.sqrt(np.mean(enhanced**2))) == pytest.approx(-16, abs=4)
    master = enhance_audio(media.video, 0.0, 2.0, 1, enhance=False, denoise=False)
    assert calls[-1] == (0.0, False) and np.array_equal(master, TONE)


def test_enhance_audio_noisereduce_unavailable_falls_back(media: Media, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio, "_noisereduce_available", lambda: False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _n: None)
    assert len(enhance_audio(media.video, 0.0, 1.0, 1)) == AUDIO_SR


def test_enhance_audio_without_speech_frames_returns_the_decoded_window(media: Media, monkeypatch: pytest.MonkeyPatch) -> None:
    """No frame clears the speech threshold: the level is left untouched, with no NaN/inf introduced."""
    monkeypatch.setattr(audio, "_noisereduce_available", lambda: False)  # deterministic: ffmpeg afftdn path
    # A constant finite level always leaves the loudest frame active (max > p95 - 25), so the constant is NaN.
    monkeypatch.setattr(audio, "frame_db", lambda _x: np.full(4, np.nan))
    decoded = load_window_audio(media.video, 0.0, 1.0, 80.0, fft_denoise=True)
    out = enhance_audio(media.video, 0.0, 1.0, 1)
    assert len(out) == AUDIO_SR
    assert np.array_equal(out, decoded)
    assert np.isfinite(out).all()


def test_enhance_audio_all_silent_input_is_returned_unchanged(tmp_path: Path) -> None:
    """Digital silence stays finite and untouched: the level pass must never turn it into NaN/inf.

    Silence has a constant finite frame level, so every frame clears the speech threshold and this
    does not reach the ``frames.size == 0`` guard (covered by the test above); it pins the outcome.
    """
    wav = tmp_path / "silence.wav"
    subprocess.run(
        [ffmpeg_exe(), "-y", "-v", "error", "-f", "lavfi", "-i", f"anullsrc=r={AUDIO_SR}:cl=mono", "-t", "1", str(wav)],
        check=True,
    )
    out = enhance_audio(wav, 0.0, 1.0, 1, denoise=False)
    assert len(out) == AUDIO_SR
    assert np.isfinite(out).all()
    assert np.array_equal(out, np.zeros(AUDIO_SR, np.float32))


def test_is_filler() -> None:
    assert is_filler("Um,", {"um"}) and is_filler("UH.", {"uh"}) and not is_filler("umbrella", {"um"})


def test_compute_keep_shortens_pauses_and_cuts_fillers(monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.concatenate([TONE, np.zeros(2 * AUDIO_SR, np.float32), TONE])
    keep = compute_keep(x, [Word(0.2, 0.5, "um,")], 6.0, frozenset({"um"}))
    assert len(keep) >= 2 and sum(b - a for a, b in keep) < 5.0
    assert compute_keep(x, [], 6.0, frozenset())[0][0] == 0.0
    monkeypatch.setattr(audio, "SILENCE_MIN_SECONDS", 9.0)  # pauses shorter than this stay
    assert compute_keep(x, [Word(0.2, 0.5, "um", pseudo=True)], 6.0, frozenset()) == [(0.0, 6.0)]
    assert compute_keep(np.zeros(2 * AUDIO_SR, np.float32), [], 2.0, frozenset()) == [(0.0, 2.0)]  # never gut a clip


def test_compute_keep_handles_a_cut_at_each_edge() -> None:
    x = np.ones(6 * AUDIO_SR, np.float32)
    words = [Word(0.0, 0.1, "um"), Word(5.9, 6.0, "uh")]
    keep = compute_keep(x, words, 6.0, frozenset({"um", "uh"}))
    assert keep and keep[0][0] > 0.0 and keep[-1][1] <= 6.0


def test_compute_keep_never_cuts_below_the_requested_length() -> None:
    """The trimming may not shorten the clip below the minimum the user asked for."""
    x = np.concatenate([TONE, np.zeros(2 * AUDIO_SR, np.float32), TONE])
    words = [Word(0.2, 0.5, "um,"), Word(0.6, 0.9, "uh,")]
    free = compute_keep(x, words, 6.0, frozenset())
    assert sum(b - a for a, b in free) < 5.0
    limited = compute_keep(x, words, 6.0, frozenset(), 5.5)
    assert sum(b - a for a, b in limited) >= 5.5  # the clip keeps its minimum
    # the fillers are given back before the long pause
    assert any(a < 0.3 < b for a, b in limited)


def test_compute_keep_gives_back_as_little_as_possible() -> None:
    """Only as much as needed is given back: a longer minimum keeps more of the trimming."""
    x = np.concatenate([TONE, np.zeros(2 * AUDIO_SR, np.float32), TONE])
    words = [Word(0.2, 0.5, "um,")]
    a = compute_keep(x, words, 6.0, frozenset(), 4.0)
    b = compute_keep(x, words, 6.0, frozenset(), 5.0)
    assert sum(x1 - x0 for x0, x1 in a) <= sum(x1 - x0 for x0, x1 in b)


def test_timeline_maps_time_and_drops_removed_parts() -> None:
    tl = Timeline([(0.0, 2.0), (5.0, 8.0)])
    assert tl.total == 5.0
    assert tl.map_range(1.0, 1.5) == (1.0, 1.5) and tl.map_range(5.5, 6.0) == (2.5, 3.0)
    assert tl.map_range(1.0, 6.0) == (1.0, 3.0)
    assert tl.map_range(3.0, 4.0) is None


def test_build_audio_pads_cuts_and_declicks() -> None:
    x = np.ones(5 * AUDIO_SR, np.float32)
    y = build_audio(x, [(0.0, 1.0), (2.0, 3.0)], 2.5)
    assert len(y) == round(2.5 * AUDIO_SR) and y[0] == 0.0 and y[AUDIO_SR // 2] == 1.0 and y[-1] == 0.0
    assert len(build_audio(x, [(0.0, 1.0)], 0.5)) == AUDIO_SR // 2
    assert build_audio(x, [(0.0, 1.0)], 1.0)[0] == 1.0  # a single range is not ramped
    silent = build_audio(x, [], 1.0)  # nothing kept: a full-length silent buffer
    assert len(silent) == AUDIO_SR and not silent.any()


def test_ffmpeg_failure_is_loud(tmp_path: Path) -> None:
    with pytest.raises(subprocess.CalledProcessError):
        load_window_audio(tmp_path / "missing.mp4", 0.0, 1.0)


def test_decode_audio_timeout_then_success(media: Media, monkeypatch: pytest.MonkeyPatch) -> None:
    __import__("autoclip.core.media", fromlist=["x"])
    import subprocess

    real_run = subprocess.run
    counter = {"n": 0}

    def fake_run(cmd: list[str], *a: Any, **k: Any) -> subprocess.CompletedProcess[bytes]:
        counter["n"] += 1
        if counter["n"] == 1:
            raise subprocess.TimeoutExpired(cmd, 0.1)
        return real_run(cmd, *a, **k)

    monkeypatch.setattr("autoclip.core.media.subprocess.run", fake_run)
    samples = decode_audio(media.video, 0.0, 1.0, 16000)
    assert len(samples) == 16000


def test_decode_audio_drains_output_beyond_the_read_buffer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """When ffmpeg produces more than the preallocated tail, the extra bytes are drained, not left in the pipe."""
    capacity = 16000 + (1 << 18)  # samples requested + tail, in samples; the view is 4x that in bytes

    class Stdout:
        def __init__(self) -> None:
            self.pos = 0

        def readinto(self, view: Any) -> int:
            n = min(len(view), 4 * capacity + 64 - self.pos)
            if n <= 0:
                return 0
            view[:n] = bytes(n)
            self.pos += n
            return n

        def read(self, _n: int) -> bytes:
            return b""

    class Proc:
        def __init__(self) -> None:
            self.stdout = Stdout()

        def __enter__(self) -> Proc:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def wait(self) -> int:
            return 0

    monkeypatch.setattr("autoclip.core.media.subprocess.Popen", lambda *a, **k: Proc())
    samples = decode_audio(tmp_path / "never-opened.mp4", 0.0, 1.0, 16000)
    assert len(samples) == 16000 and not samples.any()


def test_decode_audio_at_any_sample_rate(media: Media) -> None:
    whisper = decode_audio(media.video, 1.0, 2.0, 16000)
    assert whisper.dtype == np.float32 and len(whisper) == 32000 and np.abs(whisper).max() > 0.1
    assert len(decode_audio(media.video, 0.0, 1.0, 44100, ["highpass=f=80"])) == 44100
    assert len(decode_audio(media.video, 39.0, 4.0, 16000)) == 64000  # past the end: zero padded to the requested length


def test_piece_bounds_never_leave_a_tiny_tail() -> None:
    assert piece_bounds(100, 40, 10) == [(0, 40), (40, 80), (80, 100)]
    assert piece_bounds(85, 40, 10) == [(0, 40), (40, 85)]  # the 5-sample tail joins the previous piece
    assert piece_bounds(30, 40, 10) == [(0, 30)]


def test_noise_reduction_runs_in_pieces_and_skips_tiny_clips(media: Media, monkeypatch: pytest.MonkeyPatch) -> None:
    import noisereduce

    calls: list[int] = []
    real = noisereduce.reduce_noise

    def counting(**kwargs: Any) -> Any:
        calls.append(len(kwargs["y"]))
        return real(**kwargs)

    monkeypatch.setattr(noisereduce, "reduce_noise", counting)
    monkeypatch.setattr(audio, "DENOISE_CHUNK_SECONDS", 2)
    x = enhance_audio(media.video, 0.0, 5.0, 1)
    assert len(x) == 5 * AUDIO_SR and calls == [2 * AUDIO_SR, 2 * AUDIO_SR, AUDIO_SR]  # a tail of >= 1 s is its own piece
    calls.clear()
    enhance_audio(media.video, 0.0, 4.5, 1)
    assert calls == [2 * AUDIO_SR, round(2.5 * AUDIO_SR)]  # a 0.5 s tail would be too short: it joins the previous piece
    calls.clear()
    enhance_audio(media.video, 0.0, 0.5, 1)
    assert calls == []  # under a second: no noise estimate possible, denoise skipped
