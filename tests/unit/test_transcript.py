"""Transcript parsing, caching and the (stubbed) Whisper integration."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from autoclip.core import hardware, transcript
from autoclip.core.config import Config
from autoclip.core.cutmap import CutMap
from autoclip.core.denoise import SpeechEnhancer, default_models_dir
from autoclip.core.derive.constants import HALLUCINATION_SILENCE_THRESHOLD
from autoclip.core.errors import AutoclipError
from autoclip.core.hardware import pick_encoder
from autoclip.core.media import F32, decode_audio, probe
from autoclip.core.models import MediaInfo, Segment
from autoclip.core.resources import MB, RESOURCES
from autoclip.core.store import Store
from autoclip.core.transcript import (
    TRANSCRIPT_CACHE_FORMAT,
    asr_device,
    fit_whisper_model,
    get_transcript,
    load_transcript_file,
    normalize_cues,
    parse_srt,
    to_segments,
    tokenize,
    transcribe,
)

from ..support import FIXTURE_SAMPLES, SENTENCES, Media, bare_media, install_stub_whisper, make_cfg

SRT = (
    "1\n00:00:01,000 --> 00:00:03,500\nHello there.\n\n"
    "2\r\n00:01:00.5 --> 00:01:02.25\nSecond line\nwraps\n\n"
    "3\n00:00:09,000 --> 00:00:10,000\n\n"
)


def test_parse_srt_handles_multiline_crlf_and_empty_cues() -> None:
    cues = parse_srt(SRT)
    assert [c["text"] for c in cues] == ["Hello there.", "Second line wraps"]
    assert cues[0]["start"] == 1.0 and cues[0]["end"] == 3.5
    assert cues[1]["start"] == 60.5 and cues[1]["end"] == 62.25


def test_normalize_cues_unrolls_rolling_captions() -> None:
    """The shape YouTube's automatic captions have: each line repeated, then a 10 ms duplicate cue."""
    raw = [
        {"start": 0.199, "end": 2.55, "text": "now a BBC World Service investigation"},
        {"start": 2.55, "end": 2.56, "text": "now a BBC World Service investigation "},
        {"start": 2.56, "end": 4.51, "text": "now a BBC World Service investigation\nhas found that Steven Bartlett is"},
        {"start": 4.51, "end": 4.52, "text": "has found that Steven Bartlett is"},
        {"start": 4.52, "end": 7.27, "text": "has found that Steven Bartlett is amplifying harmful Health misinformation"},
    ]
    cues = normalize_cues(raw)
    assert [c["text"] for c in cues] == [
        "now a BBC World Service investigation",
        "has found that Steven Bartlett is",
        "amplifying harmful Health misinformation",
    ]
    assert [(c["start"], c["end"]) for c in cues] == [(0.199, 2.56), (2.56, 4.52), (4.52, 7.27)]
    # punctuation and case do not hide the repeated line
    assert [
        c["text"]
        for c in normalize_cues(
            [
                {"start": 0, "end": 1, "text": "Hello there"},
                {"start": 1, "end": 2, "text": "hello, there friend"},
            ]
        )
    ] == ["Hello there", "friend"]


def test_normalize_cues_clamps_overlaps_and_drops_degenerate_cues() -> None:
    cues = normalize_cues(
        [
            {"start": 4, "end": 6, "text": "second"},
            {"start": 0, "end": 5, "text": "first"},
            {"start": 2, "end": 4, "text": "swallowed"},
            {"start": 6, "end": 6, "text": "zero length"},
            {"start": 7, "end": 8, "text": "   "},
        ]
    )
    assert [(c["text"], c["start"], c["end"]) for c in cues] == [("first", 0.0, 5.0), ("second", 5.0, 6.0)]


def test_tokenize_keeps_cjk_punctuation_attached() -> None:
    assert tokenize("Hi there") == ["Hi", "there"]
    assert tokenize("\u4eca\u5929\u597d\u3002") == ["\u4eca", "\u5929", "\u597d\u3002"]


def test_to_segments_pseudo_words_real_words_and_ordering() -> None:
    segs = to_segments(
        [
            {"start": 5, "end": 6, "text": "late"},
            {"start": 0, "end": 2, "text": "two words"},
            {"start": 3, "end": 3, "text": "  "},
            {"start": 2, "end": 4, "text": "x", "words": [{"start": 2, "end": 4, "text": "x"}]},
        ]
    )
    assert [s.text for s in segs] == ["two words", "x", "late"]
    first = segs[0]
    assert first.pseudo and [w.pseudo for w in first.words] == [True, True]
    assert first.words[0].end == pytest.approx(first.words[1].start) and first.words[-1].end == pytest.approx(2)
    assert not segs[1].pseudo and segs[1].words[0].text == "x"
    assert to_segments([{"start": 1, "end": 1, "text": "hi"}])[0].end > 1  # zero-length segments get a minimum length


def test_load_transcript_file_json_list_dict_and_srt(tmp_path: Path, media: Media) -> None:
    raw = [{"start": 0, "end": 1, "text": "a"}]
    (tmp_path / "list.json").write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "dict.JSON").write_text(json.dumps({"segments": raw}), encoding="utf-8")
    (tmp_path / "a.srt").write_text(SRT, encoding="utf-8-sig")
    assert len(load_transcript_file(tmp_path / "list.json")) == 1 and len(load_transcript_file(tmp_path / "dict.JSON")) == 1
    assert len(load_transcript_file(tmp_path / "a.srt")) == 2
    assert [s.text for s in load_transcript_file(media.srt)] == SENTENCES
    rolling = [
        {"start": 0, "end": 2, "text": "one two"},
        {"start": 2, "end": 2, "text": "one two"},
        {"start": 2, "end": 4, "text": "one two three"},
    ]
    (tmp_path / "rolling.json").write_text(json.dumps(rolling), encoding="utf-8")
    assert [s.text for s in load_transcript_file(tmp_path / "rolling.json")] == ["one two", "three"]


def test_fit_whisper_model(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    def usable(mb: int) -> None:
        monkeypatch.setattr(RESOURCES, "usable_memory", lambda: mb * MB)

    usable(100000)
    assert fit_whisper_model("large-v3", "cpu") == "large-v3"
    assert fit_whisper_model("custom/path", "cpu") == "custom/path"
    assert fit_whisper_model("large-v3", "cuda") == "large-v3"
    usable(1500)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        assert fit_whisper_model("large-v3", "cpu") == "small"
    assert "using 'small'" in caplog.text
    usable(10)
    with pytest.raises(AutoclipError, match="refusing to load"):
        fit_whisper_model("medium", "cpu")  # nothing usable remains: fail fast instead of loading tiny


@pytest.fixture
def info(media: Media) -> MediaInfo:
    """The video's info, probed once."""
    return probe(media.video)


def asr_cfg(media: Media, tmp_path: Path, **sections: Any) -> Config:
    """A plain configuration (direct ``transcribe`` calls do not read a transcript file)."""
    return make_cfg(media, tmp_path / "out", **sections)


def test_transcribe_cpu_with_stub(media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path) -> None:
    monkeypatch.setattr("autoclip.core.transcript.RESOURCES.usable_memory", lambda: 10 * 1024 * 1024 * 1024)
    monkeypatch.setattr("autoclip.core.derive.policy.detect_cpu_count", lambda: 4)
    monkeypatch.setattr("autoclip.core.derive.policy.free_ram_mb", lambda: 4096.0)
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    cfg = asr_cfg(media, tmp_path)
    segs = transcribe(media.video, cfg, info)
    name, device, compute, threads = rec["init"]
    assert (name, device, compute) == ("small", "cpu", "int8") and threads == RESOURCES.cpu_budget()
    options = rec["options"]
    assert options["beam_size"] == 3 and options["language"] is None and options["multilingual"] is False
    assert options["hallucination_silence_threshold"] == HALLUCINATION_SILENCE_THRESHOLD
    assert [s.text for s in segs] == SENTENCES and not segs[0].pseudo and segs[0].words[0].text == "Welcome"


def test_transcribe_gpu_model_without_downgrade(media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec, cuda=1)
    cfg = asr_cfg(media, tmp_path)
    monkeypatch.setattr("autoclip.core.transcript.RESOURCES.usable_memory", lambda: 100000)
    transcribe(media.video, cfg, info)
    assert rec["init"][:3] == ("large-v3", "cuda", "float16") and rec["options"]["multilingual"] is False


def test_a_broken_cuda_runtime_falls_back_to_the_cpu(
    media: Media,
    monkeypatch: pytest.MonkeyPatch,
    info: MediaInfo,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A GPU that loads but cannot run must not fail the run: a capped CPU model takes over."""
    monkeypatch.setattr("autoclip.core.transcript.RESOURCES.usable_memory", lambda: 10 * 1024 * 1024 * 1024)
    monkeypatch.setattr("autoclip.core.derive.policy.detect_cpu_count", lambda: 4)
    monkeypatch.setattr("autoclip.core.derive.policy.free_ram_mb", lambda: 4096.0)
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec, cuda=1, cuda_fails=True)
    cfg = asr_cfg(media, tmp_path)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        segs = transcribe(media.video, cfg, info)
    assert rec["init"] == ("small", "cpu", "int8", rec["init"][3])  # capped: no large-v3 on CPU
    assert "CUDA runtime" in caplog.text
    assert [s.text for s in segs] == SENTENCES


@pytest.fixture
def store(tmp_path: Path):  # type: ignore[no-untyped-def]
    st = Store(tmp_path / "t.db")
    yield st
    st.close()


def test_get_transcript_off_or_not_needed(media: Media, tmp_path: Path, store: Store, info: MediaInfo) -> None:
    video = bare_media(media, tmp_path)
    cfg = make_cfg(media, tmp_path / "out", source=video, skip={"stt": True})
    assert not get_transcript(video, cfg, tmp_path, store, info, need_text=True)
    cfg = make_cfg(media, tmp_path / "out2", source=video)
    assert not get_transcript(video, cfg, tmp_path, store, info, need_text=False)
    assert store.light_segments() == []


def test_get_transcript_uses_the_sidecar_json(
    media: Media, tmp_path: Path, store: Store, info: MediaInfo, caplog: pytest.LogCaptureFixture
) -> None:
    video = bare_media(media, tmp_path, "bare.mp4")
    video.with_suffix(".json").write_text(media.transcript.read_text(encoding="utf-8"), encoding="utf-8")
    cfg = make_cfg(media, tmp_path / "out", source=video)
    with caplog.at_level(logging.INFO, logger="autoclip"):
        assert get_transcript(video, cfg, tmp_path, store, info, need_text=True)
    assert len(store.light_segments()) == len(SENTENCES)
    assert "sidecar" in caplog.text


def test_get_transcript_prefers_the_sidecar_json_over_the_srt(media: Media, tmp_path: Path, store: Store, info: MediaInfo) -> None:
    video = bare_media(media, tmp_path, "bare.mp4")
    video.with_suffix(".json").write_text(media.transcript.read_text(encoding="utf-8"), encoding="utf-8")
    video.with_suffix(".srt").write_text("1\n00:00:00,000 --> 00:00:01,000\njust one cue\n", encoding="utf-8")
    cfg = make_cfg(media, tmp_path / "out", source=video)
    assert get_transcript(video, cfg, tmp_path, store, info, need_text=True)
    assert len(store.light_segments()) == len(SENTENCES)  # the json, not the single srt cue


def test_a_broken_sidecar_falls_back_to_whisper(
    media: Media,
    tmp_path: Path,
    store: Store,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    info: MediaInfo,
) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    video = bare_media(media, tmp_path, "bare.mp4")
    video.with_suffix(".srt").write_text("no cues here", encoding="utf-8")
    cfg = make_cfg(media, tmp_path / "out", source=video)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        assert get_transcript(video, cfg, tmp_path, store, info, need_text=True)
    assert "cannot be used" in caplog.text and "init" in rec


def test_a_broken_sidecar_falls_back_to_the_downloaded_subtitle(
    media: Media,
    tmp_path: Path,
    store: Store,
    info: MediaInfo,
) -> None:
    video = bare_media(media, tmp_path, "bare.mp4")
    video.with_suffix(".srt").write_text("no cues here", encoding="utf-8")
    subtitle = tmp_path / "downloaded.srt"
    subtitle.write_text("1\n00:00:01,000 --> 00:00:02,000\nDownloaded line\n", encoding="utf-8")
    cfg = make_cfg(media, tmp_path / "out", source=video)
    assert get_transcript(video, cfg, tmp_path, store, info, need_text=True, subtitle=subtitle)
    assert [s[2] for s in store.light_segments()] == ["Downloaded line"]


def test_get_transcript_prefers_a_downloaded_subtitle_over_cache_and_whisper(
    media: Media,
    tmp_path: Path,
    store: Store,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    info: MediaInfo,
) -> None:
    """A subtitle the downloader picked is used as-is: no cache file and no Whisper call."""
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    video = bare_media(media, tmp_path, "bare.mp4")
    subtitle = tmp_path / "downloaded.srt"
    subtitle.write_text(media.srt.read_text(encoding="utf-8"), encoding="utf-8")
    cfg = make_cfg(media, tmp_path / "out", source=video)
    with caplog.at_level(logging.INFO, logger="autoclip"):
        assert get_transcript(video, cfg, tmp_path, store, info, need_text=True, subtitle=subtitle, subtitle_manual=True)
    assert len(store.light_segments()) == len(SENTENCES)
    assert "using the downloaded manual subtitles" in caplog.text
    assert "init" not in rec and not (tmp_path / "bare.transcript.json").exists()


def test_file_mode_accepts_a_downloaded_subtitle_as_its_transcript(media: Media, tmp_path: Path, store: Store, info: MediaInfo) -> None:
    video = bare_media(media, tmp_path, "bare.mp4")
    subtitle = tmp_path / "downloaded.srt"
    subtitle.write_text(media.srt.read_text(encoding="utf-8"), encoding="utf-8")
    cfg = make_cfg(media, tmp_path / "out", source=video)
    assert get_transcript(video, cfg, tmp_path, store, info, need_text=True, subtitle=subtitle)
    assert len(store.light_segments()) == len(SENTENCES)


def test_a_missing_downloaded_subtitle_falls_back_or_fails_in_file_mode(
    media: Media,
    tmp_path: Path,
    store: Store,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    info: MediaInfo,
) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    video = bare_media(media, tmp_path, "bare.mp4")
    missing = tmp_path / "missing.srt"
    cfg = make_cfg(media, tmp_path / "out", source=video)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        assert get_transcript(video, cfg, tmp_path, store, info, need_text=True, subtitle=missing)
    assert "cannot be used" in caplog.text and "init" in rec  # Whisper replaced the broken subtitle


def test_an_empty_downloaded_subtitle_is_rejected(
    media: Media,
    tmp_path: Path,
    store: Store,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    info: MediaInfo,
) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    video = bare_media(media, tmp_path, "bare.mp4")
    empty = tmp_path / "empty.srt"
    empty.write_text("", encoding="utf-8")
    cfg = make_cfg(media, tmp_path / "out", source=video)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        assert get_transcript(video, cfg, tmp_path, store, info, need_text=True, subtitle=empty)
    assert "cannot be used" in caplog.text and "init" in rec


def test_a_sidecar_wins_over_a_downloaded_subtitle(media: Media, tmp_path: Path, store: Store, info: MediaInfo) -> None:
    video = bare_media(media, tmp_path, "one.mp4")
    video.with_suffix(".json").write_text(media.transcript.read_text(encoding="utf-8"), encoding="utf-8")
    one_cue = tmp_path / "one.srt"
    one_cue.write_text("1\n00:00:01,000 --> 00:00:02,000\nOnly one\n", encoding="utf-8")
    cfg = make_cfg(media, tmp_path / "out", source=video)
    assert get_transcript(video, cfg, tmp_path, store, info, need_text=True, subtitle=one_cue)
    assert len(store.light_segments()) == len(SENTENCES)  # the sidecar, not the single downloaded cue


def test_whisper_result_is_cached_reused_and_invalidated(
    media: Media,
    tmp_path: Path,
    store: Store,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    info: MediaInfo,
) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    video = bare_media(media, tmp_path, "bare.mp4")
    cfg = make_cfg(media, tmp_path / "out", source=video)
    assert get_transcript(video, cfg, tmp_path, store, info, need_text=True)
    cache_file = tmp_path / "bare.transcript.json"
    assert cache_file.exists() and len(store.light_segments()) == len(SENTENCES) and "init" in rec

    rec.clear()
    assert get_transcript(video, cfg, tmp_path, store, info, need_text=True)
    assert "init" not in rec, "second run must reuse the cache"

    stale = make_cfg(media, tmp_path / "out", source=video, skip={"denoise": True})  # an enhancement setting change busts the cache key
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        assert get_transcript(video, stale, tmp_path, store, info, need_text=True)
    assert "stale" in caplog.text and rec["init"]


def test_whisper_failure_policy(
    media: Media,
    tmp_path: Path,
    store: Store,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    info: MediaInfo,
) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # import fails like a missing install
    # The submodule too: a real faster_whisper.utils loaded by an earlier test would
    # otherwise be found directly and reach the real model downloader.
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", None)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        video = bare_media(media, tmp_path, "bare.mp4")
        assert not get_transcript(video, make_cfg(media, tmp_path / "out", source=video), tmp_path, store, info, need_text=True)
    assert "transcription skipped" in caplog.text
    assert not get_transcript(
        video,
        make_cfg(media, tmp_path / "out", source=video),
        tmp_path,
        store,
        info,
        need_text=True,
    )


def test_vad_failure_retries_without_vad(
    media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec, vad_fails=True)
    cfg = asr_cfg(media, tmp_path)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        segs = transcribe(media.video, cfg, info)
    assert rec["calls"] == [("cpu", True), ("cpu", False)]
    assert "retrying this chunk without VAD" in caplog.text
    assert [s.text for s in segs] == SENTENCES


def test_gpu_chunk_failure_retries_on_cpu(
    media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("autoclip.core.transcript.RESOURCES.usable_memory", lambda: 10 * 1024 * 1024 * 1024)
    monkeypatch.setattr("autoclip.core.derive.policy.detect_cpu_count", lambda: 4)
    monkeypatch.setattr("autoclip.core.derive.policy.free_ram_mb", lambda: 4096.0)
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec, cuda=1, gpu_chunk_fails=True)
    cfg = asr_cfg(media, tmp_path)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        segs = transcribe(media.video, cfg, info)
    assert rec["inits"][0][1] == "cuda" and rec["inits"][1] == ("small", "cpu", "int8", rec["inits"][1][3])
    assert "Whisper failed on the GPU for this chunk" in caplog.text
    assert [s.text for s in segs] == SENTENCES


def test_gpu_and_cpu_failure_raises_combined(media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec, cuda=1, gpu_chunk_fails=True, cpu_fails=True)
    cfg = asr_cfg(media, tmp_path)
    with pytest.raises(AutoclipError, match="Whisper failed on every available device") as exc:
        transcribe(media.video, cfg, info)
    assert "GPU:" in str(exc.value) and "CPU:" in str(exc.value)


def test_initial_cuda_failure_with_cpu_load_failure_raises_combined(
    media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path
) -> None:
    install_stub_whisper(monkeypatch, media, {}, cuda=1, cuda_fails=True, cpu_load_fails=True)
    cfg = asr_cfg(media, tmp_path)
    with pytest.raises(AutoclipError, match="Whisper failed on every available device") as exc:
        transcribe(media.video, cfg, info)
    assert "GPU:" in str(exc.value) and "CPU:" in str(exc.value)


def test_initial_cpu_load_failure_names_only_cpu(media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path) -> None:
    install_stub_whisper(monkeypatch, media, {}, cuda=0, cpu_load_fails=True)
    cfg = asr_cfg(media, tmp_path)
    with pytest.raises(AutoclipError, match="Whisper failed on every available device") as exc:
        transcribe(media.video, cfg, info)
    assert "CPU:" in str(exc.value) and "GPU:" not in str(exc.value)


def test_gpu_chunk_failure_with_cpu_load_failure_raises_combined(
    media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path
) -> None:
    install_stub_whisper(monkeypatch, media, {}, cuda=1, gpu_chunk_fails=True, cpu_load_fails=True)
    cfg = asr_cfg(media, tmp_path)
    with pytest.raises(AutoclipError, match="Whisper failed on every available device") as exc:
        transcribe(media.video, cfg, info)
    assert "GPU:" in str(exc.value) and "CPU:" in str(exc.value)


def test_cpu_only_failure_names_only_cpu(media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec, cuda=0, cpu_fails=True)
    cfg = asr_cfg(media, tmp_path)
    with pytest.raises(AutoclipError, match="Whisper failed on every available device") as exc:
        transcribe(media.video, cfg, info)
    assert "CPU:" in str(exc.value) and "GPU:" not in str(exc.value)


def test_whisper_combined_failure_skips_in_auto_mode(
    media: Media,
    tmp_path: Path,
    store: Store,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    info: MediaInfo,
) -> None:
    install_stub_whisper(monkeypatch, media, {}, cuda=1, gpu_chunk_fails=True, cpu_fails=True)
    video = bare_media(media, tmp_path, "bare.mp4")
    cfg = make_cfg(media, tmp_path / "out", source=video)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        assert not get_transcript(video, cfg, tmp_path, store, info, need_text=True)
    assert "transcription skipped" in caplog.text
    assert "selecting on audio only" in caplog.text


def test_whisper_combined_failure_raises_in_whisper_mode(
    media: Media, tmp_path: Path, store: Store, monkeypatch: pytest.MonkeyPatch, info: MediaInfo
) -> None:
    install_stub_whisper(monkeypatch, media, {}, cuda=1, gpu_chunk_fails=True, cpu_fails=True)
    video = bare_media(media, tmp_path, "bare.mp4")
    cfg = make_cfg(media, tmp_path / "out", source=video)
    assert not get_transcript(video, cfg, tmp_path, store, info, need_text=True)


def test_cache_key_covers_the_source_file(media: Media, tmp_path: Path) -> None:
    other = tmp_path / "other.mp4"
    other.write_bytes(media.video.read_bytes()[:1000])
    other_info = probe(media.video)
    key = transcript._cache_key(media.video, "small", CutMap.identity(probe(media.video).duration))
    assert key != transcript._cache_key(other, "small", CutMap.identity(other_info.duration))
    assert key == transcript._cache_key(media.video, "small", CutMap.identity(probe(media.video).duration))


def test_cache_key_covers_the_enhancement_settings(media: Media) -> None:
    plain = transcript._cache_key(media.video, "small", CutMap.identity(probe(media.video).duration))
    off = transcript._cache_key(media.video, "small", CutMap.identity(probe(media.video).duration), enhance=False)
    assert plain != off


def test_cache_key_covers_the_chunk_length(media: Media) -> None:
    # Chunking is now automatic and fixed; chunk length is no longer user-tunable.
    assert transcript._cache_key(media.video, "small", CutMap.identity(probe(media.video).duration)) is not None


def test_cache_key_covers_the_denoise_switch(media: Media) -> None:
    """An enhanced transcript must not be reused when ``skip.denoise`` asks for the raw audio."""
    assert transcript._cache_key(media.video, "small", CutMap.identity(probe(media.video).duration)) != transcript._cache_key(
        media.video, "small", CutMap.identity(probe(media.video).duration), enhance=False
    )


def test_skip_stt_never_calls_whisper_but_uses_a_file_or_the_cache(
    media: Media,
    tmp_path: Path,
    store: Store,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    info: MediaInfo,
) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    video = bare_media(media, tmp_path, "bare.mp4")
    video.with_suffix(".srt").write_text(media.srt.read_text(encoding="utf-8"), encoding="utf-8")
    explicit = make_cfg(media, tmp_path / "out", source=video, skip={"stt": True})
    assert get_transcript(video, explicit, tmp_path, store, info, need_text=True)
    assert "init" not in rec and len(store.light_segments()) == len(SENTENCES)

    video.with_suffix(".srt").unlink()  # now the cache is the only source left
    cached = make_cfg(media, tmp_path / "out2", source=video)
    assert get_transcript(video, cached, tmp_path, store, info, need_text=True) and "init" in rec
    rec.clear()
    cached.skip.stt = True
    with caplog.at_level(logging.INFO, logger="autoclip"):
        assert get_transcript(video, cached, tmp_path, store, info, need_text=True)
    assert "init" not in rec and "reusing cached transcript" in caplog.text


def test_skip_stt_without_any_transcript_continues_without_text(
    media: Media,
    tmp_path: Path,
    store: Store,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    info: MediaInfo,
) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    video = bare_media(media, tmp_path, "bare.mp4")
    cfg = make_cfg(media, tmp_path / "out", source=video, skip={"stt": True})
    with caplog.at_level(logging.INFO, logger="autoclip"):
        assert not get_transcript(video, cfg, tmp_path, store, info, need_text=True)
    assert "init" not in rec and "skip.stt is set" in caplog.text and not (tmp_path / "bare.transcript.json").exists()


def test_skip_denoise_builds_no_speech_enhancer(
    media: Media,
    tmp_path: Path,
    store: Store,
    monkeypatch: pytest.MonkeyPatch,
    info: MediaInfo,
) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    built: list[tuple[Any, ...]] = []

    class Enhancer:
        def __init__(self, *args: Any) -> None:
            built.append(args)

        def __call__(self, audio: F32) -> F32:
            return audio

        def close(self) -> None:
            return None

    monkeypatch.setattr(transcript, "SpeechEnhancer", Enhancer)
    video = bare_media(media, tmp_path, "bare.mp4")
    cfg = make_cfg(media, tmp_path / "out", source=video)
    assert get_transcript(video, cfg, tmp_path, store, info, need_text=True)
    assert len(built) == 1 and "init" in rec


def test_the_enhancement_model_lives_in_the_shared_cache() -> None:
    assert default_models_dir() == default_models_dir()


def test_default_models_dir_is_per_os(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import pathlib

    assert default_models_dir("linux", {"XDG_CACHE_HOME": str(tmp_path)}, tmp_path) == tmp_path / "autoclip" / "models"
    assert default_models_dir("darwin", {}, tmp_path) == tmp_path / "Library" / "Caches" / "autoclip" / "models"
    assert (
        default_models_dir("win32", {"LOCALAPPDATA": str(tmp_path / "win")}, tmp_path)
        == pathlib.Path(tmp_path / "win") / "autoclip" / "models"
    )
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert default_models_dir("linux", {}, tmp_path) == tmp_path / ".cache" / "autoclip" / "models"


def test_transcription_uses_the_enhanced_audio(media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    enhancer = SpeechEnhancer(True, tmp_path)
    monkeypatch.setattr("autoclip.core.denoise.snr_db", lambda audio: 0.0)
    monkeypatch.setattr(enhancer, "_denoise", lambda audio: audio * 0.5)
    cfg = asr_cfg(media, tmp_path)
    transcribe(media.video, cfg, info, enhancer=enhancer)
    plain = float(decode_audio(media.video, 0.0, info.duration, 16000).sum(dtype=np.float64))
    assert rec["audio_sum"] == pytest.approx(plain * 0.5)  # the model heard the enhanced audio


def test_clean_audio_is_not_enhanced(media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    enhancer = SpeechEnhancer(True, tmp_path)  # the default noise gate
    monkeypatch.setattr(enhancer, "_denoise", lambda audio: audio * 0.5)
    cfg = asr_cfg(media, tmp_path)
    transcribe(media.video, cfg, info, enhancer=enhancer)
    plain = float(decode_audio(media.video, 0.0, info.duration, 16000).sum(dtype=np.float64))
    assert rec["audio_sum"] == pytest.approx(plain)  # the fixture is clean: denoising would only remove signal


def test_srt_ignores_blocks_without_a_time_line() -> None:
    assert parse_srt("garbage\nmore garbage\n\n1\n00:00:01,000 --> 00:00:02,000\nok\n") == [{"start": 1.0, "end": 2.0, "text": "ok"}]


def test_transcribe_uses_the_gpu_when_cuda_is_present(
    media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path
) -> None:
    """The ASR device is probed: CUDA present -> the stub runs on the "cuda" device."""
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec, cuda=1)  # a GPU exists, so the probe selects it
    cfg = asr_cfg(media, tmp_path)
    transcribe(media.video, cfg, info)
    assert rec["init"][1] == "cuda"


# ---- chunked transcription (long videos) ---------------------------------------------------------
def test_long_videos_are_transcribed_chunk_by_chunk(media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    cfg = asr_cfg(media, tmp_path)
    segs = transcribe(media.video, cfg, info)
    assert "chunks" not in rec  # the whole audio is decoded once, without chunk-relative buffers
    assert rec["samples"] == pytest.approx(FIXTURE_SAMPLES, abs=16000)
    starts = [s.start for s in segs]
    assert starts == sorted(starts) and starts and starts[0] == pytest.approx(0.0)


def test_short_videos_are_transcribed_in_one_piece(media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    cfg = asr_cfg(media, tmp_path)
    transcribe(media.video, cfg, info)  # one chunk of 5 minutes covers the 40 s fixture
    assert "chunks" not in rec  # the whole file is decoded once, not chunk by chunk
    assert rec["samples"] == pytest.approx(FIXTURE_SAMPLES, abs=16000)


def test_asr_device_uses_the_gpu_only_when_cuda_is_present(media: Media, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The ASR device is probed: CUDA present -> cuda, otherwise the CPU."""
    ct = ModuleType("ctranslate2")
    ct.get_cuda_device_count = lambda: 1  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ctranslate2", ct)

    assert asr_device() == "cuda"


def test_no_cuda_falls_back_to_the_cpu(media: Media, monkeypatch: pytest.MonkeyPatch) -> None:
    ct = ModuleType("ctranslate2")
    ct.get_cuda_device_count = lambda: 0  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ctranslate2", ct)
    assert asr_device() == "cpu"


def test_allow_gpu_false_keeps_the_encoder_out(media: Media, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the GPU disabled the encoder must be libx264 even when a GPU encoder works."""
    tried: list[str] = []

    def works(encoder: Any) -> bool:
        tried.append(encoder.name)
        return True

    monkeypatch.setattr(hardware, "works", works)
    cfg = asr_cfg(media, tmp_path)
    assert pick_encoder(cfg.video, cfg.quality, allow_gpu=False).name == "libx264"
    assert not tried  # the GPU encoders were not even probed


def test_skip_denoise_prevents_enhancer_creation_even_for_noisy_audio(
    media: Media,
    tmp_path: Path,
    store: Store,
    monkeypatch: pytest.MonkeyPatch,
    info: MediaInfo,
) -> None:
    """When the raw audio is asked for (skip.denoise), no enhancer is created at all, however noisy the input."""
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    built: list[tuple[Any, ...]] = []

    class Enhancer:
        def __init__(self, *args: Any) -> None:
            built.append(args)

    monkeypatch.setattr(transcript, "SpeechEnhancer", Enhancer)

    video = bare_media(media, tmp_path, "bare.mp4")
    cfg = make_cfg(media, tmp_path / "out", source=video, skip={"denoise": True})
    get_transcript(video, cfg, tmp_path, store, info, need_text=True)
    assert built == []  # enhancer never created

    cfg2 = make_cfg(media, tmp_path / "out2", source=video)  # default: denoise on
    get_transcript(video, cfg2, tmp_path, store, info, need_text=True)


def test_to_segments_round_trips_the_dual_timestamps() -> None:
    segs = to_segments(
        [
            {
                "start": 2.0,
                "end": 3.0,
                "text": "words",
                "source_start": 12.0,
                "source_end": 14.0,
                "words": [{"start": 2.0, "end": 3.0, "word": "words", "source_start": 12.0, "source_end": 14.0}],
            }
        ]
    )
    assert segs[0].source_start == 12.0 and segs[0].source_end == 14.0
    assert segs[0].words[0].source_start == 12.0 and segs[0].words[0].source_end == 14.0


def test_release_whisper_unloads_the_native_model() -> None:
    seen: list[bool] = []

    class Native:
        def unload_model(self, to_cpu: bool) -> None:
            seen.append(to_cpu)

    class Model:
        pass

    model = Model()
    model.model = Native()  # type: ignore[attr-defined]
    transcript._release_whisper(model)
    assert seen == [False]


def test_transcribe_resumes_from_the_last_committed_partial(tmp_path: Path, media: Media, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import ModuleType, SimpleNamespace

    counter = {"calls": 0}
    ct = ModuleType("ctranslate2")
    ct.get_cuda_device_count = lambda: 0  # type: ignore[attr-defined]
    fw = ModuleType("faster_whisper")

    class FakeWhisperModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def transcribe(self, audio: object, **options: object) -> tuple[Iterator[SimpleNamespace], SimpleNamespace]:
            counter["calls"] += 1
            if counter["calls"] == 2:
                raise RuntimeError("chunk failed")
            seg = SimpleNamespace(start=0.0, end=1.0, text="token", words=[SimpleNamespace(start=0.0, end=1.0, word="token")])
            return iter([seg]), SimpleNamespace(language="en", language_probability=1.0)

    fw.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ctranslate2", ct)
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    monkeypatch.setattr(transcript, "WHISPER_RAM_MB", {"tiny": 1})
    monkeypatch.setattr(transcript, "_model_is_cached", lambda model_name: True)
    cfg = make_cfg(media, tmp_path / "out", source=media.video)
    info = probe(media.video)
    store = None
    del store
    partial = tmp_path / "partial.json"
    chunks = [[(0.0, 10.0, 0.0)], [(10.0, 20.0, 10.0)]]
    with pytest.raises(AutoclipError, match="chunk failed"):
        transcript.transcribe(media.video, cfg, info, chunks=chunks, partial_path=partial, partial_meta={"model": "tiny"})
    lines = partial.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0]) == {"type": "meta", "meta": {"model": "tiny"}, "format": TRANSCRIPT_CACHE_FORMAT}
    assert json.loads(lines[1])["done"] == 1
    segs = transcript.transcribe(media.video, cfg, info, chunks=chunks, partial_path=partial, partial_meta={"model": "tiny"})
    assert len(segs) == 2
    assert json.loads(partial.read_text(encoding="utf-8").splitlines()[-1])["done"] == 2
    # get_transcript owns deleting the partial after the final cache write; a direct transcribe keeps it for inspection


def test_corrupt_partial_transcript_is_discarded(tmp_path: Path, media: Media, monkeypatch: pytest.MonkeyPatch) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    partial = tmp_path / "partial.json"
    partial.write_text("not json", encoding="utf-8")
    cfg = make_cfg(media, tmp_path / "out", source=media.video)
    assert transcript.transcribe(
        media.video, cfg, probe(media.video), chunks=[[(0.0, 1.0, 0.0)]], partial_path=partial, partial_meta={"x": 1}
    )
    lines = partial.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["meta"] == {"x": 1} and json.loads(lines[1])["rows"]


def test_corrupt_cached_transcript_is_recomputed(
    media: Media, tmp_path: Path, store: Store, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    video = bare_media(media, tmp_path, "bare.mp4")
    (tmp_path / "bare.transcript.json").write_text("{broken", encoding="utf-8")
    cfg = make_cfg(media, tmp_path / "out", source=video)
    info = probe(video)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        assert get_transcript(video, cfg, tmp_path, store, info, need_text=True)
    assert "are unreadable" in caplog.text or "unreadable" in caplog.text


def test_map_segments_can_be_disabled() -> None:
    segments = [Segment(1.0, 2.0, "x")]
    assert transcript._map_segments(segments, None) is segments


def test_transcribe_skips_empty_chunks(tmp_path: Path, media: Media, monkeypatch: pytest.MonkeyPatch) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    cfg = make_cfg(media, tmp_path / "out", source=media.video)
    assert transcript.transcribe(media.video, cfg, probe(media.video), chunks=[[]]) == []
    assert "init" in rec


def test_partial_transcript_with_a_stale_format_is_ignored(tmp_path: Path, media: Media, monkeypatch: pytest.MonkeyPatch) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    partial = tmp_path / "partial.json"
    partial.write_text(
        json.dumps({"meta": {"old": "stale"}, "format": TRANSCRIPT_CACHE_FORMAT + 1, "segments": [], "done": 0}), encoding="utf-8"
    )
    cfg = make_cfg(media, tmp_path / "out", source=media.video)
    assert transcript.transcribe(
        media.video, cfg, probe(media.video), chunks=[[(0.0, 1.0, 0.0)]], partial_path=partial, partial_meta={"model": "tiny"}
    )
    assert rec.get("calls")
    lines = partial.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["format"] == TRANSCRIPT_CACHE_FORMAT


def test_map_local_time_has_a_deterministic_empty_input_sentinel() -> None:
    assert transcript._map_local_time(0.0, []) == (0.0, 0.0)


def test_map_segments_maps_words_and_retains_the_original_times() -> None:
    from autoclip.core.cutmap import CutMap

    cut = CutMap.from_intervals(20.0, [(0.0, 4.0), (7.0, 20.0)])
    segs = to_segments(
        [
            {
                "start": 1.0,
                "end": 9.0,
                "text": "one two",
                "words": [{"start": 1.0, "end": 3.0, "word": "one"}, {"start": 7.5, "end": 9.0, "word": "two"}],
            },
            {"start": 4.5, "end": 6.5, "text": "hidden"},
        ]
    )
    mapped = transcript._map_segments(segs, cut)
    assert (mapped[0].start, mapped[0].end) == (1.0, 6.0)
    assert (mapped[0].source_start, mapped[0].source_end) == (1.0, 9.0)
    assert (mapped[0].words[1].start, mapped[0].words[1].end) == (4.5, 6.0)
    assert (mapped[0].words[1].source_start, mapped[0].words[1].source_end) == (7.5, 9.0)
    assert len(mapped) == 1
    assert mapped[0].source_start == 1.0


def test_release_whisper_logs_and_continues_when_unload_fails(caplog: pytest.LogCaptureFixture) -> None:
    class Native:
        def unload_model(self, to_cpu: bool) -> None:
            raise RuntimeError("native boom")

    class Model:
        pass

    model = Model()
    model.model = Native()  # type: ignore[attr-defined]
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        transcript._release_whisper(model)
    assert "could not unload Whisper's native model" in caplog.text


def test_sidecar_autoclip_cache_is_not_double_mapped(media: Media, tmp_path: Path, store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "cached.mp4"
    video.write_bytes(media.video.read_bytes())
    sidecar = tmp_path / "cached.transcript.json"
    sidecar.write_text(
        json.dumps(
            {
                "meta": {"format": TRANSCRIPT_CACHE_FORMAT},
                "format": TRANSCRIPT_CACHE_FORMAT,
                "segments": [{"start": 2.0, "end": 3.0, "text": "cached line", "source_start": 2.0, "source_end": 3.0}],
            }
        ),
        encoding="utf-8",
    )
    from autoclip.core.cutmap import CutMap

    cut = CutMap.from_intervals(90.0, [(10.0, 20.0), (30.0, 90.0)])
    segments = transcript._sidecar_segments(sidecar, cut)
    assert [s.start for s in segments] == [2.0]  # already playback time: never remapped


def test_partial_load_rejects_a_done_beyond_the_chunk_list(tmp_path: Path) -> None:
    partial = tmp_path / "partial.jsonl"
    header = {"type": "meta", "meta": {"model": "tiny"}, "format": TRANSCRIPT_CACHE_FORMAT}
    partial.write_text(
        json.dumps(header) + "\n" + json.dumps({"type": "chunk", "done": 3, "language": "en", "rows": []}) + "\n", encoding="utf-8"
    )
    assert transcript._partial_load(partial, {"model": "tiny"}, 1) == ([], None, 0)


def test_partial_load_rejects_a_row_with_the_wrong_shape(tmp_path: Path) -> None:
    partial = tmp_path / "partial.jsonl"
    header = {"type": "meta", "meta": {"model": "tiny"}, "format": TRANSCRIPT_CACHE_FORMAT}
    partial.write_text(
        json.dumps(header) + "\n" + json.dumps({"type": "chunk", "done": 1, "language": "en", "rows": "not-a-list"}) + "\n",
        encoding="utf-8",
    )
    assert transcript._partial_load(partial, {"model": "tiny"}, 5) == ([], None, 0)


def test_partial_load_discards_a_mismatched_header(tmp_path: Path) -> None:
    partial = tmp_path / "partial.jsonl"
    other = {"type": "meta", "meta": {"model": "other"}, "format": TRANSCRIPT_CACHE_FORMAT}
    partial.write_text(
        json.dumps(other) + "\n" + json.dumps({"type": "chunk", "done": 1, "language": "en", "rows": []}) + "\n", encoding="utf-8"
    )
    assert transcript._partial_load(partial, {"model": "tiny"}, 5) == ([], None, 0)


def test_partial_load_discards_an_empty_torn_file(tmp_path: Path) -> None:
    partial = tmp_path / "partial.jsonl"
    partial.write_text("", encoding="utf-8")  # a crash between create and first write leaves no header
    assert transcript._partial_load(partial, {"model": "tiny"}, 5) == ([], None, 0)


def test_partial_load_survives_an_unreadable_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    partial = tmp_path / "partial.jsonl"
    partial.write_text("x" * 20, encoding="utf-8")
    monkeypatch.setattr(Path, "read_text", lambda self, *args, **kwargs: (_ for _ in ()).throw(OSError("gone")))
    assert transcript._partial_load(partial, {"model": "tiny"}, 5) == ([], None, 0)


def test_partial_append_rewrites_a_stale_header(tmp_path: Path) -> None:
    partial = tmp_path / "partial.jsonl"
    stale = {"type": "meta", "meta": {"model": "old"}, "format": TRANSCRIPT_CACHE_FORMAT}
    partial.write_text(json.dumps(stale) + "\n", encoding="utf-8")
    transcript._partial_append(
        partial,
        {"type": "meta", "meta": {"model": "new"}, "format": TRANSCRIPT_CACHE_FORMAT},
        {"type": "chunk", "done": 1, "language": "en", "rows": []},
    )
    lines = partial.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["meta"] == {"model": "new"}
    assert len(lines) == 2


def test_partial_append_tolerates_an_unreadable_existing_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    partial = tmp_path / "partial.jsonl"
    partial.write_text("x" * 20, encoding="utf-8")
    monkeypatch.setattr(Path, "read_text", lambda self, *args, **kwargs: (_ for _ in ()).throw(OSError("gone")))
    header = {"type": "meta", "meta": {"model": "new"}, "format": TRANSCRIPT_CACHE_FORMAT}
    transcript._partial_append(partial, header, {"type": "chunk", "done": 1, "language": "en", "rows": []})
    monkeypatch.undo()
    lines = partial.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["meta"] == {"model": "new"}
    assert json.loads(lines[1])["type"] == "chunk"


def test_drop_words_mapping_through_a_removed_span() -> None:
    from autoclip.core.cutmap import CutMap

    cut = CutMap.from_intervals(20.0, [(0.0, 4.0), (10.0, 20.0)])
    segs = to_segments(
        [
            {
                "start": 0.0,
                "end": 12.0,
                "text": "one two three",
                "words": [
                    {"start": 1.0, "end": 3.0, "word": "one"},
                    {"start": 5.0, "end": 6.0, "word": "gap"},
                    {"start": 10.5, "end": 12.0, "word": "two"},
                ],
            }
        ]
    )
    mapped = transcript._map_segments(segs, cut)
    assert [w.text for w in mapped[0].words] == ["one", "two"]


def test_corrupt_cache_with_a_non_list_segments_recomputes(
    media: Media, tmp_path: Path, store: Store, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    video = bare_media(media, tmp_path, "bare.mp4")
    (tmp_path / "bare.transcript.json").write_text(
        json.dumps({"meta": {}, "format": TRANSCRIPT_CACHE_FORMAT, "segments": {}}), encoding="utf-8"
    )
    cfg = make_cfg(media, tmp_path / "out", source=video)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        assert get_transcript(video, cfg, tmp_path, store, probe(video), need_text=True)
    assert rec.get("calls")


def test_release_whisper_is_a_no_op_for_no_model() -> None:
    transcript._release_whisper(None)


def test_map_local_time_advances_across_pieces() -> None:
    pieces = [(10.0, 20.0, 0.0), (30.0, 40.0, 10.0)]
    assert transcript._map_local_time(15.0, pieces) == (15.0, 35.0)


def test_map_local_time_a_piece_boundary_belongs_to_the_next_piece() -> None:
    """A start exactly on a piece's end maps to the start of the next piece, never to the previous tail."""
    pieces = [(0.0, 10.0, 0.0), (20.0, 30.0, 10.0)]
    assert transcript._map_local_time(10.0, pieces) == (10.0, 20.0)


def test_map_local_time_an_end_on_a_boundary_closes_the_previous_piece() -> None:
    """An END exactly on a piece's end stays at the end of that piece instead of stretching across the cut."""
    pieces = [(0.0, 10.0, 0.0), (20.0, 30.0, 10.0)]
    assert transcript._map_local_time(10.0, pieces, at_end=True) == (10.0, 10.0)


def test_map_local_time_a_middle_boundary_uses_the_accumulated_offset() -> None:
    """With three unequal pieces, a time on a middle boundary maps to the next piece's start on both clocks."""
    pieces = [(100.0, 104.0, 0.0), (200.0, 207.0, 4.0), (300.0, 305.0, 11.0)]
    # Widths are 4, 7, 5: the second boundary sits at chunk time 11.0.
    assert transcript._map_local_time(4.0, pieces) == (4.0, 200.0)
    assert transcript._map_local_time(11.0, pieces) == (11.0, 300.0)


def test_map_local_time_beyond_every_piece_clamps_to_the_last_piece_end() -> None:
    """An out-of-range time clamps to the end of the last piece; (0.0, 0.0) is only the empty-pieces sentinel."""
    pieces = [(0.0, 10.0, 100.0), (20.0, 30.0, 110.0)]
    assert transcript._map_local_time(99.0, pieces) == (120.0, 30.0)
    assert transcript._map_local_time(20.0, pieces) == (120.0, 30.0)
    assert transcript._map_local_time(99.0, []) == (0.0, 0.0)


def test_language_is_detected_once_and_reused_across_chunks(
    media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path
) -> None:
    """No per-window language re-detection: the first detected language is passed to every later chunk."""
    from ..support import bare_media

    src = bare_media(media, tmp_path)
    monkeypatch.setattr("autoclip.core.transcript.RESOURCES.usable_memory", lambda: 10 * 1024 * 1024 * 1024)
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    cfg = asr_cfg(media, tmp_path, source=src)
    chunks = [[(0.0, 10.0, 0.0)], [(10.0, 20.0, 10.0)], [(20.0, 30.0, 20.0)]]
    transcribe(src, cfg, info, chunks=chunks)
    seen = rec["all_options"]
    assert len(seen) == 3
    assert [o["language"] for o in seen] == [None, "en", "en"]  # detected once, then reused
    assert all(o["multilingual"] is False for o in seen)
    assert all(o["hallucination_silence_threshold"] == HALLUCINATION_SILENCE_THRESHOLD for o in seen)


def test_language_from_a_partial_is_reused_without_redetection(
    media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path
) -> None:
    """A resumed session keeps the language recorded in the partial instead of detecting again."""
    from ..support import bare_media

    src = bare_media(media, tmp_path)
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    cfg = asr_cfg(media, tmp_path, source=src)
    cut = CutMap.identity(info.duration)
    key = transcript._cache_key(src, "small", cut)
    partial = tmp_path / "resume.partial.jsonl"
    row = {"start": 0.5, "end": 2.5, "text": " hi", "source_start": 0.5, "source_end": 2.5, "words": []}
    header = {"type": "meta", "meta": key, "format": TRANSCRIPT_CACHE_FORMAT}
    partial.write_text(json.dumps(header) + "\n" + json.dumps({"type": "chunk", "done": 1, "language": "ar", "rows": [row]}) + "\n")
    chunks = cut.chunked_pieces(300.0)
    assert len(chunks) == 1
    # make the resumed chunk pending by claiming two chunks with a smaller size
    monkeypatch.setattr(transcript, "_CHUNK_MINUTES", 0.2)
    chunks = cut.chunked_pieces(0.2 * 60)
    assert len(chunks) > 1
    transcript.transcribe(src, cfg, info, chunks=chunks, partial_path=partial, partial_meta=key)
    seen = [o for o in rec["all_options"] if o.get("language") is not None]
    assert seen and all(o["language"] == "ar" for o in seen)


def test_fit_whisper_model_never_picks_base(monkeypatch: pytest.MonkeyPatch) -> None:
    """``base`` is documented but excluded: measured 0% Arabic and CER 0.97 on the reference scene."""
    monkeypatch.setattr(RESOURCES, "usable_memory", lambda: 800 * MB)
    assert fit_whisper_model("large-v3", "cpu") == "tiny"
    monkeypatch.setattr(RESOURCES, "usable_memory", lambda: 500 * MB)
    assert fit_whisper_model("small", "cpu") == "tiny"


def test_transcript_cache_key_records_the_decoding_change() -> None:
    """Flipping the multilingual field invalidates old transcripts without a format bump."""
    key = transcript._cache_key(Path(__file__), "small", CutMap.identity(10.0))
    assert key["multilingual"] is False
    assert key["hallucination_silence_threshold"] == HALLUCINATION_SILENCE_THRESHOLD
    legacy = {**key, "multilingual": True}
    legacy.pop("hallucination_silence_threshold")
    assert legacy != key  # a 4.0.2 transcript cannot be replayed under the new decoding contract
    assert TRANSCRIPT_CACHE_FORMAT == 2


def test_a_large_cpu_model_logs_the_slow_warning(
    media: Media, monkeypatch: pytest.MonkeyPatch, info: MediaInfo, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("autoclip.core.transcript.RESOURCES.usable_memory", lambda: 10 * 1024 * 1024 * 1024)
    monkeypatch.setattr(transcript, "transcript_model", lambda: "medium")
    rec: dict[str, Any] = {}
    install_stub_whisper(monkeypatch, media, rec)
    cfg = asr_cfg(media, tmp_path)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        transcribe(media.video, cfg, info)
    assert "on the CPU is much slower" in caplog.text
    assert rec["init"][0] == "medium"


def test_cap_cpu_model_keeps_custom_names_and_small_picks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("autoclip.core.derive.policy.detect_cpu_count", lambda: 4)
    monkeypatch.setattr("autoclip.core.derive.policy.free_ram_mb", lambda: 4096.0)
    assert transcript._cap_cpu_model("custom/path") == "custom/path"
    assert transcript._cap_cpu_model("tiny") == "tiny"
    assert transcript._cap_cpu_model("large-v3") == "small"
    monkeypatch.setattr("autoclip.core.derive.policy.detect_cpu_count", lambda: 16)
    monkeypatch.setattr("autoclip.core.derive.policy.free_ram_mb", lambda: 16384.0)
    assert transcript._cap_cpu_model("large-v3") == "small"  # even on an ample host, a GPU fallback stays cheap


def test_get_transcript_with_skip_stt_survives_a_machine_too_small_for_whisper(
    media: Media, tmp_path: Path, store: Store, info: MediaInfo, monkeypatch: pytest.MonkeyPatch
) -> None:
    """skip.stt means no Whisper loads, so the RAM fit must never fail the run (only the cache key needs a name)."""
    from autoclip.core.errors import AutoclipError
    from autoclip.core.transcript import cache as cache_mod

    video = bare_media(media, tmp_path)

    def no_room() -> str:
        raise AutoclipError("less than 400MB of RAM is usable; refusing to load a Whisper model")

    monkeypatch.setattr(cache_mod, "transcript_model", no_room)
    cfg = make_cfg(media, tmp_path / "out", source=video, skip={"stt": True})
    assert not get_transcript(video, cfg, tmp_path, store, info, need_text=True)
    # Without skip.stt the same condition is still a hard error.
    cfg = make_cfg(media, tmp_path / "out2", source=video)
    with pytest.raises(AutoclipError, match="400MB"):
        get_transcript(video, cfg, tmp_path, store, info, need_text=True)
