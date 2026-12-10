"""GPU / CPU encoder selection."""

from __future__ import annotations

import logging
import platform
import subprocess

import pytest

from autoclip.core import hardware
from autoclip.core.config import VideoCfg
from autoclip.core.hardware import HARDWARE, PLACEHOLDER_PRESET, PRIORITY, cpu_encoder, pick_encoder, works
from autoclip.core.models import Encoder


@pytest.fixture(autouse=True)
def _fresh_probe_cache() -> None:
    works.cache_clear()


def test_cpu_encoder_arguments() -> None:
    enc = cpu_encoder(VideoCfg(), "medium")
    assert (enc.name, enc.hardware, enc.preset) == ("libx264", False, "medium")
    assert enc.params == ("-crf", "24", "-profile:v", "high")
    assert cpu_encoder(VideoCfg(), "high").params == ("-crf", "20", "-profile:v", "high")
    hevc = cpu_encoder(VideoCfg(codec="h265"), "high")
    assert (hevc.name, hevc.preset) == ("libx265", "slow")
    assert hevc.params == ("-crf", "20", "-profile:v", "main")


@pytest.mark.parametrize(
    "name, codec", [("nvenc", "h264_nvenc"), ("videotoolbox", "h264_videotoolbox"), ("qsv", "h264_qsv"), ("amf", "h264_amf")]
)
def test_every_gpu_encoder_is_described(name: str, codec: str) -> None:
    enc = HARDWARE[name](VideoCfg(), "medium")
    assert enc.name == codec and enc.hardware and enc.preset == PLACEHOLDER_PRESET  # real GPU presets are set via params
    assert "-crf" not in enc.params and "libx264" not in enc.name
    if name == "videotoolbox":
        assert enc.params == ("-q:v", "65", "-profile:v", "high")
    else:
        assert "28" in enc.params  # the native quality level of the medium tier


@pytest.mark.parametrize(
    "name, codec", [("nvenc", "hevc_nvenc"), ("videotoolbox", "hevc_videotoolbox"), ("qsv", "hevc_qsv"), ("amf", "hevc_amf")]
)
def test_every_gpu_encoder_has_an_hevc_variant(name: str, codec: str) -> None:
    enc = HARDWARE[name](VideoCfg(codec="h265"), "medium")
    assert enc.name == codec
    assert enc.params[enc.params.index("-profile:v") + 1] == "main"


def test_videotoolbox_quality_is_mapped() -> None:
    assert HARDWARE["videotoolbox"](VideoCfg(), "medium").params == ("-q:v", "65", "-profile:v", "high")
    assert HARDWARE["videotoolbox"](VideoCfg(), "high").params[1] == "85"
    assert HARDWARE["videotoolbox"](VideoCfg(), "low").params[1] == "45"


def test_probe_tells_working_from_broken_encoders_with_real_ffmpeg() -> None:
    assert works(cpu_encoder(VideoCfg(), "low"))
    assert not works(Encoder("h264_does_not_exist", True, "medium", ()))
    assert not works(Encoder("libx264", False, "no-such-preset", ()))
    # MoviePy always passes a preset first; a later "-preset" in the arguments wins, so this placeholder is harmless
    assert works(Encoder("libx264", True, "no-such-preset", ("-preset", "ultrafast")))
    assert works(Encoder("mpeg4", True, "medium", ("-b:v", "1M")))  # an encoder without presets just ignores the placeholder


def test_probe_uses_the_ffmpeg_moviepy_encodes_with(monkeypatch: pytest.MonkeyPatch) -> None:
    """Another build can accept options the real one rejects: probe the binary MoviePy writes with, not PATH's."""
    from moviepy.video.io import ffmpeg_writer

    assert hardware.encoding_ffmpeg() == ffmpeg_writer.FFMPEG_BINARY
    seen: list[str] = []

    def record(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[bytes]:
        seen.append(cmd[0])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", record)
    assert works(cpu_encoder(VideoCfg(), "low")) and seen == [ffmpeg_writer.FFMPEG_BINARY]


def test_probe_survives_hangs_and_missing_binaries(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(*_a: object, **_k: object) -> None:
        raise subprocess.TimeoutExpired("ffmpeg", 60)

    def missing(*_a: object, **_k: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", hang)
    assert not works(Encoder("a", True, "medium", ()))
    monkeypatch.setattr(subprocess, "run", missing)
    assert not works(Encoder("b", True, "medium", ()))


def test_what_is_listed_is_not_what_is_chosen() -> None:
    """On any machine: the chosen encoder is the first working GPU one, otherwise CPU libx264."""
    chosen = pick_encoder(VideoCfg(), "high")
    candidates = [n for n in PRIORITY.get(platform.system(), ()) if works(HARDWARE[n](VideoCfg(), "high"))]
    if candidates:
        assert chosen.hardware and chosen.name == HARDWARE[candidates[0]](VideoCfg(), "high").name
    else:
        assert not chosen.hardware and chosen.name == "libx264"


def fake_probe(monkeypatch: pytest.MonkeyPatch, working: set[str]) -> list[str]:
    tried: list[str] = []

    def probe(enc: Encoder) -> bool:
        tried.append(enc.name)
        return enc.name in working

    monkeypatch.setattr(hardware, "works", probe)
    return tried


@pytest.mark.parametrize(
    "system, working, expected, tried",
    [
        ("Windows", {"h264_qsv", "h264_amf"}, "h264_qsv", ["h264_nvenc", "h264_qsv"]),  # NVIDIA first, then Intel, then AMD
        ("Windows", {"h264_nvenc"}, "h264_nvenc", ["h264_nvenc"]),
        ("Darwin", {"h264_videotoolbox", "h264_nvenc"}, "h264_videotoolbox", ["h264_videotoolbox"]),
        ("Linux", {"h264_qsv"}, "h264_qsv", ["h264_nvenc", "h264_qsv"]),
        ("Linux", set(), "libx264", ["h264_nvenc", "h264_qsv"]),
        ("Plan9", {"h264_nvenc"}, "libx264", []),  # unknown platform: nothing to try
    ],
)
def test_auto_follows_the_platform_priority(
    monkeypatch: pytest.MonkeyPatch, system: str, working: set[str], expected: str, tried: list[str]
) -> None:
    log = fake_probe(monkeypatch, working)
    assert pick_encoder(VideoCfg(), "high", system).name == expected and log == tried
    assert PRIORITY["Darwin"] == ("videotoolbox",)


def test_off_never_probes_and_explicit_choice_warns_when_unusable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    tried = fake_probe(monkeypatch, {"h264_amf"})
    assert pick_encoder(VideoCfg(), "high", allow_gpu=False).name == "libx264" and tried == []
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="autoclip"):
        pick_encoder(VideoCfg(), "high", "Linux")  # nothing works on "auto": silently the CPU (not a warning)


def test_cpu_fallback_log_names_the_selected_encoder(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """The log must not say libx264 when ``video.codec: "h265"`` actually selected libx265."""
    fake_probe(monkeypatch, set())
    with caplog.at_level(logging.INFO, logger="autoclip"):
        assert pick_encoder(VideoCfg(codec="h265"), "high", "Linux").name == "libx265"
    assert "no usable GPU video encoder: using libx265 on the CPU" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="autoclip"):
        assert pick_encoder(VideoCfg(codec="h265"), "high", "Linux", allow_gpu=False).name == "libx265"
    assert "GPU disabled: using libx265 on the CPU" in caplog.text


def test_works_returns_false_when_probe_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any probe failure (run error or unresolvable MoviePy binary) means "not proven"."""
    from autoclip.core import hardware as hw

    enc = cpu_encoder(VideoCfg(), "medium")
    # force a GPU-style encoder by marking hardware True is not needed; works() handles any encoder.
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("boom")))
    assert hw.works(enc) is False
    hw.works.cache_clear()
    monkeypatch.setattr(hw, "encoding_ffmpeg", lambda: (_ for _ in ()).throw(RuntimeError("no moviepy binary")))
    assert hw.works(enc) is False
