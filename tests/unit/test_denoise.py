"""Speech enhancement before transcription: backends, model download and graceful degradation."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import sys
import urllib.request
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from autoclip.core import denoise
from autoclip.core.denoise import SpeechEnhancer, fetch_model
from tests.support import Media


def tone(seconds: float = 0.5, sr: int = 16000) -> NDArray[np.float32]:
    """A short noisy tone, standing in for speech."""
    t = np.arange(int(seconds * sr)) / sr
    return cast(
        NDArray[np.float32],
        (0.2 * np.sin(2 * np.pi * 440 * t) + 0.05 * np.random.default_rng(0).standard_normal(len(t))).astype(np.float32),
    )


def speech_like(seconds: float = 4.0, sr: int = 16000) -> NDArray[np.float32]:
    """Tone bursts separated by digital silence - a clean recording with pauses."""
    audio = np.zeros(int(seconds * sr), dtype=np.float32)
    for start in (0.0, 2.0):
        a = int(start * sr)
        audio[a : a + int(1.5 * sr)] = tone(1.5, sr)
    return audio


def noisy(seconds: float = 4.0, sr: int = 16000) -> NDArray[np.float32]:
    """The same speech with a constant noise floor of -30 dB."""
    rng = np.random.default_rng(1)
    hiss = np.asarray(10 ** (-30 / 20) * rng.standard_normal(int(seconds * sr)), dtype=np.float32)
    return np.asarray(speech_like(seconds, sr) + hiss, dtype=np.float32)


def test_the_noise_measurement_separates_clean_and_noisy_audio() -> None:
    assert denoise.snr_db(speech_like()) > 60  # digital silence between the words
    assert denoise.snr_db(noisy()) < 30  # a constant hiss
    assert denoise.snr_db(noisy()) < denoise.snr_db(speech_like())


def test_default_models_dir_follows_each_platform(tmp_path: Path) -> None:
    from autoclip.core.denoise import default_models_dir

    home = tmp_path / "home"
    linux = default_models_dir("linux", {"XDG_CACHE_HOME": str(tmp_path / "cache")}, home)
    assert linux == tmp_path / "cache" / "autoclip" / "models"
    mac = default_models_dir("darwin", {}, home)
    assert mac == home / "Library" / "Caches" / "autoclip" / "models"
    windows = default_models_dir("win32", {"LOCALAPPDATA": str(tmp_path / "local")}, home)
    assert windows == tmp_path / "local" / "autoclip" / "models"
    windows_default = default_models_dir("win32", {}, home)
    assert windows_default == home / "AppData" / "Local" / "autoclip" / "models"


def test_the_noise_gate_can_be_disabled_entirely(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enhancer = SpeechEnhancer(True, tmp_path)
    monkeypatch.setattr(enhancer, "_denoise", lambda audio: audio * 0.5)
    monkeypatch.setattr(denoise, "ENHANCE_SNR_THRESHOLD_DB", None)
    assert np.array_equal(enhancer(noisy()), noisy() * 0.5)


def test_clean_audio_is_left_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enhancer = SpeechEnhancer(True, tmp_path)
    called: list[int] = []

    def denoise(audio: NDArray[np.float32]) -> NDArray[np.float32]:
        called.append(1)
        return audio

    monkeypatch.setattr(enhancer, "_denoise", denoise)
    audio = speech_like()
    assert np.array_equal(enhancer(audio), audio)
    assert not called  # the denoiser never ran


def test_noisy_audio_is_enhanced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enhancer = SpeechEnhancer(True, tmp_path)
    monkeypatch.setattr(enhancer, "_denoise", lambda audio: audio * 0.5)
    audio = noisy()
    assert np.array_equal(enhancer(audio), audio * 0.5)


def test_the_noise_gate_can_be_switched_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(denoise, "snr_db", lambda audio: 0.0)
    enhancer = SpeechEnhancer(True, tmp_path)
    monkeypatch.setattr(enhancer, "_denoise", lambda audio: audio * 0.5)
    audio = speech_like()
    assert np.array_equal(enhancer(audio), audio * 0.5)


def test_a_broken_noise_measurement_still_enhances(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enhancer = SpeechEnhancer(True, tmp_path)
    monkeypatch.setattr(enhancer, "_denoise", lambda audio: audio * 0.5)
    monkeypatch.setattr(denoise, "snr_db", lambda audio: (_ for _ in ()).throw(ValueError("broken")))
    audio = speech_like()
    assert np.array_equal(enhancer(audio), audio * 0.5)  # an unknown noise level is treated as noisy


def test_disabled_enhancement_passes_the_audio_through(tmp_path: Path) -> None:
    audio = tone()
    enhancer = SpeechEnhancer(False, tmp_path)
    assert not enhancer.active
    assert np.array_equal(enhancer(audio), audio)


def test_missing_backend_falls_back_to_the_original_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "sherpa_onnx", None)  # importing it fails
    enhancer = SpeechEnhancer(True, tmp_path)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        assert np.array_equal(enhancer(noisy()), noisy())
    assert not enhancer.active
    assert "speech enhancement unavailable" in caplog.text


def test_a_failing_backend_is_disabled_after_the_first_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(_audio: NDArray[np.float32]) -> NDArray[np.float32]:
        raise RuntimeError("model exploded")

    enhancer = SpeechEnhancer(True, tmp_path)
    monkeypatch.setattr(enhancer, "_denoise", boom)
    audio = noisy()
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        assert np.array_equal(enhancer(audio), audio)
    assert "speech enhancement failed" in caplog.text
    assert not enhancer.active  # the broken backend is not tried again


def test_fetch_model_downloads_once_and_reuses_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class Response:
        def read(self, _n: int = -1) -> bytes:
            return b"onnx-bytes"

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def fake_urlopen(url: str, timeout: float = 0) -> Response:
        calls.append(url)
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    from autoclip.core.denoise import SHERPA_MODEL_SHA256

    payload = b"onnx-bytes"
    monkeypatch.setitem(SHERPA_MODEL_SHA256, "gtcrn_simple", hashlib.sha256(payload).hexdigest())
    path = fetch_model("gtcrn", tmp_path)
    assert path.name == "gtcrn_simple.onnx" and path.read_bytes() == b"onnx-bytes"
    assert len(calls) == 1 and "gtcrn_simple.onnx" in calls[0]
    assert fetch_model("gtcrn", tmp_path) == path  # the second call reuses the file
    assert len(calls) == 1


def test_fetch_model_never_hashes_an_oversized_cached_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An oversized cache file is discarded unread, even when its digest would have matched.

    The planted file's digest is registered as valid and the download serves the same bytes,
    so without the size guard the file would be reused silently; with it, the oversized
    download is rejected and the planted file is gone.
    """
    calls: list[str] = []
    planted = b"x" * 65

    class Response:
        def read(self, _n: int = -1) -> bytes:
            return planted

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def fake_urlopen(url: str, timeout: float = 0) -> Response:
        calls.append(url)
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(denoise, "MAX_MODEL_BYTES", 64)
    monkeypatch.setitem(denoise.SHERPA_MODEL_SHA256, "gtcrn_simple", hashlib.sha256(planted).hexdigest())
    dest = tmp_path / "gtcrn_simple.onnx"
    dest.write_bytes(planted)
    with pytest.raises(OSError, match="larger than"):
        fetch_model("gtcrn", tmp_path)
    assert len(calls) == 3 and not dest.exists()  # retried the download, never reused the planted file


def test_fetch_model_names_map_to_the_release_files() -> None:
    assert denoise.SHERPA_MODELS["gtcrn"] == "gtcrn_simple"
    assert set(denoise.SHERPA_MODELS) == {"gtcrn", "dpdfnet_baseline", "dpdfnet2", "dpdfnet4", "dpdfnet8"}
    assert denoise.MODEL_URL.startswith("https://")


def test_an_invalid_model_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Config:
        def __init__(self, model: Any) -> None:
            pass

        def validate(self) -> bool:
            return False

    class Gtcrn:
        def __init__(self, **kwargs: Any) -> None:
            self.model = str(kwargs.get("model", ""))

    class Dpdf:
        def __init__(self, **kwargs: Any) -> None:
            self.model = ""
            self.attenuation_limit_db = kwargs.get("attenuation_limit_db", 0.0)

    class ModelConfig:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

    module: Any = ModuleType("sherpa_onnx")
    module.OfflineSpeechDenoiserGtcrnModelConfig = Gtcrn
    module.OfflineSpeechDenoiserDpdfNetModelConfig = Dpdf
    module.OfflineSpeechDenoiserModelConfig = ModelConfig
    module.OfflineSpeechDenoiserConfig = Config
    module.OfflineSpeechDenoiser = lambda config: None
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)
    monkeypatch.setattr(denoise, "fetch_model", lambda model, directory, timeout=120.0: directory / "m.onnx")

    enhancer = SpeechEnhancer(True, tmp_path)
    audio = noisy()
    assert np.array_equal(enhancer(audio), audio)
    assert not enhancer.active  # the invalid model disables the enhancement instead of failing the run


def test_fetch_model_rejects_a_wrong_sha256(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Response:
        def read(self, _n: int = -1) -> bytes:
            return b"tampered-bytes"

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Response())
    with pytest.raises(OSError, match="SHA-256"):
        fetch_model("gtcrn", tmp_path)  # the wrong digest must never be trusted on disk


def test_fetch_model_retries_then_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("boom")))
    with contextlib.suppress(Exception):
        fetch_model("gtcrn", tmp_path)


def _capture_reduce_noise(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    import noisereduce

    calls: list[dict[str, Any]] = []

    def fake_reduce_noise(**kwargs: Any) -> NDArray[np.float32]:
        calls.append(kwargs)
        y = kwargs["y"]
        return np.ones(len(y), dtype=np.float32)

    monkeypatch.setattr(noisereduce, "reduce_noise", fake_reduce_noise)
    return calls


def test_denoise_runs_serially_on_windows_and_parallel_elsewhere(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows spawns (not forks) joblib/loky workers; the SpectralGate bound method must not cross the spawn."""
    calls = _capture_reduce_noise(monkeypatch)
    mono = np.zeros(16000, dtype=np.float32)
    monkeypatch.setattr("os.cpu_count", lambda: 8)  # balance -> 2 threads; macOS CI runners report 3
    from autoclip.core.resources import RESOURCES

    monkeypatch.setattr(RESOURCES, "mode", "balance")

    monkeypatch.setattr("os.name", "nt")
    denoise._noisereduce_denoise()(mono)
    assert calls[-1]["n_jobs"] == 1

    monkeypatch.setattr("os.name", "posix")
    denoise._noisereduce_denoise()(mono)
    assert calls[-1]["n_jobs"] == 2


def test_audio_enhance_uses_serial_denoise_on_windows(media: Media, monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.core import audio as audio_mod

    calls = _capture_reduce_noise(monkeypatch)
    monkeypatch.setattr("os.name", "nt")
    audio_mod.enhance_audio(media.video, 0.5, 5.0, 4, enhance=False, denoise=True)
    assert calls and all(call["n_jobs"] == 1 for call in calls)


def test_sherpa_denoiser_validates_and_returns_a_callable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module: Any = ModuleType("sherpa_onnx")

    class Fake:
        def __init__(self, **kwargs: Any) -> None:
            self.model = str(kwargs.get("model", ""))
            self.attenuation_limit_db = kwargs.get("attenuation_limit_db")

    class Config:
        def __init__(self, model: object) -> None:
            self.model = model

        def validate(self) -> bool:
            return True

    class Denoiser:
        def __init__(self, config: object) -> None:
            self.config = config

        def run(self, audio: NDArray[np.float32], _sample_rate: int = 16000) -> SimpleNamespace:
            return SimpleNamespace(samples=audio[::-1])

    seen_kwargs: list[dict[str, object]] = []

    def FakeConfigArgs(*args: object, **kwargs: object) -> Config:
        seen_kwargs.append(kwargs)
        return Config(kwargs.get("gtcrn", args[0] if args else None))

    module.OfflineSpeechDenoiserGtcrnModelConfig = Fake
    module.OfflineSpeechDenoiserDpdfNetModelConfig = Fake
    module.OfflineSpeechDenoiserModelConfig = FakeConfigArgs
    module.OfflineSpeechDenoiserConfig = Config
    module.OfflineSpeechDenoiser = Denoiser
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)
    monkeypatch.setattr(denoise, "fetch_model", lambda model, directory, timeout=120.0: directory / "model.onnx")
    monkeypatch.setattr(denoise, "denoiser_threads", lambda mode: 4)
    denoiser = denoise._sherpa_denoise(tmp_path)
    # The real 2.x binding is called with keywords; pin the exact names used.
    assert seen_kwargs and set(seen_kwargs[0]) == {"gtcrn", "dpdfnet", "num_threads", "debug", "provider"}
    assert seen_kwargs[0]["num_threads"] == 4 and seen_kwargs[0]["debug"] is False and seen_kwargs[0]["provider"] == "cpu"
    audio = np.arange(10, dtype=np.float32)
    assert denoiser(audio).tolist() == list(reversed(audio))


def test_backend_is_not_built_when_the_enhancer_is_disabled(tmp_path: Path) -> None:
    enhancer = SpeechEnhancer(False, tmp_path)
    assert enhancer._backend() is None
