"""faster-whisper session: chunked standalone or fused transcription."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from ..config import Config
from ..cutmap import CutMap
from ..denoise import SpeechEnhancer
from ..derive.constants import CHUNK_MINUTES as _CHUNK_MINUTES
from ..derive.constants import (
    HALLUCINATION_SILENCE_THRESHOLD,
    transcription_beam_size,
)
from ..derive.policy import whisper_model_for
from ..errors import AutoclipError
from ..events import Cancelled, CancelToken
from ..log import speed_text, traced
from ..media import decode_audio
from ..model_engine import release_allocations
from ..models import MediaInfo, Segment
from .constants import TRANSCRIPT_CACHE_FORMAT, WHISPER_NEVER_FIT, WHISPER_RAM_MB, WHISPER_SR

log = logging.getLogger("autoclip")


def _cap_cpu_model(name: str) -> str:
    """A GPU failure never loads a CUDA-sized model on the CPU: cap at ``small`` (``medium`` is already ~5x slower)."""
    order = tuple(WHISPER_RAM_MB)
    if name not in order:  # custom model names/paths are never downgraded
        return name
    return name if order.index(name) <= order.index("small") else "small"


def fit_whisper_model(name: str, device: str) -> str:
    """A smaller Whisper model when free RAM cannot hold ``name`` (CPU only; GPU memory is separate)."""
    if device == "cuda" or name not in WHISPER_RAM_MB:
        return name
    usable = _facade.RESOURCES.usable_memory() // _facade.MB
    fitting = [m for m, mb in WHISPER_RAM_MB.items() if m not in WHISPER_NEVER_FIT and mb <= min(usable, WHISPER_RAM_MB[name])]
    chosen = fitting[-1] if fitting else next(iter(WHISPER_RAM_MB))
    if not fitting:
        raise AutoclipError(f"less than {WHISPER_RAM_MB['tiny']}MB of RAM is usable; refusing to load a Whisper model")
    if chosen != name:
        log.warning("whisper '%s' needs ~%dMB but ~%dMB is usable: using '%s'", name, WHISPER_RAM_MB[name], usable, chosen)
    return chosen


def transcript_model() -> str:
    """The Whisper model chosen for this run, after the free-memory fit is applied."""
    device = asr_device()
    return fit_whisper_model(whisper_model_for(device), device)


def asr_device() -> str:
    """The device the ASR model runs on (the GPU when CUDA is present, otherwise the CPU)."""
    import ctranslate2

    return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"


def _model_is_cached(model_name: str) -> bool:
    """Whether faster-whisper already has ``model_name`` in its default cache (never touches the network)."""
    from faster_whisper.utils import download_model

    try:
        download_model(model_name, local_files_only=True)
    except Exception:
        return False
    return True


def _download_model(model_name: str) -> None:
    """Download ``model_name`` into the default cache (called automatically on first use)."""
    from faster_whisper.utils import download_model

    download_model(model_name, local_files_only=False)


def _warmup_model(model: Any) -> None:
    """Run a second of silence through ``model`` so a broken CUDA runtime fails now, not mid-file.

    ``ctranslate2`` links a specific CUDA/cuBLAS/cuDNN combination: a newer toolkit or a
    half-installed driver can let the model *load* and only fail on the first real inference.
    Probing a library name was Linux-only and missed cuDNN; an actual inference is portable and
    fails exactly where the real work would.
    """
    stream, _ = model.transcribe(np.zeros(WHISPER_SR, dtype=np.float32), vad_filter=False, word_timestamps=False)
    for _ in stream:  # consume the generator: the compute happens here
        pass


def _vad_failure(exc: Exception) -> bool:
    """Whether ``exc`` is a failure of faster-whisper's voice-activity detection (VAD) step."""
    text = str(exc).lower()
    return "vad" in text or "silero" in text or "onnxruntime" in text or "onnx" in text


def _device_label(dev: str) -> str:
    return "GPU" if dev == "cuda" else dev.upper() if dev == "cpu" else dev


def _device_failure(attempts: list[tuple[str, Exception]]) -> str:
    """A compact description of every device that was tried and why it failed."""
    last: dict[str, Exception] = {}
    for dev, exc in attempts:
        last[dev] = exc
    parts: list[str] = []
    for dev in ("cuda", "cpu"):
        if dev in last:
            exc = last[dev]
            parts.append(f"{_device_label(dev)}: {type(exc).__name__}: {exc}")
    return "; ".join(parts)


def _partial_append(path: Path, header: dict[str, Any], row: dict[str, Any]) -> None:
    """Append one resumable chunk record; a stale or torn partial is repaired first."""
    header_line = json.dumps(header, ensure_ascii=False, separators=(",", ":")) + "\n"
    stale = False
    if path.exists():
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines, stale = [], True
        stale = True if not lines else lines[0] != header_line.rstrip("\n")
        if not stale:
            good = [lines[0]]
            for line in lines[1:]:
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    break  # a crash mid-write left a torn line: keep the valid prefix
                if not isinstance(parsed, dict) or parsed.get("type") != "chunk" or not isinstance(parsed.get("rows"), list):
                    break
                good.append(line)
            if len(good) != len(lines):
                path.write_text("\n".join(good) + "\n", encoding="utf-8")
    if not path.exists() or stale:
        path.write_text(header_line, encoding="utf-8")
    with path.open("a", encoding="utf-8") as part:
        part.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        part.flush()
        os.fsync(part.fileno())


def _partial_load(path: Path, key: Mapping[str, Any], chunk_count: int) -> tuple[list[dict[str, Any]], str | None, int]:
    """Load a resumable transcript cache, discarding it wholesale if it cannot be trusted."""
    if not path.exists():
        return [], None, 0
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        header = json.loads(lines[0])
        if (
            not isinstance(header, dict)
            or header.get("type") != "meta"
            or header.get("meta") != dict(key)
            or header.get("format") != TRANSCRIPT_CACHE_FORMAT
        ):
            return [], None, 0
        raw: list[dict[str, Any]] = []
        language: str | None = None
        done = 0
        for line in lines[1:]:
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("type") != "chunk" or not isinstance(row.get("rows"), list):
                return [], None, 0
            rows = row["rows"]
            raw.extend(rows)
            language = row.get("language") or language
            done = max(done, int(row.get("done", 0)))
        if done > chunk_count:
            return [], None, 0
        return raw, language, done
    except (OSError, json.JSONDecodeError, TypeError, ValueError, IndexError):
        return [], None, 0  # IndexError: a crash-truncated empty partial has no header line


def _release_whisper(model: Any | None) -> None:
    """Release the native CTranslate2 model as soon as transcription is finished."""
    if model is None:
        return
    try:
        native = getattr(model, "model", None)
        if native is not None and hasattr(native, "unload_model"):
            try:
                native.unload_model(to_cpu=False)
            except Exception as exc:
                log.warning("could not unload Whisper's native model (%s: %s); releasing references anyway", type(exc).__name__, exc)
    finally:
        del model
        release_allocations()


def _map_local_time(t: float, pieces: Sequence[tuple[float, float, float]], *, at_end: bool = False) -> tuple[float, float]:
    """Map a time inside a concatenated chunk to absolute playback and source times.

    ``at_end`` says the time is the END of a word/segment: a time exactly on a piece boundary then
    belongs to the previous piece (it closes it), while a START on the boundary opens the next one.
    """
    offset = 0.0
    for index, (source_start, source_end, optimized_start) in enumerate(pieces):
        width = source_end - source_start
        limit = offset + width
        # A start sitting exactly on a boundary belongs to the next piece, an end to this one;
        # otherwise a boundary sample is silently attributed to the wrong side of the cut.
        on_boundary = t > limit if at_end else t >= limit
        if index != len(pieces) - 1 and on_boundary:
            offset = limit
            continue
        local = min(max(t - offset, 0.0), width)
        return optimized_start + local, source_start + local
    return 0.0, 0.0


class WhisperSession:
    """One resident Whisper model for a whole transcription pass (standalone or fused into the assembly).

    The model is loaded lazily on the first chunk: when the partial cache already holds every
    chunk, the transcript is replayed without touching ``faster_whisper`` at all.
    """

    def __init__(
        self,
        src: Path,
        *,
        enhancer: SpeechEnhancer | None = None,
        model_name_override: str | None = None,
        partial_path: Path | None = None,
        partial_meta: Mapping[str, Any] | None = None,
        chunk_count: int = 0,
    ) -> None:
        self.src = src
        self.enhancer = enhancer
        self.model_name_override = model_name_override
        self.partial_path, self.partial_meta = partial_path, partial_meta
        self.chunk_count = chunk_count
        self.raw, self.language, self.start_chunk = (
            _partial_load(partial_path, partial_meta, chunk_count)
            if partial_path is not None and partial_meta is not None
            else ([], None, 0)
        )
        self._model: Any = None
        self._device = ""
        self._model_name = ""
        self._attempts: list[tuple[str, Exception]] = []
        self._vad = True
        self.failed = False  # set by the assembly if a fused chunk fails; the run then degrades to audio-only
        if self.start_chunk:
            log.info("resuming transcript from partial cache after chunk %d", self.start_chunk)

    @property
    def complete(self) -> bool:
        """Whether the partial cache already holds every chunk (no model needed)."""
        return self.chunk_count > 0 and self.start_chunk >= self.chunk_count

    def _load(self, dev: str) -> Any:
        from faster_whisper import WhisperModel

        return WhisperModel(
            self._model_name,
            device=dev,
            compute_type="float16" if dev == "cuda" else "int8",
            cpu_threads=_facade.RESOURCES.cpu_budget(),
            local_files_only=True,
        )

    def _load_cpu(self) -> None:
        try:
            self._model = self._load("cpu")
        except Exception as ce:
            self._attempts.append(("cpu", ce))
            raise AutoclipError(f"Whisper failed on every available device ({_device_failure(self._attempts)})") from ce

    def ensure_model(self) -> None:
        """Load the resident model once, falling back from CUDA to a CPU-capped model."""
        if self._model is not None:
            return
        device = asr_device()
        # The override is already the model chosen for this run; re-fitting it here would let a
        # transient RAM reading produce rows under a different key than the one we record.
        self._model_name = self.model_name_override or _facade.transcript_model()
        # Whisper models download automatically on first use (consent is not a configuration option)
        if not _facade._model_is_cached(self._model_name):
            _facade._download_model(self._model_name)
        if device == "cuda":
            try:
                self._model = self._load(device)
                _warmup_model(self._model)
            except Exception as e:
                log.warning("the CUDA runtime cannot run Whisper (%s): using the CPU", e)
                self._attempts.append(("cuda", e))
                _release_whisper(self._model)
                device = "cpu"
                self._model_name = fit_whisper_model(_cap_cpu_model(self._model_name), device)  # no multi-hour CPU fallback
                self._load_cpu()
        else:
            try:
                self._model = self._load(device)
            except Exception as e:
                self._attempts.append(("cpu", e))
                raise AutoclipError(f"Whisper failed on every available device ({_device_failure(self._attempts)})") from e
        self._device = device
        self._warn_slow_cpu()
        log.info(
            "whisper model=%s device=%s%s cpu_threads=%d",
            self._model_name,
            device,
            " (GPU)" if device == "cuda" else "",
            _facade.RESOURCES.cpu_budget(),
        )

    def transcribe_chunk(
        self,
        k: int,
        pieces: Sequence[tuple[float, float, float]],
        cancel: CancelToken | None = None,
    ) -> None:
        """Transcribe one already-decoded chunk and append its rows to the partial cache."""
        if k <= self.start_chunk or not pieces:
            return
        self.ensure_model()
        if cancel is not None:
            cancel.check()
        audio = np.concatenate([decode_audio(self.src, start, end - start, WHISPER_SR) for start, end, _ in pieces])
        if self.enhancer is not None:
            audio = self.enhancer(audio)
        while True:
            try:
                stream, found = self._model.transcribe(
                    audio,
                    vad_filter=self._vad,
                    word_timestamps=True,
                    language=self.language,
                    condition_on_previous_text=False,
                    beam_size=transcription_beam_size(self._device),
                    multilingual=False,  # detect once, then reuse: per-window detection drifts into other languages
                    hallucination_silence_threshold=HALLUCINATION_SILENCE_THRESHOLD,
                )
                chunk_rows: list[dict[str, Any]] = []
                for seg in stream:
                    word_rows = []
                    for word in seg.words or []:
                        playback_start, source_start = _facade._map_local_time(float(word.start), pieces)
                        playback_end, source_end = _facade._map_local_time(float(word.end), pieces, at_end=True)
                        word_rows.append(
                            {
                                "start": playback_start,
                                "end": playback_end,
                                "word": word.word,
                                "source_start": source_start,
                                "source_end": source_end,
                            }
                        )
                    playback_start, source_start = _facade._map_local_time(float(seg.start), pieces)
                    playback_end, source_end = _facade._map_local_time(float(seg.end), pieces, at_end=True)
                    chunk_rows.append(
                        {
                            "start": playback_start,
                            "end": playback_end,
                            "text": seg.text,
                            "source_start": source_start,
                            "source_end": source_end,
                            "words": word_rows,
                        }
                    )
                if cancel is not None:
                    cancel.check()
                self.raw.extend(chunk_rows)
                self.language = self.language or found.language
                if self.partial_path is not None and self.partial_meta is not None:
                    _partial_append(
                        self.partial_path,
                        {"type": "meta", "meta": dict(self.partial_meta), "format": TRANSCRIPT_CACHE_FORMAT},
                        {"type": "chunk", "done": k, "language": self.language, "rows": chunk_rows},
                    )
                del audio
                log.info(
                    "  transcribed chunk %d/%d (%.0f-%.0fs): %d segments so far",
                    k,
                    self.chunk_count,
                    pieces[0][0],
                    sum(end - start for start, end, _ in pieces),
                    len(self.raw),
                )
                break
            except Cancelled:
                raise
            except Exception as e:
                if self._vad and _vad_failure(e):
                    log.warning("VAD failed on %s (%s); retrying this chunk without VAD", _device_label(self._device), e)
                    self._vad = False
                    continue
                if self._device == "cuda":
                    log.warning("Whisper failed on the GPU for this chunk (%s); retrying on the CPU", e)
                    self._attempts.append(("cuda", e))
                    self._device = "cpu"
                    _release_whisper(self._model)
                    self._model = None
                    # A mid-file GPU failure must not silently load a CUDA-sized model on the CPU either.
                    self._model_name = fit_whisper_model(_cap_cpu_model(self._model_name), "cpu")
                    self._warn_slow_cpu()
                    self._load_cpu()
                    continue
                self._attempts.append(("cpu", e))
                raise AutoclipError(f"Whisper failed on every available device ({_device_failure(self._attempts)})") from e

    def _warn_slow_cpu(self) -> None:
        if self._device == "cpu" and self._model_name in ("medium", "large-v3"):
            log.warning(
                "whisper '%s' on the CPU is much slower than 'small' (about 5x); a long video can take hours",
                self._model_name,
            )

    def close(self) -> None:
        """Release the native model and enhancer (idempotent)."""
        _release_whisper(self._model)
        self._model = None
        if self.enhancer is not None:
            self.enhancer.close()
            self.enhancer = None


@traced("transcribe")
def transcribe(
    src: Path,
    cfg: Config,
    info: MediaInfo,
    enhancer: SpeechEnhancer | None = None,
    *,
    chunks: Sequence[Sequence[tuple[float, float, float]]] | None = None,
    cutmap: CutMap | None = None,
    model_name_override: str | None = None,
    partial_path: Path | None = None,
    partial_meta: Mapping[str, Any] | None = None,
    cancel: CancelToken | None = None,
) -> list[Segment]:
    """Transcribe one source, chunk by chunk, reusing a single resident Whisper model."""
    cutmap = cutmap or CutMap.identity(info.duration)
    chunks = list(chunks) if chunks is not None else cutmap.chunked_pieces(_CHUNK_MINUTES * 60.0)
    t0 = time.perf_counter()
    session = WhisperSession(
        src,
        enhancer=enhancer,
        model_name_override=model_name_override,
        partial_path=partial_path,
        partial_meta=partial_meta,
        chunk_count=len(chunks),
    )
    language = session.language
    try:
        if not session.complete:
            session.ensure_model()  # standalone transcription always loads once, even for empty chunks
            for k, pieces in enumerate(chunks, 1):
                if cancel is not None:
                    cancel.check()
                session.transcribe_chunk(k, pieces, cancel=cancel)
            language = session.language
    finally:
        session.close()
    log.info(
        "  language %s, %d segments in %.1fs (%s)",
        language,
        len(session.raw),
        time.perf_counter() - t0,
        speed_text(info.duration, time.perf_counter() - t0),
    )
    return cast(list[Segment], _facade.to_segments(session.raw))


_facade: Any
try:
    from autoclip.core import transcript as _facade
except Exception:  # pragma: no cover
    _facade = None

__all__ = [
    "WhisperSession",
    "_cap_cpu_model",
    "_device_failure",
    "_device_label",
    "_download_model",
    "_facade",
    "_map_local_time",
    "_model_is_cached",
    "_partial_append",
    "_partial_load",
    "_release_whisper",
    "_vad_failure",
    "_warmup_model",
    "asr_device",
    "fit_whisper_model",
    "log",
    "transcribe",
    "transcript_model",
]
