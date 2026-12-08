"""Disk cache for Whisper transcripts on the nominal clock (resume support)."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..config import Config
from ..cutmap import CutMap, MeasuredTimeline
from ..denoise import default_models_dir
from ..derive.constants import CHUNK_MINUTES as _CHUNK_MINUTES
from ..derive.constants import (
    ENHANCE_ATTENUATION_DB,
    ENHANCE_SNR_THRESHOLD_DB,
    HALLUCINATION_SILENCE_THRESHOLD,
)
from ..derive.policy import whisper_model_for
from ..errors import AutoclipError
from ..events import Cancelled, CancelToken
from ..log import traced
from ..media import atomic_write_text
from ..models import MediaInfo, Segment, Word
from ..store import Store
from .constants import TRANSCRIPT_CACHE_FORMAT
from .parsing import _map_segments, load_transcript_file, to_segments
from .whisper import asr_device, transcript_model

log = logging.getLogger("autoclip")

from typing import Any as _Any  # noqa: E402

_facade: _Any
try:
    from autoclip.core import transcript as _facade
except Exception:  # pragma: no cover
    _facade = None


def _cache_key(src: Path, model: str, cutmap: CutMap, *, enhance: bool = True) -> dict[str, Any]:
    """Identity of a transcription run: the cached transcript is reused only while this is unchanged."""
    st = src.stat()
    return {
        "source": f"{src.name}:{st.st_size}:{st.st_mtime_ns}",
        "model": model,
        "language": None,
        "multilingual": False,
        "hallucination_silence_threshold": HALLUCINATION_SILENCE_THRESHOLD,
        "word_timestamps": True,
        "format": TRANSCRIPT_CACHE_FORMAT,
        "cut_map": cutmap.fingerprint,
        "enhance": (
            {"backend": "gtcrn", "snr_threshold_db": ENHANCE_SNR_THRESHOLD_DB, "attenuation_db": ENHANCE_ATTENUATION_DB}
            if enhance
            else None
        ),
        "chunk_minutes": _CHUNK_MINUTES,
    }


def _load_cached_transcript(cache_file: Path, key: Mapping[str, Any]) -> list[Segment]:
    """The cached segments when the cache matches ``key``; an empty list otherwise."""
    if not cache_file.exists():
        return []
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
            raise ValueError("the cached transcript does not contain a segment list")
        if data.get("meta") == key and data.get("format") == TRANSCRIPT_CACHE_FORMAT:
            segments = to_segments(data["segments"])
            log.info("reusing cached transcript %s (%d segments)", cache_file.name, len(segments))
            return segments
        log.warning("cached transcript is stale (input, model, language or optimized timeline changed): transcribing again")
    except (OSError, json.JSONDecodeError, TypeError, KeyError, ValueError) as exc:
        log.warning("cached transcript '%s' is unreadable (%s): transcribing again", cache_file.name, exc)
    return []


def _sidecar_transcript(src: Path) -> Path | None:
    """A transcript that ships next to the source: ``<name>.json`` first, then ``<name>.srt``."""
    for suffix in (".json", ".srt"):
        candidate = src.with_suffix(suffix)
        if candidate.is_file():
            return candidate
    return None


def _sidecar_segments(path: Path, cutmap: CutMap | None = None) -> list[Segment]:
    """The segments of a sidecar transcript, or ``[]`` when it cannot be used (falls back to the next source)."""
    try:
        try:
            peeked = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            peeked = None
        own_cache = isinstance(peeked, dict) and peeked.get("format") == TRANSCRIPT_CACHE_FORMAT
        segments = load_transcript_file(path)
        if not segments:
            raise ValueError("it has no cues")
        if own_cache:
            # an autoclip transcript cache stores playback times already; re-mapping would double-shift them
            log.info("using the sidecar transcript '%s' as autoclip-format segments (%d segments)", path.name, len(segments))
            return segments
    except Exception as e:  # a broken sidecar must not cost the video when Whisper can replace it
        log.warning("the sidecar transcript '%s' cannot be used (%s: %s); using another source", path.name, type(e).__name__, e)
        return []
    log.info("using the sidecar transcript '%s' (%d segments)", path.name, len(segments))
    return _map_segments(segments, cutmap)


@traced("get_transcript")
def get_transcript(
    src: Path,
    cfg: Config,
    work_dir: Path,
    store: Store,
    info: MediaInfo,
    need_text: bool = True,
    subtitle: Path | None = None,
    subtitle_manual: bool = False,
    name: str | None = None,
    cutmap: CutMap | None = None,
    cache_source: Path | None = None,
    model_name_override: str | None = None,
    stt_failed: bool = False,
    timeline: MeasuredTimeline | None = None,
    cancel: CancelToken | None = None,
) -> bool:
    """Put the transcript of ``src`` into ``store`` (sidecar file, downloaded subtitles, disk cache or Whisper).

    All mapping is monotone and piecewise: ``start/end`` are playback times, while ``source_start/source_end`` retain
    the original source timeline. On a re-encoded source, every caller path maps through the one cut map.

    ``model_name_override`` pins the cache key to the model already chosen for this run. ``stt_failed`` suppresses a
    fresh Whisper pass after a fused failure; a complete partial is still replayed and kept for a later resume.
    ``timeline`` translates the nominal playback clock used by the cached transcript to the real assembled file;
    the cache itself stays nominal so old entries remain valid.
    """
    if not need_text:
        return False
    cutmap = cutmap or CutMap.identity(info.duration)
    cache_src = cache_source or src
    stem = name or cache_src.stem
    sidecar = _sidecar_transcript(cache_src)
    if sidecar is not None:
        segments = _sidecar_segments(sidecar, cutmap)
        if segments:
            store.put_segments(_remap_segments(segments, timeline))
            return True
    if subtitle is not None:
        downloaded = _downloaded_segments(subtitle, subtitle_manual, cutmap)
        if downloaded:
            store.put_segments(_remap_segments(downloaded, timeline))
            return True
    if model_name_override:
        selected_model = model_name_override
    elif cfg.skip.stt:
        # No Whisper will load, so the RAM fit must not be able to fail the run: the cache key
        # only needs a stable model name.
        try:
            selected_model = transcript_model()
        except AutoclipError:
            selected_model = whisper_model_for(asr_device())
    else:
        selected_model = transcript_model()
    cache_file, key = work_dir / f"{stem}.transcript.json", _cache_key(cache_src, selected_model, cutmap, enhance=not cfg.skip.denoise)
    partial = work_dir / f"{stem}.transcript.partial.jsonl"
    segments = _load_cached_transcript(cache_file, key)
    if not segments:
        if stt_failed:
            log.warning("transcription was disabled after a failure while assembling; selecting on audio only")
            return False  # the partial is kept so a later run can resume it
        if cfg.skip.stt:
            log.info("skip.stt is set: no cached transcript or subtitle is available")
            partial.unlink(missing_ok=True)
            return False
        if not info.has_audio:
            log.info("the video has no audio: there is no transcript to produce")
            partial.unlink(missing_ok=True)
            return False
        enhancer = _facade.SpeechEnhancer(True, default_models_dir()) if not cfg.skip.denoise else None
        try:
            segments = _facade.transcribe(
                src,
                cfg,
                info,
                enhancer,
                cutmap=cutmap,
                model_name_override=selected_model,
                partial_path=partial,
                partial_meta=key,
                cancel=cancel,
            )
        except Cancelled:
            raise
        except Exception as e:
            detail = str(e) if isinstance(e, AutoclipError) else f"{type(e).__name__}: {e}"
            log.warning("transcription skipped (%s): selecting on audio only; captions and titles need a transcript", detail)
            return False
        cache_payload = {
            "meta": key,
            "format": TRANSCRIPT_CACHE_FORMAT,
            "segments": [_plain(s) for s in segments],
        }
        atomic_write_text(cache_file, json.dumps(cache_payload, ensure_ascii=False))
    partial.unlink(missing_ok=True)  # the cache now carries the full transcript; the partial is redundant
    store.put_segments(_remap_segments(segments, timeline))
    return bool(segments)


def _remap_segments(segments: list[Segment], timeline: MeasuredTimeline | None) -> list[Segment]:
    """Put cached nominal playback times onto the real assembled timeline (identity when absent)."""
    if timeline is None:
        return segments
    return [
        Segment(
            timeline.to_real(segment.start),
            timeline.to_real(segment.end),
            segment.text,
            [
                Word(timeline.to_real(word.start), timeline.to_real(word.end), word.text, word.pseudo, word.source_start, word.source_end)
                for word in segment.words
            ],
            segment.pseudo,
            segment.source_start,
            segment.source_end,
        )
        for segment in segments
    ]


def _downloaded_segments(path: Path, manual: bool, cutmap: CutMap | None = None) -> list[Segment]:
    """The segments of a downloaded subtitle file, or ``[]`` when it cannot be used."""
    try:
        segments = load_transcript_file(path)
        if not segments:
            raise ValueError("it has no cues")
    except Exception as e:  # a broken subtitle must not cost the video when Whisper can replace it
        log.warning("the downloaded subtitles '%s' cannot be used (%s: %s); using another source", path.name, type(e).__name__, e)
        return []
    log.info("using the downloaded %s subtitles as the transcript (%d segments)", "manual" if manual else "automatic", len(segments))
    return _map_segments(segments, cutmap)


def _plain(seg: Segment) -> dict[str, Any]:
    """A segment as the JSON dict the cache stores (real word times only)."""
    words = (
        []
        if seg.pseudo
        else [
            {"start": w.start, "end": w.end, "word": w.text, "source_start": w.source_start, "source_end": w.source_end} for w in seg.words
        ]
    )
    return {
        "start": seg.start,
        "end": seg.end,
        "text": seg.text,
        "source_start": seg.source_start,
        "source_end": seg.source_end,
        "words": words,
    }


__all__ = [
    "_cache_key",
    "_downloaded_segments",
    "_facade",
    "_load_cached_transcript",
    "_plain",
    "_remap_segments",
    "_sidecar_segments",
    "_sidecar_transcript",
    "get_transcript",
    "log",
]
