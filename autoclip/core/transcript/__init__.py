"""Transcripts: parse .srt/.json, run faster-whisper, cache on disk and load into SQLite.

This module is a stable facade over the transcript submodules.  Public and historically patched
names are re-exported here so callers and tests keep one import path.
"""

from __future__ import annotations

from ..denoise import SpeechEnhancer
from ..derive.constants import CHUNK_MINUTES as _CHUNK_MINUTES
from ..resources import MB as _MB
from ..resources import RESOURCES as _RESOURCES
from . import cache as _cache
from . import constants as _constants
from . import fused as _fused
from . import parsing as _parsing
from . import whisper as _whisper
from .cache import (
    _cache_key,
    _downloaded_segments,
    _load_cached_transcript,
    _plain,
    _remap_segments,
    _sidecar_segments,
    _sidecar_transcript,
    get_transcript,
)
from .constants import (
    CJK,
    SRT_TIME,
    TRANSCRIPT_CACHE_FORMAT,
    WHISPER_NEVER_FIT,
    WHISPER_RAM_MB,
    WHISPER_SR,
)
from .fused import (
    FusedStt,
)
from .parsing import (
    _bare,
    _map_segments,
    _strip_rolling,
    load_transcript_file,
    normalize_cues,
    parse_srt,
    to_segments,
    tokenize,
)
from .whisper import (
    WhisperSession,
    _cap_cpu_model,
    _device_failure,
    _device_label,
    _download_model,
    _map_local_time,
    _model_is_cached,
    _partial_append,
    _partial_load,
    _release_whisper,
    _vad_failure,
    _warmup_model,
    asr_device,
    fit_whisper_model,
    transcribe,
    transcript_model,
)

_ = (_cache, _constants, _fused, _parsing, _whisper)

RESOURCES = _RESOURCES
MB = _MB
log = _parsing.log

__all__ = [
    "CJK",
    "MB",
    "RESOURCES",
    "SRT_TIME",
    "TRANSCRIPT_CACHE_FORMAT",
    "WHISPER_NEVER_FIT",
    "WHISPER_RAM_MB",
    "WHISPER_SR",
    "_CHUNK_MINUTES",
    "FusedStt",
    "SpeechEnhancer",
    "WhisperSession",
    "_bare",
    "_cache_key",
    "_cap_cpu_model",
    "_device_failure",
    "_device_label",
    "_download_model",
    "_downloaded_segments",
    "_load_cached_transcript",
    "_map_local_time",
    "_map_segments",
    "_model_is_cached",
    "_partial_append",
    "_partial_load",
    "_plain",
    "_release_whisper",
    "_remap_segments",
    "_sidecar_segments",
    "_sidecar_transcript",
    "_strip_rolling",
    "_vad_failure",
    "_warmup_model",
    "asr_device",
    "fit_whisper_model",
    "get_transcript",
    "load_transcript_file",
    "log",
    "normalize_cues",
    "parse_srt",
    "to_segments",
    "tokenize",
    "transcribe",
    "transcript_model",
]
