"""Fused STT pass: arms Whisper inside the assembly pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ..config import Config
from ..cutmap import CutMap
from ..denoise import SpeechEnhancer, default_models_dir
from ..derive.constants import CHUNK_MINUTES as _CHUNK_MINUTES
from .cache import _cache_key, _load_cached_transcript, _sidecar_transcript
from .whisper import WhisperSession

log = logging.getLogger("autoclip")


@dataclass(frozen=True, slots=True)
class FusedStt:
    """Arm the in-assembly Whisper pass only when the standalone pass would have run anyway.

    The cut map is only available after the speech scan, so the decision is a factory called by
    ``prepare_source`` once the kept intervals are known.
    """

    src: Path
    cfg: Config
    work: Path
    stem: str
    want: bool
    model_name: str
    subtitle: Path | None = None

    def plan(self, cut: CutMap) -> WhisperSession | None:
        """Return a ready session, or ``None`` when a cheaper transcript source wins."""
        if not self.want or self.subtitle is not None or _sidecar_transcript(self.src) is not None:
            return None
        key = _cache_key(self.src, self.model_name, cut, enhance=not self.cfg.skip.denoise)
        if _load_cached_transcript(self.work / f"{self.stem}.transcript.json", key):
            return None
        chunks = cut.chunked_pieces(_CHUNK_MINUTES * 60.0)
        session = WhisperSession(
            self.src,
            model_name_override=self.model_name,
            partial_path=self.work / f"{self.stem}.transcript.partial.jsonl",
            partial_meta=key,
            chunk_count=len(chunks),
        )
        if session.complete:
            session.close()  # nothing to do: get_transcript will replay the completed partial
            return None
        if not self.cfg.skip.denoise:
            session.enhancer = SpeechEnhancer(True, default_models_dir())
        return session


__all__ = ["FusedStt", "log"]
