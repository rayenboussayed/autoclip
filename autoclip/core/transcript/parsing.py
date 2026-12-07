"""SRT/JSON parsing and downloaded-subtitle handling for the transcript pipeline."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ..cutmap import CutMap
from ..models import Segment, Word
from .constants import CJK, SRT_TIME

log = logging.getLogger("autoclip")


def _strip_rolling(text: str, previous: str) -> str:
    """Remove the previous screen's text when a rolling caption repeats it at the start of this cue."""
    prev, cur = previous.split(), text.split()
    if len(cur) > len(prev) and [_bare(w) for w in cur[: len(prev)]] == [_bare(w) for w in prev]:
        return " ".join(cur[len(prev) :])
    return text


def _bare(word: str) -> str:
    """A word without its surrounding punctuation, for rolling-caption comparisons."""
    return word.strip(".,;:!?\"'()[]{}<>-").casefold()


def normalize_cues(raw: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Clean subtitle cues: drop empties and duplicates, unroll repeated text and clamp overlaps.

    Automatic captions (``youtube``'s in particular) often emit, for every new line, a cue with the previous
    line still on screen and a second cue carrying only that previous line. Burned in as-is, the caption text
    jumps back and forth and every screen lives for a few milliseconds. This collapses that pattern into one
    cue per spoken line, sorted, with no empty, zero-length or overlapping cues.
    """
    cues = sorted((dict(item) for item in raw), key=lambda c: float(c["start"]))
    out: list[dict[str, Any]] = []
    for cue in cues:
        start, end = float(cue["start"]), float(cue["end"])
        text = " ".join(str(cue["text"]).split())
        if not text or end <= start:
            continue
        previous = out[-1] if out else None
        if previous is not None and start - float(previous["end"]) <= 0.35:
            if text == str(previous["text"]):
                previous["end"] = max(float(previous["end"]), end)
                continue
            text = _strip_rolling(text, str(previous["text"]))
        if previous is not None and start < float(previous["end"]):
            start = float(previous["end"])
            if end <= start:
                previous["end"] = max(float(previous["end"]), end)
                continue
        out.append({"start": start, "end": end, "text": text})
    return out


def parse_srt(text: str) -> list[dict[str, Any]]:
    """SubRip text -> ``[{"start", "end", "text"}]`` (normalized: no rolling duplicates or overlaps)."""
    out: list[dict[str, Any]] = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "").strip()):
        lines = block.split("\n")
        for idx, line in enumerate(lines):
            if m := SRT_TIME.match(line.strip()):
                g = [int(x.ljust(3, "0")) if k in (3, 7) else int(x) for k, x in enumerate(m.groups())]
                body = " ".join(s.strip() for s in lines[idx + 1 :] if s.strip())
                if body:
                    out.append(
                        {
                            "start": g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000,
                            "end": g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000,
                            "text": body,
                        }
                    )
                break
    return normalize_cues(out)


def tokenize(text: str) -> list[str]:
    """Display tokens: words for spaced scripts, single characters for CJK/Thai (their punctuation sticks)."""
    tokens: list[str] = []
    for raw in text.split():
        for piece in re.findall(rf"[{CJK}]|[^{CJK}\s]+", raw):
            if tokens and re.fullmatch(r"[\u3000-\u303f\uff00-\uffef]+", piece):
                tokens[-1] += piece
            else:
                tokens.append(piece)
    return tokens


def _map_segments(segments: list[Segment], cutmap: CutMap | None) -> list[Segment]:
    """Translate source-time segments and words to a playback timeline, retaining both times."""
    if cutmap is None:
        return segments
    mapped: list[Segment] = []
    for segment in segments:
        source_start = segment.source_start if segment.source_start is not None else segment.start
        source_end = segment.source_end if segment.source_end is not None else segment.end
        optimized_start, optimized_end = cutmap.source_span_to_optimized(source_start, source_end)
        words = []
        for word in segment.words:
            word_source_start = word.source_start if word.source_start is not None else word.start
            word_source_end = word.source_end if word.source_end is not None else word.end
            start, end = cutmap.source_span_to_optimized(word_source_start, word_source_end)
            if end > start:  # words entirely inside a removed span collapse to zero width and are dropped
                words.append(Word(start, end, word.text, word.pseudo, word_source_start, word_source_end))
        if optimized_end <= optimized_start or not segment.text.strip():
            continue
        mapped.append(Segment(optimized_start, optimized_end, segment.text, words, segment.pseudo, source_start, source_end))
    return mapped


def to_segments(raw: Iterable[Mapping[str, Any]]) -> list[Segment]:
    """Raw dicts -> time-ordered segments; segments without word times get proportional pseudo-words."""
    out: list[Segment] = []
    for item in raw:
        text = str(item["text"]).strip()
        if not text:
            continue
        start, end = float(item["start"]), max(float(item["end"]), float(item["start"]) + 0.05)
        words = [
            Word(
                float(w["start"]),
                float(w["end"]),
                str(w.get("word") or w["text"]).strip(),
                False,
                w.get("source_start"),
                w.get("source_end"),
            )
            for w in item.get("words") or []
        ]
        pseudo = not words
        if pseudo:
            tokens = tokenize(text)
            source_start = float(item.get("source_start", start) or start)
            source_end = float(item.get("source_end", end) or end)
            source_width = source_end - source_start
            playback_width = end - start
            chars = sum(map(len, tokens))
            total, t, source_pos = chars, start, source_start
            for tok in tokens:
                share = len(tok) / total
                width = playback_width * share
                source_width_token = source_width * share
                words.append(Word(t, t + width, tok, True, source_pos, source_pos + source_width_token))
                t += width
                source_pos += source_width_token
        out.append(Segment(start, end, text, words, pseudo, item.get("source_start"), item.get("source_end")))
    return sorted(out, key=lambda s: s.start)


def load_transcript_file(path: Path) -> list[Segment]:
    """An ``.srt`` or ``.json`` transcript (plain list, ``{"segments": [...]}`` or autoclip's cache format)."""
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        raw = data["segments"] if isinstance(data, dict) else data
        return to_segments(normalize_cues(raw))
    return to_segments(parse_srt(path.read_text(encoding="utf-8-sig")))


__all__ = [
    "_bare",
    "_map_segments",
    "_strip_rolling",
    "load_transcript_file",
    "log",
    "normalize_cues",
    "parse_srt",
    "to_segments",
    "tokenize",
]
