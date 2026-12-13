"""Burned-in captions: word-highlighted sprites rendered once, cached compressed, blitted per frame."""

from __future__ import annotations

import bisect
import functools
import hashlib
import logging
import re
import string
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageColor, ImageDraw, ImageFont, features

from .audio import Timeline, is_filler
from .config import CaptionsCfg, Config
from .derive.constants import CAPTION_MAX_SECONDS, CAPTION_SAFE_BOTTOM, CAPTION_SAFE_TOP, DEFAULT_FILLERS
from .fonts import covers_all, covers_letters, dominant_script, find_font, find_shared_font, has_rtl
from .log import traced
from .media import F32
from .models import Span, Word
from .store import Cache

log = logging.getLogger("autoclip")
U8 = NDArray[np.uint8]
ENDERS = (".", "?", "!", "\u2026", "\u3002", "\uff01", "\uff1f", "\u061f", "\u0964", "\u0965")
CJK_CHAR = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0e7f\u3000-\u303f\uff00-\uffef]")
SIMPLE_SCRIPTS = {"LATIN", "CYRILLIC", "GREEK", "ARMENIAN", "GEORGIAN", "HANGUL"}  # shape correctly one word at a time
Y_CENTER = {"top": 0.14, "center": 0.5, "lower": 0.68, "bottom": 0.78}


@dataclass(slots=True)
class Chunk(Span):
    """One caption screen: its words and the joined text."""

    words: list[Word] = field(default_factory=list)


def _join_one(out: str, tok: str) -> str:
    """Append one token to an already-joined string (the fold step of ``join_tokens``)."""
    return tok if not out else out + ("" if CJK_CHAR.match(out[-1]) or CJK_CHAR.match(tok[0]) else " ") + tok


def join_tokens(tokens: Sequence[str]) -> str:
    """Join with spaces, except around CJK/Thai characters which are written without spaces."""
    out = ""
    for tok in tokens:
        out = _join_one(out, tok)
    return out


#: Shortest time a caption stays on screen; without it a one-word cue can flash for a few frames.
MIN_CHUNK_SECONDS = 0.8


def make_chunks(words: Sequence[Word], cfg: CaptionsCfg, width: int = 1080) -> list[Chunk]:
    """Group words into caption screens by length, duration, long pauses and punctuation."""
    from .derive.constants import caption_chars

    char_limit = caption_chars(width)
    chunks: list[Chunk] = []
    current: list[Word] = []
    # Incremental join cache: avoid recomputing join_tokens over the whole current list on every word.
    current_joined: str = ""

    def flush(next_start: float | None = None) -> None:
        nonlocal current_joined
        if not current:
            return
        text = current_joined
        end = max(current[-1].end, current[0].start + MIN_CHUNK_SECONDS)
        if next_start is not None and next_start > current[0].start:
            # The minimum on-screen time must never run into the next screen: the burn-in shows
            # the next sprite from its own start, so an overlapping cue would only desync the .srt.
            end = min(end, next_start)
        if chunks and not re.search(r"\w", text):  # punctuation only: glue onto the previous screen
            chunks[-1].text += text
            chunks[-1].end = max(chunks[-1].end, end)
        else:
            chunks.append(Chunk(current[0].start, end, text, list(current)))
        current.clear()
        current_joined = ""

    for index, w in enumerate(words):
        if current:
            # Extending the cached join by one token is the same string as re-joining the whole
            # chunk (join_tokens is a left fold), computed once instead of twice per word.
            candidate_joined = _join_one(current_joined, w.text)
            if len(candidate_joined) > char_limit or w.end - current[0].start > CAPTION_MAX_SECONDS or w.start - current[-1].end > 0.8:
                flush(w.start)
                current_joined = w.text
            else:
                current_joined = candidate_joined
        else:
            current_joined = w.text
        current.append(w)
        if w.text.endswith(ENDERS) or (re.search(r"[,;\uff0c\u3001\u060c]$", w.text) and len(current_joined) > 0.6 * char_limit):
            flush(words[index + 1].start if index + 1 < len(words) else None)
    flush()
    for a, b in pairwise(chunks):
        a.end = max(a.end, b.start)  # keep the screen until the next one appears: no flicker between cues
    return chunks


def can_highlight(text: str) -> bool:
    """Word-by-word colouring needs spaced, left-to-right text in a script that shapes correctly per word."""
    return " " in text.strip() and not has_rtl(text) and not CJK_CHAR.search(text) and dominant_script(text) in SIMPLE_SCRIPTS


def balanced_lines(widths: Sequence[float], space: float, avail: float) -> list[list[int]]:
    """Break words into the fewest lines that fit ``avail`` pixels, then even the lines out.

    Greedy wrapping leaves orphans ("... tells / you"); this keeps the greedy line count but picks the breaks
    that minimise the sum of squared slack, so subtitle lines get similar widths. An over-long word gets its own line.

    Returns:
        Word indices per line.
    """
    n = len(widths)

    # Prefix sums make span(i, j) O(1) instead of O(j-i), turning the O(n^3) DP into O(n^2).
    prefix: list[float] = [0.0] * (n + 1)
    for i in range(n):
        prefix[i + 1] = prefix[i] + widths[i]

    def span(i: int, j: int) -> float:
        return (prefix[j] - prefix[i]) + space * (j - i - 1)

    lines, used = 1, 0.0
    for w in widths:
        if used and used + space + w > avail:
            lines, used = lines + 1, w
        else:
            used += w + (space if used else 0)
    # best[k][j]: minimal cost of laying words 0..j-1 on k lines
    best = [[float("inf")] * (n + 1) for _ in range(lines + 1)]
    back = [[0] * (n + 1) for _ in range(lines + 1)]
    best[0][0] = 0.0
    for k in range(1, lines + 1):
        for j in range(1, n + 1):
            for i in range(k - 1, j):
                if span(i, j) <= avail or j - i == 1:
                    cost = best[k - 1][i] + (avail - span(i, j)) ** 2
                    if cost < best[k][j]:
                        best[k][j], back[k][j] = cost, i
    out: list[list[int]] = []
    j = n
    for k in range(lines, 0, -1):
        out.append(list(range(back[k][j], j)))
        j = back[k][j]
    return out[::-1]


@functools.lru_cache(maxsize=64)
def _load_font(path: Path | None, size: int, raqm: bool) -> Any:
    """A PIL font (the built-in Latin font when ``path`` is ``None``)."""
    if path is None:
        return ImageFont.load_default(size)
    return ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.RAQM if raqm else ImageFont.Layout.BASIC)


@functools.cache
def _warn_no_raqm(script: str) -> None:
    log.warning("Pillow lacks libraqm: %s captions may not shape correctly (see README: Windows/macOS)", script.title())


class Face:
    """A font plus the text-direction handling: Raqm when available, else pure-Python Arabic/Hebrew shaping."""

    def __init__(self, path: Path | None, size: int, text: str) -> None:
        raqm = bool(features.check("raqm"))
        rtl = has_rtl(text)
        script = dominant_script(text)
        if not raqm and script not in SIMPLE_SCRIPTS | {"ARABIC", "HEBREW", "CJK", "HIRAGANA", "KATAKANA"}:
            _warn_no_raqm(script)
        # Pillow's built-in default font (path is None) is always BASIC layout and rejects a text
        # direction, so Raqm may only be used for a real font file.
        usable_raqm = raqm and path is not None
        self.font = _load_font(path, size, usable_raqm)
        self.direction = "rtl" if rtl and usable_raqm else None
        self.reshape = rtl and not usable_raqm

    def prepare(self, s: str) -> str:
        """``s`` in the form the renderer needs (reshaped and reordered when Raqm is missing)."""
        return _reshape(s) if self.reshape else s

    def width(self, s: str) -> float:
        """Pixel width of ``s``."""
        return float(self.font.getlength(self.prepare(s), direction=self.direction))


@dataclass(frozen=True, slots=True)
class _Run:
    """One token drawn with its own font, already shaped into visual glyph order."""

    index: int  # original token index, so word highlighting survives bidi reordering
    shown: str
    font: Any
    width: float
    ascent: int


def _reshape(text: str) -> str:
    """Arabic/Hebrew text in visual glyph order (one shaper for both rendering paths)."""
    import arabic_reshaper
    from bidi.algorithm import get_display

    return str(get_display(arabic_reshaper.reshape(text)))


def _visual_order(tokens: Sequence[str], *, raqm: bool) -> list[int]:
    """Token indices in visual paint order; mirrors the whole-line bidi resolution used by :class:`Face`.

    Bidi is resolved once on unique one-character markers (Arabic vs Latin) rather than on the shaped
    tokens, so the per-token drawing order matches what a single whole-line ``text()`` call would paint.
    Ambiguity falls back to logical order; on RTL lines this is a known degradation for captions longer
    than the marker pools (rare: the caption width limit keeps well under 21 Arabic words per line).
    """
    if len(tokens) < 2 or not any(has_rtl(t) for t in tokens):
        return list(range(len(tokens)))
    arabic, latin = "ابتثجحخدذرزسشصضطظعغ", string.ascii_lowercase
    markers, ai, li = [], 0, 0
    for token in tokens:
        if has_rtl(token):
            if ai >= len(arabic):
                return list(range(len(tokens)))
            markers.append(arabic[ai])
            ai += 1
        else:
            if li >= len(latin):
                return list(range(len(tokens)))
            markers.append(latin[li])
            li += 1
    sep = next((c for c in ("|", "~", "#") if c not in "".join(tokens)), None)
    if sep is None:
        return list(range(len(tokens)))
    try:
        from bidi.algorithm import get_display

        # The single-font path forces direction="rtl" with libraqm; auto detection would paint
        # Latin-first mixed lines in the opposite order, so use the same base direction here.
        base = "R" if raqm else None
        parts = get_display(sep.join(markers), base_dir=base).split(sep)
        if len(parts) != len(tokens) or any(part not in markers for part in parts):
            return list(range(len(tokens)))
        return [markers.index(part) for part in parts]
    except Exception:  # a bidi failure must never cost the caption
        log.debug("bidi visual reordering failed; keeping logical order", exc_info=True)
        return list(range(len(tokens)))


def _new_canvas(w_px: int, h_px: int, size: int, style: CaptionsCfg) -> tuple[Any, dict[str, Any], dict[str, tuple[int, int, int]]]:
    """The transparent canvas and the pre-coloured stroke/text/active layers (gotcha 10)."""
    canvas = Image.new("RGBA", (w_px, h_px), (0, 0, 0, 0))
    if style.bg_opacity > 0:
        box = (*ImageColor.getrgb(style.bg_color)[:3], int(255 * style.bg_opacity))
        ImageDraw.Draw(canvas).rounded_rectangle([0, 0, w_px - 1, h_px - 1], radius=int(size * 0.3), fill=box)
    colors = {
        name: ImageColor.getrgb(color)[:3]
        for name, color in (("stroke", style.stroke_color), ("text", style.color), ("active", style.highlight_color))
    }
    layers = {name: Image.new("RGBA", (w_px, h_px), (*rgb, 0)) for name, rgb in colors.items()}
    return canvas, layers, colors


def _compose(canvas: Any, layers: dict[str, Any], highlight: bool, sw: int) -> U8:
    """Alpha-composite the used layers in stroke -> text -> active order."""
    for name, used in (("stroke", bool(sw)), ("text", True), ("active", highlight)):
        if used:
            canvas = Image.alpha_composite(canvas, layers[name])
    return np.array(canvas, dtype=np.uint8)


def _render_single(
    text: str, font: Path | None, size: int, style: CaptionsCfg, max_w: int, active: int | None, tokens: list[str], sep: str
) -> U8:
    """The original whole-line drawing: one font, one shaping pass, Raqm in charge of bidi."""
    face = Face(font, size, text)
    pad, sw = int(size * 0.28), style.stroke_width
    sep_w = face.width(sep) if sep else 0.0
    lines = balanced_lines([face.width(t) for t in tokens], sep_w, max(50, max_w - 2 * pad - 2 * sw))
    highlight = active is not None and can_highlight(text)
    line_w = [
        sum(face.width(tokens[k]) for k in ln) + sep_w * (len(ln) - 1) if highlight else face.width(sep.join(tokens[k] for k in ln))
        for ln in lines
    ]
    ascent, descent = face.font.getmetrics()
    line_h = ascent + descent + int(size * 0.12)
    w_px, h_px = int(max(line_w)) + 2 * (pad + sw), line_h * len(lines) + 2 * pad
    canvas, layers, colors = _new_canvas(w_px, h_px, size, style)

    def draw(layer: str, xy: tuple[float, float], s: str, stroke: int = 0) -> None:
        ink = (*colors[layer], 255)
        ImageDraw.Draw(layers[layer]).text(
            xy, face.prepare(s), font=face.font, fill=ink, stroke_width=stroke, stroke_fill=ink, direction=face.direction
        )

    for row, ln in enumerate(lines):
        x, y = (w_px - line_w[row]) / 2, pad + row * line_h
        if highlight:
            for k in ln:
                if sw:
                    draw("stroke", (x, y), tokens[k], sw)
                draw("active" if k == active else "text", (x, y), tokens[k])
                x += face.width(tokens[k]) + sep_w
        else:
            if sw:
                draw("stroke", (x, y), sep.join(tokens[k] for k in ln), sw)
            draw("text", (x, y), sep.join(tokens[k] for k in ln))
    return _compose(canvas, layers, highlight, sw)


def _render_runs(
    text: str, font: Path | None, size: int, style: CaptionsCfg, max_w: int, active: int | None, tokens: list[str], sep: str
) -> U8:
    """Fallback: one covering font per token, drawn in bidi visual order with a shared baseline."""
    pad, sw = int(size * 0.28), style.stroke_width
    if font is None:  # one lookup for the whole line, not one warning per token
        font = find_font(text)
    native_raqm = bool(features.check("raqm"))
    runs: list[_Run] = []
    for index in _visual_order(tokens, raqm=native_raqm):
        token = tokens[index]
        shown = _reshape(token) if has_rtl(token) else token
        # Check the glyphs actually drawn: reshaping produces presentation forms that a base-Arabic
        # font may not have. A covering font is chosen for the reshaped string when needed.
        path = font if font is not None and covers_all(font, shown) else find_font(shown)
        use_raqm = native_raqm and path is not None and not has_rtl(token)
        pil = _load_font(path, size, use_raqm)
        runs.append(_Run(index, shown, pil, float(pil.getlength(shown)), pil.getmetrics()[0]))
    sep_font = _load_font(font, size, native_raqm and font is not None)
    sep_w = float(sep_font.getlength(sep)) if sep else 0.0
    lines = balanced_lines([r.width for r in runs], sep_w, max(50, max_w - 2 * pad - 2 * sw))
    line_w = [sum(runs[k].width for k in ln) + sep_w * (len(ln) - 1) for ln in lines]
    ascent = max((r.ascent for r in runs), default=sep_font.getmetrics()[0])
    descent = max((r.font.getmetrics()[1] for r in runs), default=sep_font.getmetrics()[1])
    line_h = ascent + descent + int(size * 0.12)
    w_px, h_px = int(max(line_w, default=0)) + 2 * (pad + sw) + 2, line_h * len(lines) + 2 * pad
    canvas, layers, colors = _new_canvas(w_px, h_px, size, style)
    highlight = active is not None and can_highlight(text)

    def draw(layer: str, xy: tuple[float, float], run: _Run, stroke: int = 0) -> None:
        ink = (*colors[layer], 255)
        ImageDraw.Draw(layers[layer]).text(xy, run.shown, font=run.font, fill=ink, stroke_width=stroke, stroke_fill=ink)

    for row, ln in enumerate(lines):
        x, y = (w_px - line_w[row]) / 2, pad + row * line_h
        for pos in ln:
            run = runs[pos]
            baseline = y + ascent - run.ascent  # different fonts share one baseline
            if sw:
                draw("stroke", (x, baseline), run, sw)
            draw("active" if highlight and run.index == active else "text", (x, baseline), run)
            x += run.width + sep_w
    return _compose(canvas, layers, highlight, sw)


def render_text_image(text: str, font: Path | None, size: int, style: CaptionsCfg, max_w: int, active: int | None = None) -> U8:
    """Render ``text`` (any script, wrapped to ``max_w``) as an RGBA array with clean anti-aliased edges.

    A single font that covers every glyph keeps the original whole-line shaping and bidi path. Mixed-script
    text with no such font falls back to a covering font per token, drawn in the same visual order.

    Args:
        active: Index of the word to colour with ``style.highlight_color`` (``None`` = no highlight).
    """
    spaced = " " in text.strip()
    # Unspaced cursive text must be shaped as one run or Arabic letters stop joining.
    tokens, sep = (text.split(), " ") if spaced else (([text], "") if has_rtl(text) else (list(text), ""))
    # Every letter must be present: a 95% aggregate accepts a Latin-only font for a caption with one
    # Arabic word and paints that word as tofu. Punctuation/emoji are irrelevant (they are not LMN).
    if font is not None and covers_letters(font, text):
        return _render_single(text, font, size, style, max_w, active, tokens, sep)
    return _render_runs(text, font, size, style, max_w, active, tokens, sep)


@dataclass
class Sprite:
    """One caption image shown during ``[start, end)`` of the trimmed clip; ``render`` rebuilds it on a cache miss."""

    start: float
    end: float
    key: str
    render: Callable[[], U8]
    height: int = 0


class CaptionTrack:
    """A band-sized video track that blits the sprite for the current time.

    Instead of one full-size clip per caption (hundreds of arrays in RAM) the sprites live compressed in the
    :class:`Cache` and only the one on screen is decoded.
    """

    def __init__(self, cache: Cache, sprites: list[Sprite], width: int, band_h: int) -> None:
        self.cache, self.sprites = cache, sorted(sprites, key=lambda s: s.start)
        self.starts = [s.start for s in self.sprites]
        self.band = (band_h, width)
        self._blank = (np.zeros((*self.band, 3), np.uint8), np.zeros(self.band, np.float32))
        self._shown = -2  # index of the sprite currently composed (-1 = none)
        self._frame = self._blank

    def _compose(self, t: float) -> tuple[U8, F32]:
        k = bisect.bisect_right(self.starts, t) - 1
        k = k if k >= 0 and t < self.sprites[k].end else -1
        if k != self._shown:
            self._shown = k
            if k < 0:
                self._frame = self._blank
            else:
                art = self.cache.memoize_array(self.sprites[k].key, self.sprites[k].render)
                h, w = min(art.shape[0], self.band[0]), min(art.shape[1], self.band[1])
                y0, x0 = (self.band[0] - h) // 2, (self.band[1] - w) // 2
                rgb, alpha = np.zeros((*self.band, 3), np.uint8), np.zeros(self.band, np.float32)
                rgb[y0 : y0 + h, x0 : x0 + w], alpha[y0 : y0 + h, x0 : x0 + w] = art[:h, :w, :3], art[:h, :w, 3] / 255.0
                self._frame = (rgb, alpha)
        return self._frame

    def clip(self, duration: float) -> Any:
        """The MoviePy clip (RGB + alpha mask) for this track."""
        from moviepy import VideoClip

        mask = VideoClip(lambda t: self._compose(t)[1], is_mask=True, duration=duration)
        return VideoClip(lambda t: self._compose(t)[0], duration=duration).with_mask(mask)


def safe_top(centre: float, H: int, W: int, cfg: CaptionsCfg, band_h: int) -> int:
    """Top pixel of a ``band_h`` band centred at ``centre`` (fraction of H), kept inside the app-UI safe zone.

    A band too tall for the safe zone yields on the safe margin rather than being placed off-screen.
    """
    vertical = H > 1.2 * W
    low = (CAPTION_SAFE_TOP if vertical else 0.03) * H
    high = (1 - (CAPTION_SAFE_BOTTOM if vertical else 0.03)) * H - band_h
    return int(min(max(centre * H - band_h / 2, low), max(low, high), max(0, H - band_h)))


def sprite_key(*parts: object) -> str:
    """Stable cache key for a sprite's rendering parameters, including the chosen font path."""
    return "cap:" + hashlib.sha256(repr(parts).encode()).hexdigest()


def without_fillers(words: Sequence[Word], fillers: set[str]) -> list[Word]:
    """Drop filler words (they are cut from the audio) and close the gap each one leaves."""
    out: list[Word] = []
    skipped = False
    for w in words:
        if not w.pseudo and is_filler(w.text, fillers):
            skipped = True
            continue
        if skipped and out and 0 <= w.start - out[-1].end < 1.0:
            out[-1] = Word(out[-1].start, w.start, out[-1].text, out[-1].pseudo)
        skipped = False
        out.append(w)
    return out


@traced("build_captions")
def caption_screens(
    words: Sequence[Word],
    cfg: Config,
    size: tuple[int, int],
    fillers: frozenset[str] | set[str] | None = None,
) -> list[Chunk]:
    """The caption screens of a clip, without rendering anything."""
    if fillers is None:
        fillers = frozenset(DEFAULT_FILLERS)
    cleaned = without_fillers(words, {f.lower() for f in fillers})
    return make_chunks(cleaned, cfg.captions, size[0])


def _timed_screens(
    screens: Sequence[Chunk],
    tl: Timeline,
    cfg: Config,
) -> Iterator[tuple[Chunk, tuple[float, float], str]]:
    """Caption screens mapped onto the trimmed timeline: (chunk, span, display text) per kept screen.

    The single chunk→span→uppercase walk shared by the .srt sidecar (``caption_cues``) and the
    burn-in (``build_captions``), so the two can never drift apart.
    """
    for chunk in screens:
        span = tl.map_range(chunk.start, chunk.end)
        if span is None or span[1] - span[0] < 0.08:
            continue
        text = chunk.text.upper() if cfg.captions.uppercase else chunk.text
        yield chunk, span, text


def caption_cues(
    words: Sequence[Word],
    tl: Timeline,
    cfg: Config,
    size: tuple[int, int],
    fillers: frozenset[str] | set[str] | None = None,
) -> list[Span]:
    """SubRip cues on the trimmed timeline, whether or not the text is burned into the video."""
    screens = caption_screens(words, cfg, size, fillers)
    return [Span(round(span[0], 2), round(span[1], 2), text) for _chunk, span, text in _timed_screens(screens, tl, cfg)]


def build_captions(
    words: Sequence[Word],
    tl: Timeline,
    cfg: Config,
    cache: Cache,
    size: tuple[int, int],
    duration: float,
    fillers: frozenset[str] | set[str] | None = None,
    font: Path | None = None,
) -> tuple[Any | None, list[Span]]:
    """Render the caption sprites into the cache.

    Args:
        font: Font chosen once for the whole render; when omitted (or when it cannot draw a caption)
            the lookup falls back to that caption's own text.
    """
    W, H = size
    cc = cfg.captions
    font_size, max_w = int(min(W, H) / 15), int(W * 0.9)
    chunks = caption_screens(words, cfg, size, fillers)
    if font is None:
        font = find_shared_font([c.text.upper() if cc.uppercase else c.text for c in chunks])
    log.info("caption font: %s", font)
    sprites: list[Sprite] = []
    lines: list[Span] = []

    def add(start: float, end: float, text: str, active: int | None, chosen: Path | None) -> None:
        params = (text, chosen, font_size, cc, max_w, active)
        sprites.append(Sprite(start, end, sprite_key(*params), functools.partial(render_text_image, *params)))

    for chunk, span, text in _timed_screens(chunks, tl, cfg):
        chunk_font = font if font is not None and covers_letters(font, text) else find_font(text)
        lines.append(Span(round(span[0], 2), round(span[1], 2), text))
        added = 0
        if can_highlight(text) and len(text.split()) == len(chunk.words) and not any(w.pseudo for w in chunk.words):
            for k, w in enumerate(chunk.words):
                if tl.map_range(w.start, w.end) is None:
                    continue  # the word itself was cut out: a sprite now would highlight it over the next one
                nxt = chunk.words[k + 1].start if k + 1 < len(chunk.words) else chunk.end
                if (part := tl.map_range(w.start, max(nxt, w.start + 0.05))) and part[1] - part[0] >= 0.03:
                    add(part[0], part[1], text, k, chunk_font)
                    added += 1
            if added < len(chunk.words):
                # Some words have no sprite (cut out or too short): fill their gaps with the whole
                # screen. It starts before every word sprite, so the track keeps the word ones
                # while they are active. Never drop a cue the .srt keeps.
                add(span[0], span[1], text, None, chunk_font)
        else:
            # Unsupported script, no word times: one whole-screen sprite.
            add(span[0], span[1], text, None, chunk_font)
    if not sprites:
        return None, lines
    band_h = max(int(cache.memoize_array(s.key, s.render).shape[0]) for s in sprites)  # also warms the cache
    band_h += band_h % 2
    track = CaptionTrack(cache, sprites, W, band_h)
    top = safe_top(Y_CENTER[cc.position], H, W, cc, band_h)
    return track.clip(duration).with_position((0, top)), lines
