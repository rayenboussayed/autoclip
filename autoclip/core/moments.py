"""Choosing the clips: candidate windows, vectorised style scoring, non-overlapping picks, optional LLM re-rank."""

from __future__ import annotations

import logging
import math
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .config import Config, KindCfg
from .cutmap import CutMap, MeasuredTimeline
from .derive.constants import (
    CLIP_PAD_END,
    CLIP_PAD_START,
    DEFAULT_FILLERS,
    LLM_TOP_K,
    PICK_DIVERSITY,
    PICK_DIVERSITY_DECAY,
    SCENE_SNAP_RADIUS_SECONDS,
)
from .derive.policy import load_lexicon
from .log import traced
from .media import F32, FRAME, snap_to_quiet
from .models import MediaInfo, Moment
from .store import Cache, Store, ends_sentence
from .styles import LEXICONS, STYLES

log = logging.getLogger("autoclip")
F64 = NDArray[np.float64]
Counter = Callable[[str], int]
Segs = list[tuple[float, float, str, bool]]


def _prefix(values: NDArray[Any]) -> NDArray[Any]:
    """Cumulative sums with a leading zero: ``prefix[k]`` is the sum of the first ``k`` values."""
    return np.concatenate((np.zeros(1, dtype=values.dtype), np.cumsum(values)))


CJK_CHARS = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0e7f\u3000-\u303f\uff00-\uffef]")
#: Compiled patterns reused by ``text_features`` (per-segment arrays).
_DIGITS_RE = re.compile(r"\d+")
_QUESTION_MARKS_RE = re.compile(r"[?\uff1f\u061f]")
_PUNCT_CHARS = "?!\uff1f\uff01\u061f\u00bf\u00a1"
#: Cap on candidate windows generated from a transcript, so a very long transcript cannot
#: explode into millions of pairs (each candidate is O(1) to score, but generation is O(n^2)).
TEXT_CANDIDATES_CAP = 1000
#: Openers that read as a continuation: a window starting there is not a self-contained thought.
_DANGLING_OPENERS = frozenset(
    {
        "and",
        "but",
        "or",
        "so",
        "because",
        "then",
        "which",
        "that",
        "this",
        "it",
        "however",
        "therefore",
        "also",
        "anyway",
        "meanwhile",
        "otherwise",
        "plus",
    }
)


def _opens_mid_thought(text: str) -> bool:
    """Whether ``text`` starts like a continuation ("and then...", "which means...") rather than a new thought."""
    tokens = text.lstrip().split(maxsplit=1)
    if not tokens:
        return False
    return tokens[0].strip(".,;:!?\"'()[]").lower() in _DANGLING_OPENERS


def count_units(text: str) -> int:
    """Speech-rate unit that works for every script: words for spaced scripts plus CJK/Thai characters."""
    return len(text.split()) + len(CJK_CHARS.findall(text))


def compile_lexicon(words: list[str]) -> Counter:
    """A fast phrase counter: spaced words match whole words, CJK/Thai entries match as substrings."""
    spaced = [re.escape(w) for w in sorted(words, key=len, reverse=True) if not CJK_CHARS.search(w)]
    unspaced = [re.escape(w) for w in words if CJK_CHARS.search(w)]
    parts = ([rf"(?<!\w)(?:{'|'.join(spaced)})(?!\w)"] if spaced else []) + unspaced
    if not parts:
        return lambda text: 0
    pattern = re.compile("|".join(parts), re.IGNORECASE)
    return lambda text: len(pattern.findall(text))


def build_lexicons(cfg: Config, lexicon: Mapping[str, Any] | None = None) -> tuple[dict[str, Counter], Counter | None]:
    """Per-feature counters (built-in + ``<config-dir>/lexicon.json``) and the optional ``clips.keywords`` counter."""
    words = {name: list(entries) for name, entries in LEXICONS.items()}
    if lexicon:
        for name, entries in lexicon.items():
            if name == "fillers":
                continue
            if isinstance(entries, list) and all(isinstance(w, str) for w in entries):
                words.setdefault(name, []).extend(entries)
    keywords = [k for k in cfg.clips.keywords if k]
    return {name: compile_lexicon(entries) for name, entries in words.items()}, compile_lexicon(keywords) if keywords else None


@dataclass
class Candidates:
    """Candidate windows as parallel arrays: segment index range plus start/end seconds (text stays in SQLite)."""

    i: NDArray[np.int64]
    j: NDArray[np.int64]
    start: F64
    end: F64

    def __len__(self) -> int:
        return len(self.start)


def _eligible(segs: Segs, i: int) -> bool:
    """Whether a window may start at segment ``i``: the previous segment ended a sentence."""
    return segs[i][0] >= 0 and (i == 0 or segs[i - 1][3])


def _ends(segs: Segs, i: int, kind: KindCfg, duration: float) -> Iterator[tuple[int, float]]:
    """Admissible window ends for a start at ``segs[i]``: ``(end index, end seconds)`` in order.

    A segment ending after the media duration is clamped to it instead of dropping the whole
    tail (a subtitle file may be longer than its video).
    """
    start = segs[i][0]
    previous_end = -1.0
    for j in range(i, len(segs)):
        raw_end = segs[j][1]
        end = min(raw_end, duration)
        length = end - start
        if length > kind.max_seconds:
            break
        if raw_end > duration:  # nothing after this segment can fit either: the clamped window is the last chance
            if length >= kind.min_seconds and segs[j][3] and end > previous_end:
                yield j, end
            break
        if length >= kind.min_seconds and segs[j][3] and end > previous_end:
            previous_end = end
            yield j, end


def _stratified_pairs(
    segs: Segs, kind: KindCfg, duration: float, counts: list[tuple[int, int]], cap: int
) -> list[tuple[int, int, float, float]]:
    """At most ``cap`` pairs, spread evenly over the video's time buckets.

    Each non-empty time bucket gets an equal quota (the buckets are equal-width slices of the
    video), filled with evenly spaced ranks of that bucket's pair stream. Unlike the old
    halving, early parts of the video lose no more than late ones.
    """
    bucket_count = min(cap, len(counts))
    buckets: dict[int, list[int]] = {}
    for position, (i, _n) in enumerate(counts):
        bucket = min(int(segs[i][0] / max(duration, 1e-9) * bucket_count), bucket_count - 1)
        buckets.setdefault(bucket, []).append(position)
    weights = {b: sum(counts[p][1] for p in members) for b, members in buckets.items()}
    base, extra = divmod(cap, len(buckets))
    quota = {b: base + (1 if position < extra else 0) for position, b in enumerate(buckets)}
    # A bucket with fewer pairs than its quota strands slots: hand them to buckets that still
    # have room, most under-served first, until the cap is used (or every pair is kept).
    while (left := cap - sum(min(quota[b], weights[b]) for b in buckets)) > 0:
        order = sorted((b for b in buckets if weights[b] > quota[b]), key=lambda b: (quota[b] / weights[b], -weights[b], b))
        for b in order[:left]:
            quota[b] += 1
    selected: list[tuple[int, int, float, float]] = []
    for b, members in buckets.items():
        bucket_total = sum(counts[p][1] for p in members)
        q = min(quota[b], bucket_total)
        cumulative, acc = [], 0
        for p in members:
            acc += counts[p][1]
            cumulative.append(acc)
        materialized: dict[int, list[tuple[int, float]]] = {}
        for r in range(q):
            rank = bucket_total // 2 if q == 1 else round(r * (bucket_total - 1) / (q - 1))
            k = bisect_right(cumulative, rank)
            i, _n = counts[members[k]]
            ends = materialized.setdefault(i, list(_ends(segs, i, kind, duration)))
            local = rank - (cumulative[k - 1] if k else 0)
            selected.append((i, ends[local][0], segs[i][0], ends[local][1]))
    return sorted(selected)


def text_candidates(segs: Segs, kind: KindCfg, duration: float) -> Candidates:
    """Every run of consecutive segments that starts and ends on a sentence boundary and fits the length range.

    Up to :data:`TEXT_CANDIDATES_CAP` pairs this is exactly every such run. Above it, the pairs are
    thinned by a time-stratified sample (every part of the video keeps its share), never by recency.
    """
    counts = [(i, n) for i in range(len(segs)) if _eligible(segs, i) for n in (sum(1 for _ in _ends(segs, i, kind, duration)),) if n]
    total = sum(n for _, n in counts)
    if total > TEXT_CANDIDATES_CAP:
        pairs = _stratified_pairs(segs, kind, duration, counts, TEXT_CANDIDATES_CAP)
        log.warning("text_candidates: %d windows exceed the cap, keeping %d evenly spread over the whole video", total, len(pairs))
    else:
        pairs = [(i, j, segs[i][0], end) for i, _n in counts for j, end in _ends(segs, i, kind, duration)]
    if not pairs:
        return Candidates(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), np.zeros(0))
    firsts, lasts, starts, ends = zip(*pairs, strict=True)
    return Candidates(np.array(firsts, np.int64), np.array(lasts, np.int64), np.array(starts), np.array(ends))


def audio_candidates(total: float, kind: KindCfg) -> Candidates:
    """Fixed-length windows every 2 s (the shortest and the longest length) for videos without a usable transcript."""
    spans = []
    for length in sorted({kind.min_seconds, kind.max_seconds}):
        t = 0.0
        while t + length <= total + 0.01:
            stop = min(t + length, total)
            if stop - t >= kind.min_seconds - 1e-9:  # the +0.01 tolerance must not ship a too-short window
                spans.append((t, stop))
            t += 2.0
    start, end = (np.array(c, dtype=np.float64) for c in zip(*spans, strict=True)) if spans else (np.zeros(0),) * 2
    none = np.full(len(spans), -1, dtype=np.int64)
    return Candidates(none, none, start, end)


def zscore(v: F64) -> F64:
    """Standardise to zero mean and unit variance (zeros for a constant feature), winsorised at ±3.

    Without the clip one rare lexicon hit or one loud outlier dominates every other feature:
    a binary feature with a 1% hit rate sits at z≈10 after plain standardisation, which no
    weighted sum should see. The clip bounds each feature's tail while keeping its shape.
    """
    sd = v.std()
    return np.clip((v - v.mean()) / sd, -3.0, 3.0) if sd > 1e-9 else np.zeros_like(v)


def text_features(cands: Candidates, segs: Segs, lex: dict[str, Counter], kwfn: Counter | None) -> dict[str, F64]:
    """Per-candidate text features from prefix sums over per-segment counts (O(1) per candidate)."""
    names = sorted(lex)
    counts = np.zeros((len(segs), 3 + len(names) + (kwfn is not None)))
    question = np.zeros(len(segs), dtype=bool)
    closed = np.zeros(len(segs), dtype=bool)
    opens = np.zeros(len(segs), dtype=bool)
    for row, (_s, _e, text, _b) in enumerate(segs):
        counts[row, :3] = (count_units(text), sum(text.count(c) for c in _PUNCT_CHARS), len(_DIGITS_RE.findall(text)))
        counts[row, 3 : 3 + len(names)] = [lex[n](text) for n in names]
        if kwfn:
            counts[row, -1] = kwfn(text)
        question[row] = bool(_QUESTION_MARKS_RE.search(text))
        closed[row] = ends_sentence(text)
        opens[row] = _opens_mid_thought(text)
    # The hook's per-segment signals are read back from the counts already computed
    # (the digit column, and the emphasis lexicon column) instead of rescanning each text.
    digit = counts[:, 2] > 0
    emphasis = counts[:, 3 + names.index("emphasis")].astype(np.int64) if "emphasis" in names else np.zeros(len(segs), dtype=np.int64)
    prefix = np.vstack([np.zeros((1, counts.shape[1])), np.cumsum(counts, axis=0)])
    sums = prefix[cands.j + 1] - prefix[cands.i]
    dur = np.maximum(cands.end - cands.start, 1.0)
    feats = {"rate": sums[:, 0] / dur, "punct": sums[:, 1] / dur * 10, "digits": sums[:, 2] / dur * 30}
    feats.update({name: sums[:, 3 + k] / dur * 30 for k, name in enumerate(names)})
    if kwfn:
        feats["kw"] = sums[:, -1] / dur * 30
    # Completeness: a window opening mid-thought or closing without terminal punctuation reads
    # as an arbitrary slice even when its arousal features are high.
    feats["weak_close"] = (~closed[cands.j]).astype(np.float64)
    feats["dangling_open"] = opens[cands.i].astype(np.float64)
    if len(cands) == 0:  # nothing to reduce over, and prefix indexing needs a valid range
        return {**feats, "hook": np.zeros(0, dtype=np.float64)}
    starts = np.array([s[0] for s in segs], dtype=np.float64)
    # Vectorised hook: range reductions over per-segment boolean/int arrays (no Python loop over candidates).
    upper = np.searchsorted(starts, np.asarray(cands.start, dtype=np.float64) + 5.0)
    lo = np.asarray(cands.i, dtype=np.int64)
    hi = np.minimum(np.asarray(cands.j, dtype=np.int64) + 1, upper)
    hi = np.maximum(hi, lo)
    q_prefix = _prefix(question.astype(np.int64))
    e_prefix = _prefix(emphasis)
    d_prefix = _prefix(digit.astype(np.int64))
    q_range = q_prefix[hi] - q_prefix[lo]
    e_range = e_prefix[hi] - e_prefix[lo]
    d_range = d_prefix[hi] - d_prefix[lo]
    hook = (q_range > 0).astype(np.float64) + 0.5 * np.minimum(2, e_range).astype(np.float64) + 0.5 * (d_range > 0).astype(np.float64)
    return {**feats, "hook": hook}


def audio_features(cands: Candidates, db: F32) -> dict[str, F64]:
    """Per-candidate audio features from prefix sums of the 0.5 s energy track: loudness, variety, share of pauses."""
    d = db.astype(np.float64)
    c1, c2, c3 = (_prefix(v) for v in (d, d**2, (d < np.percentile(d, 10) + 6).astype(np.float64)))
    a = np.minimum((cands.start / FRAME).astype(np.int64), len(d) - 1)
    b = np.minimum(np.maximum((cands.end / FRAME).astype(np.int64), a + 1), len(d))
    n = (b - a).astype(np.float64)
    mean = (c1[b] - c1[a]) / n
    return {"energy": mean, "variety": np.sqrt(np.maximum((c2[b] - c2[a]) / n - mean**2, 0.0)), "pause": (c3[b] - c3[a]) / n}


def scene_score(feats: dict[str, F64], scene: str, keywords: bool, zfeats: dict[str, F64] | None = None) -> F64:
    """Weighted sum of the z-scored features that define ``scene`` (plus the keyword boost when keywords are set).

    ``zfeats`` (precomputed z-scores) avoids re-standardising the same feature arrays for every scene.
    When fewer than two weighted features exist (audio-only selection), a signed energy preference is
    blended in: otherwise a text-defined scene scores every window equally and picks the first one.
    """
    if zfeats is None:
        zfeats = {f: zscore(feats[f]) for f in feats}
    weights = {**STYLES[scene], **({"kw": 1.5} if keywords else {})}
    used = {f: w for f, w in weights.items() if f in zfeats}
    if len(used) < 2 and "energy" in zfeats:
        sign = math.copysign(1.0, weights.get("energy", 1.0))
        used = {"variety": 0.3, "pause": -0.3, **used, "energy": used.get("energy", 0.0) + sign}
    return sum((w * zfeats[f] for f, w in used.items() if f in zfeats), np.zeros(len(feats["energy"])))


def pick(
    cands: Candidates,
    scores: F64,
    count: int,
    taken: list[tuple[float, float]],
    gap: float = 1.0,
    reserved: Sequence[tuple[float, float]] = (),
    diversity: float = 0.0,
) -> list[int]:
    """Indices of the best candidates that overlap neither each other nor ``taken`` windows (``gap`` seconds apart).

    ``reserved`` spans are excluded without the extra gap: they are already-rendered clips, which
    only need to stay disjoint, while ``taken`` keeps the selection's own separation convention.
    ``diversity`` softens the score of windows overlapping an already chosen one (by the overlap
    fraction), so the picks do not all tile the same hot block.
    """
    alive = np.ones(len(cands), dtype=bool)

    def exclude(start: float, end: float, margin: float) -> None:
        alive[(cands.end + margin > start) & (cands.start < end + margin)] = False

    for start, end in taken:
        exclude(start, end, gap)
    for start, end in reserved:
        exclude(start, end, 0.0)
    chosen: list[int] = []
    penalty = np.zeros(len(cands))
    while len(chosen) < count and alive.any():
        best = int(np.argmax(np.where(alive, scores - penalty, -np.inf)))
        chosen.append(best)
        start, end = float(cands.start[best]), float(cands.end[best])
        exclude(start, end, gap)
        if diversity:
            # Hard exclusion already removed every overlapping window, so the soft term must be
            # a proximity decay: adjacent picks describe the same stretch of the video.
            mid = (cands.start + cands.end) / 2
            penalty += diversity * np.exp(-np.abs(mid - (start + end) / 2) / PICK_DIVERSITY_DECAY)
    return chosen


@traced("llm_rerank")
def llm_rerank(top: list[Moment], cfg: Config, scene: str) -> dict[int, tuple[float, str]]:
    """Ask the local Ollama server for a 0-10 fit score and a title for each candidate."""
    from . import ai

    return ai.llm_rerank(top, cfg, scene)


def make_title(text: str, fillers: frozenset[str] | set[str] | None = None) -> str:
    """First sentence of ``text`` with filler sounds removed, at most 70 characters."""
    if fillers:
        lowered = sorted({f.lower() for f in fillers})
        pattern = r"(?<!\w)(?:" + "|".join(map(re.escape, lowered)) + r")(?!\w)[,.]?\s*"
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    sentences = re.split(r"(?<=[.?!])\s+|(?<=[\u3002\uff01\uff1f\u061f])", " ".join(text.split()))
    # a model that speaks in short sentences ("Omit... T... Break...") would give a useless title
    first = next((s for s in sentences if len(s.split()) >= 3), sentences[0])
    return first[:70].rstrip() + ("\u2026" if len(first) > 70 else "")


def _rerank(top: list[Moment], count: int, cfg: Config, scene: str) -> list[Moment]:
    """Blend the heuristic score with the LLM score; on any failure keep the heuristic order."""
    from . import ai

    if not top:  # nothing to ask about: never report a missing LLM reply
        return []
    try:
        ratings = llm_rerank(top, cfg, scene)
    except Exception as e:
        log.warning("LLM re-rank failed (%s: %s); using the heuristic ranking", type(e).__name__, e)
        return top[:count]
    if not ratings:
        log.warning("LLM returned no usable rating for '%s'; keeping the heuristic ranking", scene)
        return top[:count]
    if len(ratings) < len(top):
        # An omitted candidate is not a candidate rated 5: keep its heuristic contribution only,
        # and never persist a made-up llm_score for it.
        log.warning("LLM rated %d of %d '%s' candidates; the rest keep their heuristic rank", len(ratings), len(top), scene)
    z = zscore(np.array([m.score for m in top], dtype=np.float64))
    for k, m in enumerate(top):
        rating = ratings.get(k)
        if rating is None:
            m.score = float(0.4 * z[k])
            continue
        m.llm_score, m.title = rating
        m.score = float(0.4 * z[k] + 0.6 * (m.llm_score - 5.0) / 2.0)
    log.info("  LLM re-ranked %d '%s' candidates with '%s'", len(ratings), scene, ai.llm_model(cfg.llm.base_url, cfg.llm.model) or "?")
    return sorted(top, key=lambda m: m.score or 0.0, reverse=True)[:count]


def _snap_edge(cuts: Sequence[float], edge: float, radius: float, *, start: bool, bound: float) -> float:
    """Move ``edge`` outward to the nearest shot boundary within ``radius``, never past ``bound``.

    A start edge only ever moves earlier and an end edge only later, so snapping can never cut
    spoken words (the old nearest-cut rule could move a start later or an end earlier by up to
    ``radius``). ``bound`` is the neighbouring sentence edge (plus the ordinary padding) or the
    media edge, so an outward snap cannot swallow the previous/next sentence either.
    """
    index = bisect_right(cuts, edge) - 1 if start else bisect_left(cuts, edge)
    if index < 0 or index >= len(cuts):
        return edge
    cut = cuts[index]
    if abs(cut - edge) > radius:
        return edge
    # The bound must never pull the edge inward: overlapping transcript segments can put the
    # neighbouring sentence edge on the wrong side, and a start moving later cuts speech.
    return min(edge, max(cut, bound)) if start else max(edge, min(cut, bound))


def _overlaps(start: float, end: float, others: Sequence[tuple[float, float]]) -> bool:
    return any(start < other_end and other_start < end for other_start, other_end in others)


def _fits(start: float, end: float, kcfg: KindCfg, reserved: Sequence[tuple[float, float]]) -> bool:
    """Whether a rendered span honours the kind's length contract and overlaps no reserved span."""
    return kcfg.min_seconds <= end - start <= kcfg.max_seconds and not _overlaps(start, end, reserved)


@traced("select_moments")
def select_moments(
    src: Path,
    info: MediaInfo,
    store: Store,
    cache: Cache,
    cfg: Config,
    kind: str,
    db: F32,
    have_text: bool,
    config_dir: Path | None = None,
    cutmap: CutMap | None = None,
    timeline: MeasuredTimeline | None = None,
    shots: Sequence[float] = (),
) -> list[Moment]:
    """The best moments of ``src`` for every requested scene type, as ``kind`` ("short" or "long") clips.

    Candidates and their features are computed once; each scene type then scores them with its own weights and
    picks its best non-overlapping windows. A moment picked for one scene type is never reused for another.
    """
    cc, kcfg = cfg.clips, cfg.clips.kind(kind)
    cutmap = cutmap or CutMap.identity(info.duration)
    timeline = timeline or MeasuredTimeline.from_cutmap(cutmap)
    shots = sorted(set(shots))
    segs = store.light_segments() if have_text else []
    cands = text_candidates(segs, kcfg, info.duration)
    text_mode = len(cands) > 0
    if segs and len(cands) < kcfg.count:
        # Not enough sentence-aligned windows to honour the request (sparse or missing
        # punctuation): retry with every segment end as a boundary before falling back to audio.
        log.warning(
            "only %d sentence-aligned %s candidates for %d clips; retrying with every segment end as a boundary",
            len(cands),
            kind,
            kcfg.count,
        )
        segs = [(start, end, text, True) for start, end, text, _boundary in segs]
        cands = text_candidates(segs, kcfg, info.duration)
        text_mode = len(cands) > 0
    if not text_mode:
        if segs:
            log.warning("still no %s candidates in the transcript; falling back to audio-only selection", kind)
        cands = audio_candidates(info.duration, kcfg)
    if not len(cands):
        return []
    log.info("%s: %d candidate windows, scenes: %s", kind, len(cands), ", ".join(cc.scene_list()))
    lex, kwfn = build_lexicons(cfg, load_lexicon(config_dir))
    feats = audio_features(cands, db) | (text_features(cands, segs, lex, kwfn) if text_mode else {})
    # Prefer windows near the geometric middle of the requested range: per-second densities
    # otherwise make the shortest legal window look best on every text feature at once.
    mid = math.sqrt(kcfg.min_seconds * kcfg.max_seconds)
    feats["length"] = -np.abs(np.log(np.maximum(cands.end - cands.start, 1e-6) / mid))
    # Standardise each feature once; scene_score reuses these instead of recomputing per scene.
    zfeats = {f: zscore(feats[f]) for f in feats}
    from . import ai

    use_llm = not cfg.skip.llm and ai.llm_available(cfg.llm.base_url, cfg.llm.model)
    moments: list[Moment] = []
    taken: list[tuple[float, float]] = []
    finals: list[tuple[float, float]] = []
    for scene in cc.scene_list():
        if sum(1 for f in STYLES[scene] if f in zfeats) < 2:
            log.warning("scene '%s': fewer than two of its features are available; using the audio fallback", scene)
        scores = scene_score(feats, scene, kwfn is not None, zfeats)
        # Seed the exclusion with the rendered spans too: a padded/snapped clip reserves more
        # than its candidate window, and the next scene must not be picked inside it.
        picks = pick(
            cands,
            scores,
            max(kcfg.count, LLM_TOP_K) if use_llm and text_mode else kcfg.count,
            taken,
            reserved=finals,
            diversity=PICK_DIVERSITY,
        )
        found = [
            Moment(float(cands.start[k]), float(cands.end[k]), store.segment_text(int(cands.i[k]), int(cands.j[k])) if text_mode else "",
                   score=float(scores[k]), scene=scene, i=int(cands.i[k]), j=int(cands.j[k]))
            for k in picks
        ]  # fmt: skip
        if use_llm and text_mode:
            found = _rerank(found, kcfg.count, cfg, scene)
            for m in found:
                m.caption = m.caption or ai.generate_caption(cfg, m.text)
        elif not use_llm and text_mode and kind == "long":
            for m in found:
                m.title = make_title(m.text, set(DEFAULT_FILLERS))
        ordered = sorted(found, key=lambda m: m.score or 0.0, reverse=True)
        for position, m in enumerate(ordered):
            original_span = (m.start, m.end)
            # Everything already reserved: earlier scenes' picks (their originals and rendered
            # spans) plus the originals of this scene's not-yet-finalized picks. Without the
            # rendered spans a padded/snapped clip could grow into the next one.
            reserved = [*taken, *finals, *((x.start, x.end) for x in ordered[position + 1 :])]
            if text_mode:
                s, e = max(0.0, m.start - CLIP_PAD_START), min(info.duration, m.end + CLIP_PAD_END)
                lo = max(0.0, segs[m.i - 1][1] - CLIP_PAD_START) if m.i > 0 else 0.0
                hi = min(info.duration, segs[m.j + 1][0] + CLIP_PAD_END) if m.j + 1 < len(segs) else info.duration
            else:
                s, e = snap_to_quiet(db, m.start, 2.0, info.duration), snap_to_quiet(db, m.end, 2.0, info.duration)
                lo, hi = 0.0, info.duration
            if not _fits(s, e, kcfg, reserved):
                # Padding or the quiet snap broke the length contract: fall back to the exact candidate.
                s, e = m.start, m.end
            # Accept each snapped edge on its own: one edge that breaks the contract must not
            # throw away the other edge's good snap (the whole-window revert used to do that).
            snapped_start = _snap_edge(shots, s, SCENE_SNAP_RADIUS_SECONDS, start=True, bound=lo)
            if snapped_start != s and _fits(snapped_start, e, kcfg, reserved):
                s = snapped_start
            snapped_end = _snap_edge(shots, e, SCENE_SNAP_RADIUS_SECONDS, start=False, bound=hi)
            if snapped_end != e and _fits(s, snapped_end, kcfg, reserved):
                e = snapped_end
            m.start, m.end = s, e
            finals.append((s, e))
            taken.append(original_span)
            if kind == "long":
                # Long clips carry a readable overlay; short clips keep a title only when the LLM wrote one.
                m.title = m.title or make_title(m.text, frozenset(DEFAULT_FILLERS))
            m.source_start = timeline.to_source(m.start)
            m.source_end = timeline.to_source(m.end, at_end=True)
            moments.append(m)
    return moments
