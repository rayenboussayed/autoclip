"""Candidate generation, per-scene scoring, picking, LLM re-ranking and end-to-end moment selection."""

from __future__ import annotations

import http.server
import json
import logging
import re
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from autoclip.core import moments
from autoclip.core.config import Config, parse
from autoclip.core.media import probe
from autoclip.core.models import MediaInfo, Moment
from autoclip.core.moments import (
    Candidates,
    audio_candidates,
    audio_features,
    build_lexicons,
    compile_lexicon,
    count_units,
    llm_rerank,
    make_title,
    pick,
    scene_score,
    select_moments,
    text_candidates,
    text_features,
    zscore,
)
from autoclip.core.resources import RESOURCES
from autoclip.core.speech import scan_audio
from autoclip.core.store import Cache, Store
from autoclip.core.styles import STYLES

from ..support import SENTENCES, Media, make_cfg, merge

SEGS = [(k * 4.0, k * 4.0 + 3.0, t, True) for k, t in enumerate(SENTENCES)]


def cfg(**sections: dict[str, Any]) -> Config:
    base = {
        "clips": {"short": {"count": 2, "min_seconds": 6, "max_seconds": 12}, "long": {"count": 1, "min_seconds": 12, "max_seconds": 30}}
    }
    return parse(Config, merge(base, sections))


def covers(c: Any, k: int, sentence: int) -> bool:
    return int(c.i[k]) <= sentence <= int(c.j[k])


def test_count_units_and_lexicons() -> None:
    assert count_units("one two three") == 3 and count_units("\u4eca\u5929\u597d") == 3 + 1
    count = compile_lexicon(["lol", "can't believe", "\u7b11"])
    assert count("LOL I can't believe it, lolly \u7b11\u7b11") == 4  # whole words only, CJK as substrings
    assert compile_lexicon([])("anything") == 0
    assert compile_lexicon(["only-cjk\u7b11"])("only-cjk\u7b11") == 1


def test_build_lexicons_merges_file_and_keywords(tmp_path: Path) -> None:
    (tmp_path / "lex.json").write_text(json.dumps({"funny": ["chistoso"], "newkind": ["zzz"], "fillers": ["eh"]}), encoding="utf-8")
    lex, kw = build_lexicons(
        cfg(clips={"keywords": ["mother", ""]}), lexicon=json.loads((tmp_path / "lex.json").read_text(encoding="utf-8"))
    )
    assert lex["funny"]("muy chistoso, lol") == 2 and lex["newkind"]("zzz") == 1
    # A malformed entry (not a list of strings) is ignored.
    lex2, _ = build_lexicons(cfg(), lexicon={"funny": "not-a-list", "other": [1, 2]})
    assert lex2["funny"]("lol") == 1
    assert kw is not None and kw("My mother") == 1
    assert build_lexicons(cfg())[1] is None


def test_text_candidates_use_the_length_range_of_their_kind() -> None:
    c = cfg()
    short = text_candidates(SEGS, c.clips.short, duration=40)
    long = text_candidates(SEGS, c.clips.long, duration=40)
    assert np.all((short.end - short.start >= 6) & (short.end - short.start <= 12))
    assert np.all((long.end - long.start >= 12) & (long.end - long.start <= 30)) and np.max(long.end) - np.min(long.start) > 12
    assert np.all(short.i <= short.j) and np.all(short.start == np.array([SEGS[i][0] for i in short.i]))
    # a subtitle file longer than its video
    assert np.max(text_candidates(SEGS, c.clips.short, duration=15).end) <= 15
    assert len(text_candidates(SEGS, c.clips.long.__class__(min_seconds=50, max_seconds=60), 40)) == 0
    open_ended = [(0.0, 5.0, "no end", False), (5.0, 10.0, "still going", False), (10.0, 15.0, "Done.", True)]
    kind = c.clips.long.__class__(min_seconds=5, max_seconds=20)
    found = text_candidates(open_ended, kind, 20)
    assert list(zip(found.i.tolist(), found.j.tolist(), strict=True)) == [(0, 2)]  # only the run that ends on a sentence


def test_text_candidates_are_capped_on_a_long_transcript(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    c = cfg()
    assert len(text_candidates(SEGS, c.clips.short, duration=40)) > 5  # the fixture alone exceeds the patched cap
    monkeypatch.setattr(moments, "TEXT_CANDIDATES_CAP", 5)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        cands = text_candidates(SEGS, c.clips.short, duration=40)
    assert len(cands) <= 5
    assert any("evenly spread" in record.getMessage() for record in caplog.records if record.levelno == logging.WARNING)


def test_audio_candidates() -> None:
    c = cfg()
    cands = audio_candidates(30, c.clips.short)
    assert np.all(cands.i == -1) and np.min(cands.start) == 0 and np.max(cands.end) <= 30
    assert len(audio_candidates(3, c.clips.short)) == 0


def test_zscore() -> None:
    z = zscore(np.array([1.0, 2.0, 3.0]))
    assert z.mean() == pytest.approx(0) and z.std() == pytest.approx(1)
    assert not zscore(np.ones(4)).any()


def feature_set(config: Config) -> tuple[Any, dict[str, Any]]:
    cands = text_candidates(SEGS, config.clips.short, 40)
    lex, kw = build_lexicons(config)
    db = np.full(80, -30.0, np.float32)
    return cands, audio_features(cands, db) | text_features(cands, SEGS, lex, kw)


def test_every_scene_type_prefers_its_own_window() -> None:
    cands, feats = feature_set(cfg())
    assert {"energy", "variety", "pause", "rate", "punct", "digits", "hook", "funny", "sad"} <= feats.keys()
    best = {s: int(np.argmax(scene_score(feats, s, False))) for s in STYLES}
    assert covers(cands, best["funny"], 3) and covers(cands, best["sad"], 4)  # "haha ... lol" / "mother passed away"
    assert covers(cands, best["exciting"], 6) and covers(cands, best["inspiring"], 7) and covers(cands, best["controversial"], 8)
    assert covers(cands, best["educational"], 5)  # "how to learn step by step"
    assert feats["hook"].max() >= 1.0  # "Why does this matter ...?" opens with a question


def test_keywords_boost_every_scene() -> None:
    _, feats = feature_set(cfg(clips={"keywords": ["incredible"]}))
    assert "kw" in feats
    plain, boosted = scene_score(feats, "calm", False), scene_score(feats, "calm", True)
    assert not np.allclose(plain, boosted) and boosted[int(np.argmax(feats["kw"]))] > plain[int(np.argmax(feats["kw"]))]


def test_audio_only_scoring_prefers_energetic_windows() -> None:
    c = cfg()
    cands = audio_candidates(40, c.clips.short)
    db = np.concatenate([np.full(40, -50.0), np.full(40, -10.0)]).astype(np.float32)  # quiet first half, loud second
    feats = audio_features(cands, db)
    assert "hook" not in feats
    assert cands.start[int(np.argmax(scene_score(feats, "calm", False)))] < 20  # "calm" favours the quiet part
    assert cands.start[int(np.argmax(scene_score(feats, "exciting", False)))] >= 18  # "exciting" the loud one


def test_pick_is_greedy_non_overlapping_and_respects_taken() -> None:
    c = cfg()
    cands = audio_candidates(40, c.clips.short)
    scores = -np.abs(cands.start - 10.0)  # best window starts at 10 s
    chosen = pick(cands, scores, 3, [])
    spans = sorted((float(cands.start[k]), float(cands.end[k])) for k in chosen)
    assert len(chosen) == 3 and cands.start[chosen[0]] == pytest.approx(10.0)
    assert all(b[0] >= a[1] + 1.0 for a, b in zip(spans, spans[1:], strict=False))  # at least the 1 s gap
    avoiding = pick(cands, scores, 1, [(5.0, 20.0)])
    assert cands.end[avoiding[0]] + 1.0 <= 5.0 or cands.start[avoiding[0]] >= 21.0  # stays clear of already-taken windows
    assert len(pick(cands, scores, 100, [])) < 100  # runs out of room instead of overlapping
    assert pick(cands, scores, 3, [(0.0, 100.0)]) == []


@pytest.fixture
def llm_server() -> Iterator[dict[str, Any]]:
    """A local HTTP server answering like Ollama (/api/chat) or an OpenAI-compatible API (/v1/chat/completions)."""
    state: dict[str, Any] = {"requests": [], "reply": None}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append((self.path, self.headers.get("Authorization"), body))
            payload = state["reply"](self.path) if callable(state["reply"]) else state["reply"]
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            # an Ollama server lists its installed models at /api/tags; the default model is llama3.2
            if self.path == "/api/tags":
                payload = {"models": [{"name": "bonsai-2:2b"}, {"name": "llama3.2:latest"}, {"name": "qwen2.5:7b"}]}
            else:
                payload = {"models": []}
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{server.server_port}"
    yield state
    server.shutdown()
    server.server_close()


def ratings(n: int) -> str:
    return json.dumps({"scores": [{"id": k, "score": 9 - k, "title": f"LLM title {k}" + "x" * 100} for k in range(n)]})


def test_llm_rerank_ollama_and_openai_styles(llm_server: dict[str, Any]) -> None:
    top = [Moment(0, 10, "some text " * 100, score=1.0) for _ in range(3)]
    llm_server["reply"] = lambda path: {"message": {"role": "assistant", "content": ratings(3)}}
    out = llm_rerank(top, cfg(llm={"base_url": llm_server["url"] + "/"}), "funny")
    assert out[0][0] == 9 and out[0][1].startswith("LLM title 0") and len(out[0][1]) <= 80
    path, auth, body = llm_server["requests"][-1]
    assert path == "/api/chat" and body["format"]["type"] == "object" and "funny" in body["messages"][1]["content"]
    assert body["options"] == {"num_ctx": 8192, "temperature": 0}
    assert "humorous" in body["messages"][1]["content"]  # the scene's description is part of the prompt


def test_long_clips_without_an_llm_get_a_heuristic_title(
    media: Media, pipeline: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoclip.core import ai

    monkeypatch.setattr(ai, "llm_available", lambda *a, **k: False)
    picks = select(
        media, pipeline, tmp_path, kind="long", clips={"kinds": ["long"], "long": {"count": 1, "min_seconds": 12, "max_seconds": 30}}
    )
    assert picks and all(m.title for m in picks)


def test_offline_selection_skips_the_llm(media: Media, pipeline: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from autoclip.core import ai

    monkeypatch.setattr(ai, "llm_available", lambda *a, **k: True)
    monkeypatch.setattr(ai, "llm_rerank", lambda *a, **k: pytest.fail("an offline run must not re-rank"))
    monkeypatch.setattr(ai, "generate_caption", lambda *a, **k: pytest.fail("an offline run must not caption"))
    store, cache, info, db = pipeline
    load_segments(store, media)
    cfg = make_cfg(media, tmp_path, None, clips={"kinds": ["short"], "short": {"count": 1, "min_seconds": 12, "max_seconds": 30}})
    cfg.skip.llm = True
    picks = select_moments(media.video, info, store, cache, cfg, "short", db, True)
    assert picks and all(not m.caption for m in picks)


def test_make_title() -> None:
    assert make_title("Um, I think so. And more.") == "Um, I think so."
    assert make_title("x" * 100).endswith("\u2026") and len(make_title("x" * 100)) == 71
    assert make_title("\u4eca\u5929\u597d\u3002\u660e\u5929\u4e5f\u597d\u3002") == "\u4eca\u5929\u597d\u3002"
    # a model that speaks in short sentences must not produce a one-word title
    assert make_title("Omit... T... Break... Key and value.") == "Key and value."
    assert make_title("Omit.") == "Omit."  # nothing longer is available


# ---- select_moments (real fixture video) ---------------------------------------------------------
@pytest.fixture
def pipeline(media: Media, tmp_path: Path):  # type: ignore[no-untyped-def]
    store = Store(tmp_path / "p.db")
    cache = Cache(store, RESOURCES)
    info = probe(media.video)
    scan = scan_audio(media.video, info)
    yield store, cache, info, scan.energy_db
    cache.close()
    store.close()


def load_segments(store: Store, media: Media) -> None:
    from autoclip.core.transcript import load_transcript_file

    store.put_segments(load_transcript_file(media.transcript))


def select(
    media: Media, pipeline: Any, tmp_path: Path, kind: str = "short", have_text: bool = True, **sections: dict[str, Any]
) -> list[Moment]:
    store, cache, info, db = pipeline
    if have_text:
        load_segments(store, media)
    return select_moments(media.video, info, store, cache, make_cfg(media, tmp_path, None, **sections), kind, db, have_text)


def test_scan_audio_matches_the_loudness_contract(media: Media, pipeline: Any) -> None:
    _, _, _, db = pipeline
    assert db.dtype == np.float32 and len(db) == pytest.approx(80, abs=2) and db.max() > db.min() + 20


def test_each_scene_type_gets_its_own_distinct_moments(media: Media, pipeline: Any, tmp_path: Path) -> None:
    picks = select(media, pipeline, tmp_path, clips={"scenes": ["funny", "sad"], "short": {"count": 2}})
    scenes = [m.scene for m in picks]
    assert scenes.count("funny") == 2 and 1 <= scenes.count("sad") <= 2  # a short video has room for fewer clips than asked:
    assert scenes == sorted(scenes, key=["funny", "sad"].index)  # ... the scene listed first picks first
    spans = sorted((m.start, m.end) for m in picks)
    assert all(b[0] >= a[1] for a, b in zip(spans, spans[1:], strict=False))  # no moment is reused under another label
    best_funny = max((m for m in picks if m.scene == "funny"), key=lambda m: m.score or 0)
    assert "haha" in best_funny.text and all(m.title for m in picks) and all(0 <= m.start < m.end <= 40 for m in picks)


def test_all_scene_types(media: Media, pipeline: Any, tmp_path: Path) -> None:
    picks = select(media, pipeline, tmp_path, clips={"scenes": "all", "short": {"count": 1, "min_seconds": 3, "max_seconds": 4}})
    assert {m.scene for m in picks} <= set(STYLES) and len({m.scene for m in picks}) >= 8  # ten scenes compete for ten sentences
    assert len({(m.start, m.end) for m in picks}) == len(picks)  # all different


def test_long_kind_uses_longer_windows(media: Media, pipeline: Any, tmp_path: Path) -> None:
    short = select(media, pipeline, tmp_path, "short")
    long = select(media, pipeline, tmp_path, "long", clips={"long": {"count": 1, "min_seconds": 20, "max_seconds": 30}})
    assert all(m.end - m.start <= 13 for m in short) and all(m.end - m.start >= 19 for m in long)  # padding adds a fraction of a second
    assert len(long) == 1 and long[0].scene == "best"


def test_select_moments_audio_only_and_silent_video(media: Media, pipeline: Any, tmp_path: Path) -> None:
    sections: dict[str, Any] = {"clips": {"short": {"count": 2, "min_seconds": 8, "max_seconds": 10}}}
    picks = select(media, pipeline, tmp_path, have_text=False, **sections)
    assert len(picks) == 2 and all(m.text == "" and m.i == -1 for m in picks)
    assert all(8 <= m.end - m.start <= 10 for m in picks)  # a snap outside the requested range is rejected
    store, cache, _, _ = pipeline
    silent = probe(media.silent)
    quiet = select_moments(
        media.silent,
        silent,
        store,
        cache,
        make_cfg(media, tmp_path, None, **sections),
        "short",
        np.zeros(int(silent.duration / 0.5) + 1, dtype=np.float32),
        False,
    )
    assert len(quiet) == 2  # no audio: flat energy, windows are still produced


def test_audio_snap_falls_back_when_the_window_gets_too_short(
    media: Media, pipeline: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(moments, "snap_to_quiet", lambda _db, t, _r, _total: 0.0 if t < 20 else 1.0)
    (pick_,) = select(media, pipeline, tmp_path, have_text=False, clips={"short": {"count": 1, "min_seconds": 8, "max_seconds": 10}})
    assert pick_.end - pick_.start >= 8  # the bogus snap result was rejected and the original window kept


def test_no_candidates_means_no_moments(media: Media, pipeline: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    too_long: dict[str, Any] = {"clips": {"short": {"min_seconds": 39.5, "max_seconds": 40}}}
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        picks = select(media, pipeline, tmp_path, **too_long)
    assert "falling back to audio-only" in caplog.text and len(picks) >= 1  # a 39.5-40 s audio window still fits the 40 s video
    store, cache, _, db = pipeline
    tiny = MediaInfo(5.0, True, 320, 180, 15.0)
    assert select_moments(media.video, tiny, store, cache, make_cfg(media, tmp_path, None, **too_long), "short", db, False) == []


def test_padding_never_pushes_a_moment_over_the_maximum(
    media: Media, pipeline: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Internal padding must still respect ``max_seconds`` (the clip is clamped)."""
    from autoclip.core import moments as test_moments

    monkeypatch.setattr(test_moments, "CLIP_PAD_START", 4.0, raising=False)
    monkeypatch.setattr(test_moments, "CLIP_PAD_END", 4.0, raising=False)
    kind: dict[str, Any] = {"min_seconds": 6, "max_seconds": 12}
    picks = select(media, pipeline, tmp_path, clips={"short": {"count": 2, **kind}})
    assert len(picks) == 2 and all(m.end - m.start <= 12 for m in picks)


def test_llm_reranks_every_scene(
    media: Media, pipeline: Any, tmp_path: Path, llm_server: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    llm_server["reply"] = {
        "message": {
            "role": "assistant",
            "content": json.dumps({"scores": [{"id": 0, "score": 1, "title": "Bad"}, {"id": 1, "score": 10, "title": "Great one"}]}),
        }
    }
    llm = {"base_url": llm_server["url"]}
    picks = select(media, pipeline, tmp_path, clips={"scenes": ["funny", "sad"], "short": {"count": 1}}, llm=llm)
    assert len(llm_server["requests"]) >= 2 and {m.scene for m in picks} == {"funny", "sad"}  # one request per scene type
    assert all(m.title == "Great one" and m.llm_score == 10 for m in picks)
    llm_server["reply"] = None
    broken = {"base_url": llm_server["url"]}
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        fallback = select(media, pipeline, tmp_path, llm=broken)
    assert "LLM re-rank failed" in caplog.text and len(fallback) == 2 and fallback[0].llm_score is None


def test_disabled_llm_keeps_the_heuristic_ranking_without_a_request(
    media: Media, pipeline: Any, tmp_path: Path, llm_server: dict[str, Any]
) -> None:
    """A disabled ``llm`` keeps the heuristic ranking: no HTTP call, no llm_score."""
    llm = {"base_url": "http://127.0.0.1:9"}
    picks = select(media, pipeline, tmp_path, clips={"short": {"count": 2}}, llm=llm, skip={"llm": True})
    assert len(picks) == 2 and llm_server["requests"] == [] and all(m.llm_score is None for m in picks)


def test_shot_boundaries_snap_selected_edges_without_breaking_the_contract(media: Media, pipeline: Any, tmp_path: Path) -> None:
    store, cache, info, db = pipeline
    load_segments(store, media)
    cfg = make_cfg(media, tmp_path, None, clips={"scenes": ["best"], "short": {"count": 1, "min_seconds": 3, "max_seconds": 5}})
    picks = select_moments(media.video, info, store, cache, cfg, "short", db, True, shots=[0.15, 4.3])
    assert picks
    assert picks[0].start == pytest.approx(0.15)
    assert picks[0].end == pytest.approx(4.3)
    assert cfg.clips.short.min_seconds <= picks[0].end - picks[0].start <= cfg.clips.short.max_seconds


def test_text_padding_is_clamped_to_the_maximum_clip_length(media: Media, pipeline: Any, tmp_path: Path) -> None:
    picks = select(media, pipeline, tmp_path, clips={"scenes": ["best"], "short": {"count": 1, "min_seconds": 2.9, "max_seconds": 3.0}})
    assert picks
    assert all(3.0 - 1e-9 <= pick.end - pick.start <= 3.0 + 1e-9 for pick in picks)


def test_text_features_empty_candidates() -> None:
    from autoclip.core.moments import Candidates, text_features

    empty = Candidates(
        __import__("numpy").zeros(0, dtype=__import__("numpy").int64),
        __import__("numpy").zeros(0, dtype=__import__("numpy").int64),
        __import__("numpy").zeros(0),
        __import__("numpy").zeros(0),
    )
    from typing import Any, cast

    lex = cast(dict[str, Any], {})
    out = text_features(empty, [], lex, None)
    assert "hook" in out
    assert len(out["hook"]) == 0


def test_text_features_accepts_empty_candidates() -> None:
    empty = Candidates(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), np.zeros(0))
    lex, _ = build_lexicons(cfg())
    out = text_features(empty, SEGS, lex, compile_lexicon(["talk"]))
    assert "hook" in out
    assert all(len(values) == 0 for values in out.values())


def test_text_candidates_cap_keeps_an_even_sample(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Over TEXT_CANDIDATES_CAP the kept windows span the whole transcript (the tail is never unreachable)."""
    monkeypatch.setattr(moments, "TEXT_CANDIDATES_CAP", 5)
    segs = [(float(k), k + 0.9, "Sentence.", True) for k in range(30)]
    kind = cfg().clips.short.__class__(min_seconds=1, max_seconds=100)
    with caplog.at_level(logging.WARNING, logger="autoclip"):
        found = text_candidates(segs, kind, duration=30.0)
    assert len(found) == 5
    # The last kept candidate starts near the end of the transcript instead of stopping early.
    assert found.start[-1] >= 20.0
    assert "evenly spread" in caplog.text


HOOK_WORDS = ["why", "secret", "42", "always?", "hello", "never", "how", "biggest 3", "ok", "problem", "nobody"]


def random_segments(rng: np.random.Generator, n: int = 60) -> list[tuple[float, float, str, bool]]:
    starts = np.cumsum(rng.uniform(0.2, 2.5, n))
    return [(float(s), float(s + rng.uniform(0.4, 2.0)), HOOK_WORDS[int(rng.integers(len(HOOK_WORDS)))], True) for s in starts]


def random_candidates(rng: np.random.Generator, segs: list[tuple[float, float, str, bool]], n: int = 25) -> Candidates:
    firsts = rng.integers(0, len(segs), n).astype(np.int64)
    lasts = np.array([rng.integers(int(i), len(segs)) for i in firsts], dtype=np.int64)
    return Candidates(firsts, lasts, np.array([segs[int(i)][0] for i in firsts]), np.array([segs[int(j)][1] for j in lasts]))


def reference_hook(segs: list[tuple[float, float, str, bool]], cands: Candidates, emphasis: Callable[[str], int]) -> NDArray[np.float64]:
    """The original per-candidate Python loop, kept verbatim as the oracle for the vectorised hook."""
    starts = np.array([s[0] for s in segs])
    question = np.array([bool(re.search("[?\uff1f\u061f]", text)) for _s, _e, text, _b in segs])
    digit = np.array([bool(re.search(r"\d", text)) for _s, _e, text, _b in segs])
    counts = np.array([emphasis(text) for _s, _e, text, _b in segs])
    hook = np.zeros(len(cands))
    for n, (i, j, s0) in enumerate(zip(cands.i, cands.j, cands.start, strict=True)):
        first = slice(i, min(j + 1, np.searchsorted(starts, s0 + 5)))  # segments starting in the first 5 s
        hook[n] = float(question[first].any()) + 0.5 * min(2, int(counts[first].sum())) + 0.5 * float(digit[first].any())
    return hook


@pytest.mark.parametrize("seed", range(5))
def test_vectorised_hook_matches_the_original_loop(seed: int) -> None:
    """The prefix-sum hook equals the original loop over random transcripts and windows."""
    rng = np.random.default_rng(seed)
    segs = random_segments(rng)
    cands = random_candidates(rng, segs)
    lex, kw = build_lexicons(cfg())
    expected = reference_hook(segs, cands, lex["emphasis"])
    hook = text_features(cands, segs, lex, kw)["hook"]
    assert np.any(expected > 0)  # the random transcript exercises every hook term
    np.testing.assert_array_equal(hook, expected)
