# Selection quality and clip timing - decision record

Date: 2026-12-13. Baseline: v4.0.8 (`bd3d85c`). Evidence was gathered by a 10-way read-only
audit plus main-thread verification of every high-severity claim; the numbers quoted here were
reproduced directly.

## The reported problem

Users report that the detected clips are "not the best", that clip timing is "not always the
best", and that the behaviour does not follow the documented design.

## Verified causes

1. **The candidate cap erased most of a long video.** `text_candidates` halved the accumulated
   pair list every time it reached `4 * TEXT_CANDIDATES_CAP`, so early pairs were halved
   exponentially more often than late ones. Measured on a 2 h video with 3 s segments (long
   kind): 1000 candidates from only 171 distinct starts, with 995 of them in the last time
   decile (`[1,0,0,0,0,0,0,0,4,995]`). The old test only asserted that the last start was late -
   exactly what the bug produced.
2. **Shot snapping could cut speech.** `_nearest_cut` chose the nearest cut on either side, so
   a start could move up to 2 s later and an end up to 2 s earlier. The existing test pinned a
   0.15 s inward move as correct. Snapping was also documented as removed in AGENTS.md while
   README and the code kept it.
3. **Overlap bookkeeping used pre-finalization spans.** `taken` stored the original candidate
   span, not the padded/snapped span that is rendered, so a later scene could be picked inside
   an earlier clip's final span.
4. **Caption screens could overlap.** The 0.8 s minimum screen time was computed per chunk and
   the pairwise pass only extended ends, never truncated them. Words `Hi. Yo. Go.` produced
   `0.00-0.80 / 0.30-1.10 / 0.60-1.40`: the `.srt` keeps the long cue while the burn-in truncates
   it at the next chunk's start.
5. **Audio-only mode silently collapsed scene types.** Missing features were dropped, so
   `educational` scored every window 0 and picked the first, while `inspiring` and
   `controversial` became the same energy ranking.
6. **Scoring had no robustness or semantics.** A plain z-score lets a 1%-hit binary feature
   reach z≈10; there was no length preference (per-second densities favour the shortest legal
   window), no completeness term (a window could open mid-thought or close without punctuation)
   and no diversity term between picks.
7. **LLM replies were half-trusted.** Missing ids became a neutral 5.0 and were persisted as if
   the model had rated them; duplicate ids silently last-won; `NaN` clamped to 10.0.
8. **Smaller verified defects:** a final segment ending after the media duration killed the last
   valid window; `parse_hms("1:2:3:4")` returned 223384 s and `parse_hms("1::2")` raised a bare
   `ValueError` mid-run; ranges clips stored the requested source bounds instead of the kept
   ones.

## Decisions

### D-001: keep shot snapping, make it outward-only

- Options: remove it (matches the stale AGENTS text) / keep and fix the direction.
- Decision: keep. A start snaps only to a cut at or before it, an end only to a cut at or after
  it, each bounded by the neighbouring sentence edge plus the ordinary padding.
- Consequence: snapping can no longer trim speech; it may include a little of the inter-sentence
  gap, which the padding already does. The old test's inward 0.15 s assertion is superseded.

### D-002: heuristic titles only for long clips

- The code titled every kind; AGENTS invariant 16 and the README said long-only.
- Decision: long-only. Short clips keep a title only when the LLM wrote one.

### D-003: short and long stay independently selected

- Sharing exclusion across kinds would make kind order a priority order and can starve long
  clips (a 3-10 min window overlaps almost any short pick on a short video).
- Decision: keep them independent; README says "within a kind" instead of the absolute claim.

### D-004: time-stratified candidate cap

- Rejected: reservoir sampling (uniform over pairs, but pair density is not uniform over time),
  plain stride (the old bug), raising the cap (memory).
- Decision: two passes. First count admissible ends per eligible start with the existing scan
  (O(n * max_seconds), nothing materialized). Below the cap, enumerate exactly as before (the
  short-transcript output is bit-identical). Above it, split the video into equal time buckets,
  give each non-empty bucket an equal quota, and fill it with evenly spaced ranks of that
  bucket's pair stream.
- Consequence: 1000 unique starts spread over the whole video instead of 171 in the tail; the
  pathological generation no longer materializes millions of pairs.
- Revisit when: a real long video shows buckets that are still too coarse.

### D-005: winsorized z-score, completeness features, length and diversity terms

- z-scores are clipped at ±3. Completeness adds `weak_close` (last segment lacks terminal
  punctuation) and `dangling_open` (starts with a continuation word). `best` also weights a
  log-distance-to-midpoint length term and the picker applies a proximity decay.
- Both completeness features are exactly zero on the shared fixture (every sentence is
  punctuated and opens cleanly), so the existing scene oracles do not move.

### D-006: audio-only scenes get a signed energy fallback

- When fewer than two weighted features exist, a signed energy preference (plus small variety
  and pause terms) is blended in, and a warning names the scene. Text-defined scenes now rank
  windows instead of picking the first.

### D-007: partial LLM replies never invent scores

- An omitted candidate keeps `llm_score=None` and its heuristic contribution only; a warning
  reports the partial coverage. Duplicate ids are first-wins, non-finite scores are ignored, and
  an empty pool or empty reply costs no call.

## Rejected or deferred (future suggestions)

- Rank-Gauss standardization and thinning the z-score population by stride: promising, but an
  A/B on real transcripts is needed before changing the distribution.
- MMR/assignment across scene types instead of greedy priority order.
- Word-aware padding from the words table (needs an unclamped overlap query).
- Vectorising `text_candidates` beyond the cap fix: the realistic cost is milliseconds.
- Per-kind resume, storing the cutmap fingerprint in the checkpoint, moving scene detection
  out of resumed runs.
- Resolve the Whisper model lazily: `transcript_model()` is called before the transcript source
  is known, so a run that will use a sidecar or cached subtitle can still die on the RAM guard
  under memory pressure (seen in an opt-in e2e run).
- Highlight-sprite redesign (base + overlay) and raw-window streaming.
