# Lessons

Durable, transferable lessons from this repository. One entry per lesson; append, never rewrite.

## 2026-12-13 - A candidate cap must preserve temporal coverage, not index position

- **When / trigger:** user reports that clips chosen from long videos are "not the best". The
  cap test was green, yet selection on a 2 h video effectively only saw its final minutes.
- **Why it matters:** a sampling bug in front of the scorer is invisible in every downstream
  test: the scorer is correct, the picks are plausible, and only the *reachable* content is
  wrong. It also silently defeats every scene type at once.
- **What to solve:** the invariant "every part of the video can be selected", not "the cap is
  respected".
- **Investigation:**
  1. Read `text_candidates`: pairs accumulate in start-major order and are halved in place
     every time the list reaches `4 * CAP`.
  2. A pair at position p survives k halvings with probability ~2^-k; early pairs have been
     halved many more times than late ones - exponential recency bias.
  3. Reproduced numerically: 2 h, 3 s segments, long kind -> 1000 kept candidates from 171
     distinct starts, decile histogram `[1,0,0,0,0,0,0,0,4,995]`.
  4. The existing test asserted only that the last kept start was late - it encoded the bug's
     symptom as the contract.
- **Root cause:** the cap was implemented as an in-place decimation of an ordered stream,
  which is not a uniform or representative sample of that stream.
- **Solution:** two passes. Count admissible ends per eligible start without materializing
  pairs; below the cap, enumerate exactly as before; above it, give each equal-width time
  bucket an equal quota and fill it with evenly spaced ranks of that bucket's pair stream.
- **Verification:** same 2 h input now yields 1000 distinct starts spread ~100 per decile
  (`tests/unit/test_moments.py::test_text_candidates_cap_keeps_every_part_of_the_video`);
  the below-cap output is bit-identical, pinned by the existing candidate tests.
- **Prevention:** when capping or sampling anything, assert the property the cap exists to
  protect (coverage, recall, spread), not just the size. Add an adversarial input with a
  planted best item in the first minutes.
- **Resources:** `docs/selection-quality.md` (D-004), `tests/unit/test_moments.py`.
- **Related / supersedes:** supersedes the 4.0.7 note that claimed the even sample made "the
  tail never unreachable" - it made the tail the *only* reachable part.
