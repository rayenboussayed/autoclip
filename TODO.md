# TODO

Active work plan for the selection/timing quality pass. Contract decisions were approved by the user:
outward-only snapping, heuristic titles only for long clips, kinds stay independent, Python 3.11 dropped,
AI extra fixed (`dtype=` marked unverified offline).

## T-001: Baseline
- [x] Run the offline gate (`ruff`, format, mypy, vulture, deptry, pytest)

## T-002: Timing correctness
- [x] Outward-only shot snapping, bounded by neighbouring sentence edges
- [x] Track finalized spans (`finals`) so rendered clips never overlap; seed `pick` with them
- [x] Per-edge acceptance with DEBUG logging instead of the whole-window revert
- [x] Caption overlap truncation, highlight fallback, removed-word skip, safe_top clamp, without_fillers guard
- [x] Ranges `source_*` metadata, `parse_hms`/ranges validation, audio tail epsilon
- [x] Deliberate oracle rewrites for the changed contracts

## T-003: Selection quality
- [x] Time-stratified candidate cap (exact output below the cap, no O(n^2) materialization)
- [x] Winsorized z-score
- [x] Completeness features (`weak_close`, `dangling_open`) and a duration term for `best`
- [x] Diversity decay in `pick`
- [x] Audio-only scene fallback + warning
- [x] Tail clamp to duration
- [x] LLM reply hardening (partial/empty/duplicate/non-finite) and prompt context
- [x] Lexicon + sidecar in `_run_key`; orphan clip rows cleared before fresh selection
- [x] Relaxed boundary retry tier for unpunctuated subtitles

## T-004: Behavior-preserving refactor
- [x] `Timeline.map_range` via bisect
- [x] `_prefix` helper
- [x] `segment_text` stays a SQL lookup: the segments are already read from the same snapshot, deferred as low value
- [ ] `LightSegment` shared type (deferred: touches many typed tests for a cosmetic gain)

## T-005: Performance and memory
- [x] Perf tier: scaling shapes, `select_moments` pieces, `map_range`, capped candidates
- [x] Memory tier: selection over a long transcript (measured 64 MB, budget 200 MB)

## T-006: Dependencies and legacy APIs
- [x] Drop Python 3.11 (pyproject, ruff/mypy targets, CI matrix, docs, tests)
- [x] numpy>=2.5, av>=19, scenedetect>=0.7.4, opencv>=5.0,<6, websockets>=13
- [x] AI extra: remove pillow, diffusers>=0.40, `dtype=`
- [x] Hygiene: cgroup reads with encoding, preview image context manager

## T-007: Documentation
- [x] AGENTS.md corrections (length_bonus, gotcha 9/16, dependency floor, design decisions index)
- [x] README corrections (counts, reuse scope, titles, snapping, Python version)
- [x] CHANGELOG Unreleased entry, LESSON.md, docs/selection-quality.md

## T-008: Final verification
- [x] Full offline gate at 100% branch coverage for every changed module (GUI modules cannot run in this container: no Tk/Xvfb)
- [x] Adversarial reviewer subagents on the diff, findings re-verified and fixed
- [x] Dependency resolver dry-run (`pip install --dry-run -e ".[dev]"` -> EXIT=0)
- [x] Legacy API confirmed via the Context7 MCP (`dtype=` is current, `torch_dtype` the deprecated alias)
- [!] Opt-in ladder e2e for the 350 s manifest video: run 1 executed the real pipeline (3 clips, 0 failed) and exposed the sparse-boundary bug (fixed). Count and source-resolution expectations were corrected; later runs are blocked by this container's RAM guard (`<400MB usable` with a 7.4/8 GB cgroup mostly page cache) and by YouTube format availability (360p rendition). Needs a CI-class machine.
- [!] Localhost server e2e: the real server/upload/WebSocket reaches a terminal state, but the job produces no output under the same RAM pressure, so the Whisper-stub marker is never written. Retried with `AUTOCLIP_SERVER_INPROCESS=1`; same environment cause.
- [!] `browse` MCP: blocked on the user pairing their browser.
