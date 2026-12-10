# Refactor audit — v4.0.7 baseline (2026-12-10)

Whole-repo audit for the 4.0.7 → next refactor pass. Method: 10 read-only subagent audits
(same model, `opencode/muse-ember-1.1-free`), then every high-severity claim spot-verified
against the code on the main thread before it entered this backlog. Slices below are
implemented in order, each behavior-preserving, each gated by the repo's offline suite
(ruff, format-check, `mypy --strict`, vulture, deptry, pytest @ 100% branch coverage).
No test is weakened or deleted to make a slice pass; a test changes only where the slice
removes the dead code it pinned.

## Implemented slices

| # | Slice | Where | Why |
|---|---|---|---|
| S1 | Optimizer finalization no longer loads the whole MP4 into RAM | `core/optimizer.py` | `atomic_write_bytes(target, tmp.read_bytes())` held multi-GB files in memory, defeating the bounded-segment design (gotcha 34). Same-directory `os.replace` is what the helper ended with anyway |
| S2 | `redact_url` strips userinfo and matches sensitive keys on `_` too | `core/log.py` | `user:password@host` and `access_token=` leaked into logs verbatim |
| S3 | `render_job` never raises, even if bootstrap, the DB/cache, or a teardown close fails | `core/runner.py` | Logging/thread-budget/`Store`/`Cache` setup sat before the `try`, and the `finally` closes were unguarded — any of those raising escaped the isolation boundary (invariant 3) and could skip the remaining closes |
| S4 | `Cache.close()` is idempotent | `core/store.py` | Double-close raised `ValueError` from the trim hook and masked real errors in `finally` blocks |
| S5 | Scene-detection cancellation is not swallowed | `core/scenes.py` | `cancel.check()` sat inside the `try` whose `except Exception` returned `[]` |
| S6 | WebSocket tickets compare as bytes and mutate under a lock | `server/tickets.py` | `compare_digest(str, str)` raises `TypeError` on non-ASCII tickets (500 instead of a clean reject) |
| S7 | Native Tk theme lookup matches `platform.system()` values | `app/window.py` | Keys `"win32"/"darwin"` never match `"Windows"/"Darwin"` — vista/aqua were unreachable |
| S8 | `speech.scan_audio` vectorises per-block energy | `core/speech.py` | ~360k scalar `log10/sqrt` calls per hour of audio; same math as `media.frame_energy_db` |
| S9 | Batch peak-RSS reader uses a properly escaped SQLite URI | `core/batch.py` | `f"file:{db}?mode=ro"` breaks (or injects params) when the path contains `?`/`#` |
| S10 | Config coercion validates with `Annotated` metadata intact | `core/config.py` | `get_type_hints` without `include_extras` dropped `Strict`/`StringConstraints`, so patterned fields fell through to a fatal error instead of the documented warn-and-default |
| S11 | Job page WebSocket URL is built correctly and uses a ticket | `server/templates/job.html` | The page interpolated `{{ job.job_id \| tojson }}` inside a single-quoted JS string, emitting literal quotes into the URL, and never minted a ticket (browsers cannot send Basic auth on a WebSocket, so auth deployments always closed with 1008). `JobCreated.ws_url` deliberately stays the bare path: the ticket is single-use with a 60 s TTL, so embedding one at creation would hand clients an expiring URL — clients mint via `POST /api/jobs/{id}/ticket` (README server table) |
| S12 | Uploaded config JSON is size-capped at the handler | `server/routers/api.py` | `(await config.read())` loaded an unbounded upload into RAM; `MAX_FILE_SIZE` only capped the video. The file form is now read bounded; the `config_json` string form is already materialised by multipart parsing, so its cap bounds the parse (and rejects oversize cheaply) rather than the transport — a body-level ASGI cap is future work (item 12) |
| S13 | Download bootstrap errors are actionable `DownloadError`s | `core/download/core.py` | `supported_js_runtimes.value` and `YoutubeDL(params)` sat outside the error translation, leaking raw `AttributeError`/yt-dlp errors |
| S14 | Dead download plumbing removed | `core/download/core.py`, `core/formats.py`, `core/download/subtitles.py` | Unreachable `audio_language` preference (always `None` in production), unused parameters pinned only by tests. Note: dropping `family`/`audio_language` changes the zero-network cache fingerprint, so existing `autoclip-cache.json` entries miss once and are rebuilt (graceful, one extra extraction per URL) |
| S15 | `integration` test marker + `make test-offline`/`test-integration`, `test-focused` takes `ARGS` | `pyproject.toml`, `Makefile`, `tests/integration/` | Integration tests were unmarked/untargeted; `make check`'s only quick path ran the hours-long ladder; `test-focused` was identical to `test-no-cov` |
| S16 | Docs drift corrected | `AGENTS.md`, `docs/memory-regression.md` | Module sizes, missing modules in the layout, "one f-string query" (there are three, all safe) |
| S17 | `sherpa-onnx` cap raised to `<3` after proving 2.0.x compatibility | `pyproject.toml`, `requirements.txt`, `core/denoise.py` | 2.0.4 is latest; the positional constructor call was modernised to keywords |
| S18 | Caption screens share one timed walk; chunk joining is incremental | `core/captions.py` | `caption_cues` and `build_captions` duplicated the chunk→span→uppercase loop (sidecar/burn-in drift risk); the join cache was rebuilt twice per word (O(n²) per chunk) despite its comment |
| S19 | One shared `stop_process` (terminate→wait→kill) for ffmpeg children | `core/media.py`, `core/speech.py`, `core/optimizer.py` | The optimizer's outer cancel handler terminated and slept 0.05 s without reaping, racing its own temp-file cleanup; `speech` already had the correct escalate logic |
| S20 | `traced` shares one finish/fail path; write-only trace depth removed | `core/log.py` | Sync/async wrappers duplicated the END/FAIL blocks; `_TRACE_DEPTH` was incremented/decremented 6 times and read nowhere |
| S21 | Small verified fixes bundle | `core/transcript/whisper.py`, `core/hardware.py`, `core/denoise.py`, `core/audio.py`, `core/moments.py`, `core/fonts.py`, `core/store.py`, `core/pipeline.py`, `core/derive/probes.py`, `core/resources.py`, `core/ai.py`, `core/render.py`, `server/main.py`, `server/schemas.py` | Empty torn transcript partial crashed with `IndexError`; the encoder probe crashed if MoviePy's binary could not be resolved (now any probe failure falls back to CPU, debug-logged — probing is a boundary); the checkpoint transcript check loaded the whole transcript just to test non-emptiness; `save_state` could reference an unbound temp path and swallowed write failures silently despite promising a debug log; `snr_db` measured 16 kHz audio in 44.1 kHz frames (55 ms instead of 20 ms frames); the model cache hashed whole planted files before a size check; `placements` duplicated `taken` in lockstep; the emphasis lexicon and digit regex rescanned every segment; `_scan_fonts` recomputed scripts+coverage per font; `ClipRow` omitted `peak_rss`; title/caption generation duplicated; `encode()` took an unused `video` parameter; `asyncio.get_event_loop` and `datetime.utcnow` were legacy calls |
| S22 | Subtitle path safety + atomic download-cache writes | `core/download/subtitles.py`, `core/download/core.py` | Remote language codes were interpolated into subtitle file paths unvalidated (`../../x` escapes the downloads folder); subtitle conversion had no ffmpeg timeout; the zero-network cache used one fixed `.tmp` name shared by concurrent processes |
| S23 | Server job creation is reservation-safe and failure-clean | `server/routers/api.py` | The pending-jobs check raced the config-read await; an upload named `out` spooled onto the output-directory path; spool/mkdir failures after registration stranded the job |
| S24 | Server job lifecycle cannot strand work | `server/service.py`, `server/routers/api.py`, `server/state.py`, `server/main.py` | A worker raising past `run_job`'s own handling left the job `running` forever (and the breaker reset sat outside the `try`); per-job download locks leaked on delete/evict; symlinked clips were listed but never archived; the subprocess finish tried to clear `error` through an update that ignores `None` |

## Dependency verdicts (latest-stable pass)

Most pins already admit latest; the resolver picks them per Python (verified against PyPI
2026-12-10). No floor is raised where the new floor would drop Python 3.11 from the matrix
(`numpy` 2.5.5 and `av` 19.0.2 require ≥3.12 — the unbounded ranges backtrack correctly on
the 3.11 leg, so they stay unbounded).

- **Pillow vs MoviePy:** MoviePy 2.2.1 caps `pillow<12`; the core pin therefore stays
  `>=10.1` (raising it would make `pip install` unresolvable) and the documented
  `Pillow>=12.3` override-after-install remains the security path, exactly as CI runs it.
  This pass also verified the override at **Pillow 13.0.0** (the version `pip-audit`
  requires for its CVE fixes): captions/fonts/render/preview/real-encode tests green, and
  `pip-audit` then reports no known vulnerabilities in the whole tree. Users should still
  apply the override after install until MoviePy relaxes its cap.
- **Server stack:** fastapi/starlette/OTel move together via their unbounded ranges;
  `httpx` stays in dev (Starlette's TestClient falls back to it). Verified by the server
  test tier, not by assumption.
- **yt-dlp:** latest admitted by the existing floor. Only the network tier proves compat
  (the offline suite fakes `YoutubeDL`); see Future suggestions.

## Verification record (2026-12-10)

- Full offline gate with coverage: `pytest` -> **100.00%** statement + branch (8333 stmts, 2124
  branches, 0 missed/partial), EXIT=0. The GUI legs (`app/form.py`, `app/window.py`,
  `app/__init__.py`, `app/session.py`) ran under a real Tk + Xvfb extracted from Debian packages
  into `/tmp/guiroot` (no apt at runtime), because this container ships no tkinter.
- Static gates: `ruff check .`, `ruff format --check .`, `mypy autoclip tests tools` (strict),
  `vulture`, `deptry .` - all clean.
- Memory tier: `AUTOCLIP_MEMORY_TESTS=1 pytest tests/memory` -> 9 passed (run alone; under
  parallel load a ~1 GB free-RAM reading trips the Whisper RAM guard, which is environmental).
- Network tier: `tests/e2e/test_network.py` -> 2 passed against real YouTube with yt-dlp
  2026.12.6.
- Perf tier: `AUTOCLIP_PERF_TESTS=1 pytest tests/perf -m perf` -> 3 passed (scan_audio 0.05 s,
  moments scoring 2000 segments 0.03 s, caption chunking 0.001 s on this machine).
- Real-server e2e (`tests/e2e/test_server_e2e.py`) -> passed after the fixture gained a
  deterministic faster-whisper stub on the child's PYTHONPATH: real Whisper on the synthetic
  tone-burst fixture returns zero segments here (tiny and small, verified directly), so the
  ZIP assertions were meaningless without it. ASR quality is covered elsewhere; this test
  proves server wiring.
- Bounded CLI e2e: `test_formats_lists_every_manifest_video` for the smallest manifest video
  (350 s) passed against real YouTube. The full LEVEL=3 ladder (10 full videos, hours) was not
  run in this session.
- pip-audit: no known vulnerabilities once the documented `Pillow>=12.3` override is applied
  (verified at 13.0.0).

## Future suggestions (deliberately not implemented)

1. **Raw-kind streaming render.** `render.py`/`audio.py` still decode the whole
   (potentially multi-hour) raw window into float32 arrays (~635 MB/hour at 44.1 kHz,
   plus concat copies). Streaming the optimized audio track instead is the largest
   remaining memory win, but it touches timeline/caption mapping and needs its own
   characterization tests first.
2. **Optimizer double decode.** The fresh path decodes the source for scanning, then
   probes/decodes the assembled file for energy; durations are already measured per
   piece. Deriving energy via the cutmap remap saves one full decode.
3. **`download/core.py` (882 lines) split** along the seams identified in the audit
   (zero-network cache, yt-dlp params, sidecars, candidate attempts). Deferred: many
   tests pin private helpers, so this is its own multi-commit change, not a drive-by.
4. **Removing the `?token=user:pass` WebSocket fallback** (tickets already exist).
   Breaking for old clients and amends invariant 19 — needs an explicit decision.
5. **`remote_components: ["ejs"]` for yt-dlp.** AGENTS invariant 25 describes it as
   enabled; the code never sets it. Enabling adds a new one-time GitHub fetch
   (invariant 12 lists exactly three) — a supply-chain decision, not a bug fix.
6. **Multi-ticket store** (per-job multiple active tickets instead of single-slot
   global eviction of 8). Current semantics are pinned by tests.
7. **Deduping the Ollama test stubs** (5 copies of an `http.server` fake) into
   `tests/support.py`, and re-marking the six offline timeline cases currently gated
   CLASS e2e. Both are safe dedupes; deferred to keep test-oracle changes out of the
   code slices. (The `integration` marker in S15 is the first step.)
8. **A report-only `perf` tier** (moments scoring, `scan_audio`, one render over fixed
   fixtures). Today only memory budgets + an advisory wall-clock exist; a ~30% drift
   would pass silently.
9. **Non-YouTube network coverage** (one short-lived TikTok/Vimeo case in the weekly
   network tier). All real-network proof is YouTube-only today.
10. **`torch_dtype=` → `dtype=`** in the Stable-Diffusion path (`core/ai.py`).
    Deprecated alias in recent diffusers; needs the `ai` extra installed to prove,
    which the dev gate does not cover.
11. **Deleting dead-but-tested helpers.** The deprecated `app/session.py` pipeline shim
    (zero production callers, its output queue is never exposed) and `denoise.py`'s
    `_noisereduce_denoise` (the speech enhancer never wires it; clip-audio denoising in
    `audio.py` calls noisereduce directly). Deferred because removing either also removes
    the tests that pin it — needs an explicit dead-code-removal decision against the
    protect-the-oracle rule.
12. **Transport-level upload bound for the server.** Reject oversized request bodies at the
    ASGI layer (by `Content-Length` where present) before multipart parsing, so a giant
    `config_json` field cannot be materialised in RAM at all. The handler cap (S12) bounds
    the parse; only the file-upload spool is truly streamed today.
13. **Declaring `CaptionsCfg`'s derived theme attributes as fields** (today they are
    `__post_init__` side-effects absent from `asdict`/validation), and the transcript
    facade's circular-import `_facade` hack. Both are typed-structure cleanups with
    wide test-patch churn.
