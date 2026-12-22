# Changelog

All notable changes to autoclip, newest first. Release timestamps come from
Git tags (and commit metadata for untagged but version-stamped commits). Each
release mentions the source tag/commit for traceability.

## [Unreleased]

### Added

- The release build includes the phone apps: `build.yml` calls the reusable `mobile.yml` on release runs (and manual dispatches) and the `release` job attaches the Android APK and `autoclip-ios-simulator.zip` to the GitHub release next to the desktop packages, both covered by `SHA256SUMS`; a failed mobile build stops the publish.

### Changed

- The Android APK carries the project version: the workflow pins `buildozer.spec`'s `version` from `pyproject.toml` (buildozer's template default was `0.1`), and the version is part of the APK's file name.

## [4.1.0] — 2026-12-22 10:38:53 UTC (commit `8784252`)

### Added

- The desktop app is built with Qt for Python (PySide6-Essentials, Qt Widgets): `autoclip/app/qt/` holds the bootstrap (application + exception hook), the widget-free `AppController` (values, config I/O, run state), the generated form, the log view with a thread bridge, the searchable option reference and the main window.
- `core.io.split_csv`: one CSV/list splitter shared by the desktop form, the command line and the server CORS list.
- `pytest-qt` in the `dev` extra; Qt widget tests run on the offscreen platform plugin, so they need no display.
- The mobile thin client (`mobile/`): a PySide6 window that uploads a video to the server, follows the job and downloads the result ZIP. It depends on PySide6 and the standard library only (the engine cannot run on a phone), streams both directions and copies picked files into app storage first (`content://` URIs on Android, security-scoped URLs on iOS).
- `.github/workflows/mobile.yml`: workflow jobs that build an Android APK (`pyside6-android-deploy`, JDK 17 + Android SDK/NDK r28c) and an iOS simulator app (`pyside6-ios-deploy` + `xcodebuild` on macOS). Both jobs have passed on GitHub runners: the arm64-v8a debug APK and the simulator app are uploaded as artifacts.
- `docs/mobile.md`: the mobile record (why a thin client, layout, file access, packaging, what CI does not prove).

### Changed

- The `gui` extra installs `PySide6-Essentials` instead of `tkinterdnd2`; drag and drop of video files is native Qt (`QMimeData`), so the X11 `XInitThreads` probe and its subprocess are gone.
- `core.config._default_output_dir` is now the public `default_output_dir` (the app no longer imports a private name).
- `app.session.run_pipeline` now returns the exit code and leaves the final status to its caller; a user cancellation is handled as a clean stop (`stopped.`) instead of falling into the generic error path.
- `app.session` has one log adapter (`SinkHandler`) and one `__all__`; its dead test-only shims (`start_pipeline`, `stop_pipeline`, `PipelineHandle`, `cancel_pipeline`, `_QueueHandler`, `PROJECT_ROOT`) are removed.
- The PyInstaller spec collects the PySide6 Qt modules and excludes Tkinter, PyQt5/6 and PySide2 (PySide6 too in a headless build).
- The `mobile/` thin client is part of the quality gates: pytest imports it (`pythonpath`), mypy checks it (`mypy_path`), and coverage measures `mobile/autoclip_mobile` at the same 100% statement+branch threshold.
- The frozen-binary smoke in `build.yml` names its config `build-config.json` and skips STT: a `.json` sharing the video's stem was read as a sidecar transcript, and a ranges run needs no transcript.

### Fixed

- The arm64 snap: the `kde-neon-6` extension needs the `kde-qt6-core24-sdk` content snap, which is published for amd64 only, so the `linux-arm64` build job failed before compiling anything. The snap now declares the standard desktop/x11/wayland/opengl/audio plugs instead - the PyInstaller bundle ships its own Qt, which the extension's Qt would have shadowed.
- The mobile CI jobs: the Android APK job generates the deployment files with `pyside6-android-deploy --init`, pins `android.skip_update` in the generated `buildozer.spec` and runs `buildozer android debug` itself (buildozer 1.6.0 normalises the SDK's preview build-tools `38.0.0-rc2` to `38.0.0rc2`, which `sdkmanager` cannot install); the iOS simulator build signs ad-hoc (`CODE_SIGN_IDENTITY="-"`) instead of with an empty identity, which made the generated `codesign` script phases fail on the keychain.
- A run that failed with exit code 1 no longer has its "Finished with failures (exit 1)." status immediately overwritten by "Finished.".
- Stop no longer joins the worker thread on the UI thread (a frozen window for up to one second); the run ends through its queued signals.
- The log adapter is removed in `finally`, so a cancelled or crashed run no longer leaves it attached to the process-wide logger.

### Removed

- `autoclip/app/window.py` and `autoclip/app/form.py` (Tkinter) and their Tk-only tests; `tkinterdnd2` from the dependencies.

## [4.0.9] — 2026-12-13 19:44:24 UTC (commit `52df3e0`)

### Added

- Time-stratified candidate sampling: above `TEXT_CANDIDATES_CAP` every part of the video keeps its share instead of the old halving, which left ~90% of a long video unscorable (2 h measured: 171 distinct starts, 995 of 1000 candidates in the last decile).
- Robust scoring: z-scores are winsorised at ±3, completeness features (`weak_close`, `dangling_open`), a length preference for `best`, and a proximity-diversity term in the picker.
- Audio-only selection blends a signed energy fallback when a scene has fewer than two available features, with a warning (previously `educational` picked the first window and `inspiring`/`controversial` were identical).
- `LESSON.md` and `docs/selection-quality.md` (decision record).

### Changed

- Requires Python 3.12+; the CI matrix is 3.12/3.13. `numpy>=2.5`, `av>=19`, `opencv-python-headless>=5.0,<6`, `scenedetect-headless>=0.7.4,<0.8`, dev `websockets>=13`.
- The `ai` extra drops its unsatisfiable `pillow>=12.0` (Pillow is a core dependency) and requires `diffusers>=0.40` for the modern `dtype=` argument.
- Heuristic titles are generated for long clips only; short clips keep a title only when the LLM wrote one (matches the documented design).
- Short and long clips stay independently selected; the README now says a moment is never reused *within a kind*.
- Shot snapping is outward-only (a start moves only earlier, an end only later, bounded by the neighbouring sentence edge), so it can no longer cut spoken words.
- Finalized (padded/snapped) spans are reserved for later scenes and re-checked per edge instead of reverting the whole window.
- Candidate generation for the transcript tail clamps a segment ending after the media duration instead of dropping the last valid window.
- A transcript with sparse or missing sentence punctuation retries selection with every segment end as a boundary when it yields fewer candidates than requested clips, instead of dropping to audio-only selection (which loses text features, titles and the LLM re-rank).

### Fixed

- Caption screens can no longer overlap the next screen: the 0.8 s minimum is capped at the next word, keeping the `.srt` cues and the burn-in in agreement.
- A kept caption with no long-enough per-word sprite falls back to one whole-screen sprite instead of disappearing.
- The caption band can no longer be positioned off the bottom of the frame; filler-gap closing never shrinks a word.
- Partial or empty LLM re-rank replies no longer persist a made-up `llm_score=5.0`; duplicate ids are first-wins and non-finite scores are ignored.
- `parse_hms` rejects malformed times (`1:2:3:4`, `1::2`, empty parts) and `clips.ranges` are validated at load instead of crashing mid-run; ranges clips store the kept source bounds, not the requested ones.
- `Timeline.map_range` binary-searches the kept ranges instead of rescanning them per word (1.18 s -> milliseconds at 2 h scale).
- The lexicon file and sidecar transcripts are part of the run key, and orphan clip rows of an interrupted selection are cleared instead of being duplicated.
- Failed clips no longer get a caption sidecar or an "output" log line.
- Cgroup files are read as UTF-8 and the preview background image is closed deterministically.
- A low-RAM machine no longer aborts a run that a subtitle, sidecar or cached transcript can serve: a failed Whisper-model resolution is logged and the transcript source decides.
- Container memory accounting credits reclaimable page cache (clamped to the cgroup limit), so a warm container no longer looks out of memory: this container went from 71 MB to ~1.8 GB reported usable and Whisper can load again.

## [4.0.8] — 2026-12-08 20:24:39 UTC (commit `f3865ee`)

- refactor: whole-repo audit pass (`docs/refactor-audit-4.0.7.md` has the slice list, evidence, and the deliberately-deferred items). Highlights: the optimizer no longer loads whole MP4s into RAM to publish segments; `render_job` cannot raise even when its database cannot open; `scan_audio` vectorises its per-block loudness; caption screens share one timed walk between the `.srt` sidecar and the burn-in and join incrementally instead of rebuilding per word; server jobs cannot strand in `running`, uploads get a 1 MiB config cap with HTTP 413, the job page connects over the WebSocket with a one-time ticket, and symlinked clips are no longer listed (the ZIP never archived them); download bootstrap failures surface as actionable errors instead of raw yt-dlp internals.
- security: log redaction strips URL userinfo passwords and matches secret-bearing parameter names on `_` as well as `-`; subtitle language codes from remote info dicts are validated before they reach file paths, and subtitle conversion is time-bounded; WebSocket tickets compare in constant time as bytes under a lock.
- fix: scene-detection cancellation is no longer swallowed as a detection failure; a crash-truncated empty transcript partial no longer crashes resume; the speech-enhancement SNR gate now measures 16 kHz audio in 20 ms frames (it used 44.1 kHz frames); the native Tk theme lookup now matches `platform.system()` values (`Windows`/`Darwin`), so the vista/aqua themes are reachable again.
- test: `integration` marker registered with `make test-integration` / `make test-offline` targets; regression tests for every slice above. Dependencies refreshed to the latest stable within the existing ranges (the resolver picks them per Python; `numpy`/`av` stay unbounded so the 3.11 leg keeps working), `sherpa-onnx` raised from `<2` to the 2.x line with keyword constructors (verified against the real model), and the MoviePy/Pillow override path is unchanged.

## [4.0.7] — 2026-12-07 19:24:04 UTC (commit `74945c2`)

- security: download filename handling now drops control characters and NUL bytes; the sidecar sweep ignores symlinked entries; server `_safe_filename` sanitises the same way (path traversal / control chars); server ZIP packaging contains symlinked paths; `Store.close()` is idempotent and supports the context-manager protocol (rollback on error, no double-close).

- performance: `scene_score` accepts precomputed z-scores so features are standardised once per kind instead of per scene; Whisper chunk-boundary mapping now treats a boundary start as the next piece and a boundary end as the previous one, so a caption never stretches across removed silence; `MemoryLRU.resize` only evicts while items remain; `text_candidates` keeps an even sample across the whole transcript when a pathological transcript exceeds its cap (the tail is never unreachable).

- refactor: extracted `_expand_scenes` (config), `_wrap_ytdl_error` and `_trim_to_range` (download), `_closed` guard and `transaction()` context manager (store); removed the dead `_read_output` method from the desktop app; removed the unused `blur` caption theme; `_media` is decomposed into `_range_attempt` / `_try_candidate` with one `_run_ydl` helper; `ProgressManager.ensure_loop` binds the loop lazily for job runs that skip the lifespan.

- fix: audio enhancement returns the unmodified samples when no speech frames are detected (avoids a NaN/empty-array crash); optimizer cleanup now runs in a `finally` block; scene detection only runs when a selecting kind (short/long) is present; server eviction deletes files outside the registry lock so a slow rmtree cannot stall it.

- fix: captions bidi reordering failure is logged at DEBUG instead of swallowed silently.

- docs: the file-level download policy (`FileDownloadCfg`) stays allow/deny only - the runtime `PlatformsCfg` keeps the internal groups and settings, so the documented nine-key file schema is unchanged; AGENTS.md updated accordingly; dependency bumps (uvicorn >= 0.56, httpx >= 0.29).

## [4.0.6] — 2026-12-05 19:35:36 UTC (tag `v4.0.6`, commit `87a70a2`)

- refactor: centralized subprocess launch in `autoclip/core/process.py`; shared PCM streaming helper in `autoclip/core/media.py`; extracted runner retry-queue handling in `autoclip/core/runner.py`; audio speech helper cleanup.

- refactor: split `autoclip/core/transcript.py` (882 lines) into the `autoclip/core/transcript/` facade package (`__init__`, `cache`, `constants`, `fused`, `parsing`, `whisper`) behind a stable public facade; behaviour, cache format and CLI unchanged.

- hardening: download URLs must be `http(s)` with a host; cookies files must be readable regular files; server `OUTPUT_DIR`/`CACHE_DIR` must be absolute paths without `..` components; user config can no longer override `input` or `output_dir`. Atomic optimizer file replacement via `atomic_write_bytes`.

- refactor: type and documentation cleanup across `autoclip/core/*`, `autoclip/server/*`, `autoclip/app/*`; README documents the new validation behaviour.

- test: headless (dummy-tkinter) coverage for `autoclip/app/form.py` and `autoclip/app/window.py`; deterministic RAM via an autouse `conftest` fixture (mocks only default-container reads, so `tmp_path` cgroup tests keep real readers); deterministic denoise test. Non-GUI branch coverage added in `tests/unit/test_coverage_100.py` / `test_coverage_boost2.py`.

- test: full verification gate green at 100% statement and branch coverage (8143 statements, 2068 branches, 0 missing/partial) with 0 failures; `ruff`, `ruff format`, `mypy`, `vulture` and `deptry` all pass.

- ci: Windows matrix fixed (cross-platform server-config path test; real-Tk drain tests skipped on Windows where covered headless); release `v4.0.6` cut and published for all environments (linux x64/arm64, macos x64/arm64, windows x64) with installer smoke and snap/AppImage packaging.

## [4.0.5] — 2026-11-24 05:44:32 UTC (tag `v4.0.5`, commit `2d578fb`)

- feat: a restarted run resumes from its checkpoint instead of starting over. `{output_dir}/.work/{video}/autoclip.db` now persists a run key and a stage marker (`prepared`, `transcribed`, `selected`, `rendered`); on restart with the same source and settings the stored transcript and moments are reused and only clips that are not `done` (or whose MP4 is missing) are rendered again. A changed source, subtitle or setting invalidates the checkpoint automatically, and `--fresh` / `AUTOCLIP_FRESH=1` forces a full rerun. The fresh-per-run DB invariant is intentionally replaced; the transcript cache, optimizer manifest and originals cache are unchanged. Unit, integration, E2E and docs updated.

- feat: `skip.caption` now only removes the burned-in text: STT still runs (`wants_transcript = not skip.stt`) and the transcript is written as a `.srt` beside every clip in `short/`, `long/` and `raw/` (the uncaptioned raw copy carries the full transcript). `caption_cues()` computes the cues without rendering sprites, so the sidecars are identical with and without the burn. `skip.stt` remains the only way to suppress transcription and all `.srt` sidecars, including the raw one.

- feat: every completed non-split run now writes `raw/{video}/`, whatever `clips.preset` says. The folder holds the
  existing captioned render (`{video}_raw_01_0s.mp4`, with cover and caption-cue `.srt`, subject to `skip.*`) and a
  new `{video}_raw_01_0s_uncaptioned.mp4` that is a plain copy of the optimized source. When a transcript exists, the
  copy gets a full-transcript `.srt` (one cue per segment, on the measured timeline). The uncaptioned file is a derivative, not
  an extra `clips.json` row. The export is added to a local `kinds` list inside `process_video`, so `clips.kinds`,
  the preset validation, scene detection and the ranges/raw mutual exclusion are unchanged. `--split` remains a pure
  stream-copy mode and is the only run without a raw folder. No config keys, dependencies or caches changed.

- refactor: simplify the raw-export path without changing its output: one de-duplicated local `kinds` expression,
  explicit conditional branches for moment selection, descriptive local names, and an extracted Stable Diffusion
  thumbnail helper. The server now uses a typed cancellation protocol, collects outputs once per path, excludes
  `.work` strays from derivatives, and emits a single traceback for a failed job. Tests strengthen the derivative
  and split-mode contracts.

- docs: README, AGENTS and the upgrading notes name 4.0.5 as the current release and describe checkpoint resume,
  `--fresh` and the `skip.caption`/`skip.stt` sidecar contract. The nine-key config schema is unchanged; the CLI gains
  `--fresh` (and `AUTOCLIP_FRESH=1`) and the persistent per-video database replaces the fresh-per-run one described in
  older notes.

## [4.0.4] — 2026-11-21 21:59:43 UTC (tag `v4.0.4`, commit `f564c95`)

- feat: a `raw` clip kind exports one full-length, captioned, audio-enhanced version of the silence-removed source at the original shape, into `raw/{video}/`. Select it with the additive `clips.preset: "raw"` value; the default `both`, all nine config keys, the CLI and the caches are unchanged. `raw` cannot be combined with `clips.ranges` or `--split`. Its duration-scaled memory estimate is kept in a separate single-job render pass, and audio decode/mixing now use one destination buffer instead of several full-length copies.

- fix: captions, clip windows and exported `.srt` files now follow the real timeline of a silence-removed video. Encoded segments are longer than their nominal source spans (CFR frame rounding and AAC padding), so a 30-cut assembly could drift about 3.4 s; the assembler now measures each segment and publishes a monotone measured timeline that the transcript, selection and render stages share. The transcript cache stays nominal, so no cache format, config key, CLI or output layout changed. Old optimizer manifests are rebuilt once (internal schema 2).

- fix: the audio decode loop now type-checks on Python 3.11 as well as 3.12/3.13, where the typeshed accepts `memoryview(ndarray)` directly.

- docs: README, AGENTS and the upgrading notes name 4.0.4 as the current release; historical 4.0.3 references are kept where they describe the earlier release. This release only bumps the version string; no config-file key, CLI option or cache format changed.

## [4.0.3] — 2026-11-21 06:51:08 UTC (tag `v4.0.3`, commit `b5946ef`)

- feat: Whisper now runs inside the silence-removal assembly when that stage rebuilds the source: each bounded 5-minute chunk is transcribed as soon as its FFmpeg segments are committed, with per-chunk playback/source offsets and one resumable `.transcript.partial.jsonl` ledger; a reused assembly, a cached/sidecar/subtitle transcript or a short file keeps the standalone pass. Both paths share one `WhisperSession` implementation and load at most one Whisper model per run; a fused STT failure never aborts the assembly (the run selects on audio only). When a cheaper transcript source wins, the non-fused path in `get_transcript` handles it (it may never reach `transcribe`). No config, cache-format or CLI change.
- test: unit and end-to-end coverage for the fused path, its arming rules, crash/cancel/failure behaviour and complete-partial replay; all new branches covered (the CI matrix's 100 % gate remains authoritative).
- fix: cancellation during transcription now propagates to the caller instead of being swallowed as an audio-only fallback.

- fix: mixed Arabic+Latin captions and titles no longer render as empty boxes. Font lookup now considers every script in
  the text and the whole installed font index; when no single font covers a line, it falls back to a covering font per
  token, drawn in bidi visual order when a covering font is installed (CJK is not bundled). A 95% aggregate gate could
  still accept a Latin-only font for a caption with one Arabic word and paint it as tofu; mixed-script text now requires
  every letter to be covered, both when selecting a font and when choosing the whole-line renderer. The Docker image and
  snap install DejaVu + Noto fonts; other artifacts use OS fonts, and Windows/macOS rendering was not verified here.
- fix: stop passing `multilingual=True` to faster-whisper, which makes it detect the language on every internal window and
  can drift into another language; the language detected on the first chunk is now reused, with a 2 s silence
  hallucination guard. Verified at the call level with stubbed transcription only: no real Whisper inference was run.
- fix: on CPU the engine prefers `medium` only on performance-class machines (8+ cores, 8+ GiB free), otherwise `small`;
  `base` is excluded (measured 0% Arabic), and a CUDA→CPU fallback can no longer silently load a multi-hour CPU model.
  Selection is unit-tested with injected measurements; no model download, GPU or accuracy measurement was performed.
- note: the transcript cache key records the decoding change, so 4.0.2-era transcripts are re-transcribed once; the cache
  format stays 2. The nine config-file keys and CLI are unchanged; this release bumps the version string to 4.0.3.
- docs: README, AGENTS, CHANGELOG and the upgrading notes now name 4.0.3 as the current release; historical 4.0.2
  references are kept where they describe the earlier release.

## [4.0.2] — 2026-11-19 11:35:00 UTC (tag `v4.0.2`)

- feat: **breaking**: the last machine-policy knobs are gone — the `--quality`, `--mode` and `--llm-model` flags, the `AUTOCLIP_QUALITY` / `AUTOCLIP_MODE` / `AUTOCLIP_LLM_MODEL` / `AUTOCLIP_LLM_URL` environment variables, the server's `MAX_CONCURRENT_JOBS` environment variable, and the `RuntimeOverrides.quality` / `.mode` / `.llm_base_url` / `.llm_model` fields in the Python API; the resource-aware engine now measures the machine per run (cores, free RAM) and picks the encode tier (`high`/`medium`/`low`), the performance profile (`performance`/`resources`/`balance`), the local Ollama model (the largest installed model whose on-disk size fits inside half of the free RAM, falling back to the smallest known one; an unreachable server disables the AI helpers) and the server's job ceiling (`min(4, cpus // 2, free_ram / 1.5 GiB)` with a floor of one, derived once per process at the first job and logged as `automation max_concurrent_jobs=N`); the nine config-file keys are unchanged (see `docs/UPGRADING-4.0.2.md`)
- feat: the internal encode profiles are `high`/`medium`/`low` — the `highest` and `lowest` tiers and their five-key beam/fade/download tables are gone; downloads target a 720/480/360 short side respectively
- fix: `skip.llm` is now also a hard stop before the Ollama probe in `generate_title`/`generate_caption`/`llm_rerank`, so a `--skip llm` run never opens a socket to the local server (the failure breaker behaves as before; a regression test pins the hard stop)
- chore: internal machine-tunable constants (`DEFAULT_CPU_PERCENT`, `DEFAULT_MEM_FRACTION`, `DEFAULT_MEMORY_RESERVE_MB`, `DEFAULT_ENCODING_THREADS`, `DEFAULT_TRANSCRIPT_MODELS`, `default_transcript_model`) were deleted in favour of `modes.PROFILES` as the single source of truth; transcription is `large-v3` on CUDA / `small` on the CPU with beam 5/3 by device; the free-memory fit (`fit_whisper_model`) and the failure policy are unchanged (it is now applied on the CUDA→CPU fallback path as well); the diagnostics decision log reports the derived values; the `CACHE_DISK_MB` re-export in `resources.py` was removed (single home in `internal/runtime.py`)
- fix: the local-Ollama probe tolerates a hostile or broken `/api/tags` — NaN/Infinity/absurd sizes degrade to "unknown" instead of crashing the highlights pass, the body is capped at 4 MB, redirects off the probe URL are refused, and the AI helpers no longer hang on an untimed probe; one failed AI call in the HTTP server no longer disables the LLM helpers for every later job of every user (the per-run state is reset per job)
- fix: the wheel now ships `autoclip.core.internal` (the v4.0.1 wheel omitted it; non-editable installs and the v4.0.1-based Docker image crashed at import)
- test: the in-process M1 memory budget is recalibrated (837 MB locally / 1027 MB on CI; the lowest-tier removal quadrupled canvas pixels)
- docs: README/AGENTS/UPGRADING updated for the engine-derived defaults; the breaking removals ship in 4.0.2 (`docs/UPGRADING-4.0.2.md`)
- feat: silence removal is rebuilt around one streaming 16 kHz decode; the same pass produces the 0.5 s loudness track and the kept spans, and the optimizer writes `optimized_<stem>.mp4` from bounded FFmpeg segments with crash-safe manifest resume
- feat: every transcript word and segment, the transcript cache, SQLite rows and `clips.json` now carry both optimized `start`/`end` and source `source_start`/`source_end`; downloaded and sidecar subtitles and `clips.ranges` are remapped to the playback timeline instead of being discarded
- fix: Whisper and the speech denoiser are loaded lazily and released immediately after their phases, with no settable user policy; Stable Diffusion chooses a bounded worker on tight machines and is released after use
- feat: `scenedetect-headless` detects shot boundaries on the optimized video; a selected clip edge may snap to a nearby cut and falls back to the original acoustic edge when the length contract or existing clip boundaries do not allow it
- test: resumable assembly and full partial-cache coverage; `pydub` and `audioop-lts` are gone
- fix: `clips.ranges` are now interpreted in original-source seconds and remapped through the silence removal (previously they addressed the optimized timeline after the re-encode); a range fully inside a removed span is skipped with a warning
- fix: the transcript disk cache format was bumped to 2; entries from older builds re-transcribe once instead of silently reusing playback/source-mismatched times
- ci: **every** push to `main` runs the full pipeline — ci matrix, benchmarks, all five OS builds and both installer smokes — but only the release is version-gated: a commit with an unchanged version builds and publishes nothing; the skip-and-build-nothing-earlier behavior is gone. `ci.yml` no longer fires on main pushes (it would have run the matrix twice; it stays standalone for non-main branches and reusable for build.yml)
- ci: the tag-exists check fails closed — exit 0 means the release tag exists, exit 2 means absent, and any other ls-remote error (or network failure) aborts the release instead of publishing on unchecked state
- ci: the `release` job now `needs: installers` as well as `check` and `build`; it publishes only when both installer smoke tests passed. The smoke covers linux-x64 (install.sh) and windows-x64 (install.ps1) and re-packs the same build output — the published archives are not byte-identical, and macOS/arm64 and the snaps are built but never installed or run
- ci: a snap must land in the release folder — exactly two `.snap` files (linux amd64 + arm64) are asserted before the attestation step, so a missing snap can no longer ship on the strength of the AppImage satisfying the upload check
- ci: the snap is required — both Linux targets fail when snapcraft fails; `appimagetool` is pinned to 1.9.1 with a sha256 check, never the moving `continuous` tag
- ci: `ci.yml` is reusable (`workflow_call`) and is what `build.yml` runs for the release path (the inline duplicate is deleted); pull requests are gated by pr-gate.yml and build.yml now triggers on PRs that touch `ci.yml`/`pr-gate.yml`; check names show as `ci / test (...)`; ci.yml runs the 9-leg matrix once per push or PR
- ci: `Print the coverage gaps` prints the table and calls out total data loss (pytest died before pytest-cov could combine); one `coverage report` pass prints and annotates
- ci: `ci.yml` gained `timeout-minutes: 40`
- test: an autouse fixture pins every test's output root to tmp_path, so no rendering test can touch the platform default root again
- test: the subprocess NDJSON re-entry path is exercised end to end (real child, `--events jsonl`, PYTHONPATH-shadowed whisper stub)
- test: both noisereduce call sites are pinned to serial n_jobs on Windows (joblib/loky spawn pickling) by tests that force os.name; the `# pragma: no cover` markers were removed for these lines now that they are covered
- test: the unit gate test for the release wiring now checks the caller (ci build job) and the callee (ci.yml), and a new test pins pr-gate.yml's matrix to ci.yml's commands so the two copies can not drift silently
- fix: `job_zip_path` is the single home for the cache-zip path (writer, download route, both deleters, test doubles)
- install.sh: SHA256SUMS is verified before extraction and the checksum must be 64 hex; the macOS quarantine strip is now an opt-in via `AUTOCLIP_REMOVE_QUARANTINE=1` — **behavior change: the default now keeps the quarantine**, Gatekeeper asks on first launch (right-click Open, or opt in)
- chore: `requirements-dev.txt` installs `-e .[dev]` (single source); `Makefile install` matches (the `install-dev` alias was folded in); `requirements.txt`'s stale Python floor is corrected to 3.11; the Dockerfile creates the server state directory as root then chowns it to `app`

## [4.0.1] — 2026-11-18 05:42:50 UTC (tag `v4.0.1`, commit `19bf137`)

- ci: coverage gaps print as `::error` annotations on failing legs (awk reads the Cover column), and a real pipeline run is diagnosed on failure
- ci: every failing leg diagnoses the ffmpeg and python environment (which ffmpeg, the bundled imageio-ffmpeg version, python build)
- fix: the corrupt-database read branch in `_db_peak_rss` is covered by a test
- ci: the `[dev]` extra installs the Ollama client the fake-server tests use
- fix: audio denoise runs serially on Windows (noisereduce's spectral gate spawns joblib/loky workers whose bound method cannot un-serialize on spawn-only platforms; every clip carrying audio failed with BrokenProcessPool); POSIX keeps threaded n_jobs
- fix: the coverage gate flagged arcs that exit an `async with` body on the 3.11 legs (coverage's settrace misattributes those exits); ProgressManager.unregister and the download handler's fresh-archive decision now return through traced lines, and the two POSIX-only branches (posix process-group signal, atomic-append unlocked write) now have platform-independent tests
- fix: the FastAPI integration suite runs its pipeline in-process; the subprocess path re-executed autoclip without the stub and tried to download a real faster-whisper model, where anonymous Hugging Face requests get rate-limited on hosted runners
- test: the events-jsonl CLI and session-direct success tests are pinned to tmp_path so they no longer share `.work/talk/autoclip.db` with whatever ran before them; Store's fresh=True unlink crashed Windows with PermissionError (WinError 32)
- ci: all nine matrix legs green on this commit (3 operating systems x 3 pythons); the full release gate (ci matrix + Linux memory benchmarks) passed on the release commit and the OS builds published

- ci: dev tools (pytest, pytest-cov, mypy, ruff) are pinned to the versions this release was verified with; CI installs them fresh and cannot drift underneath it again
- ci: nested if combined (ruff 0.17.5, SIM102)
- ci: the optional Ollama import no longer relies on `type: ignore[assignment]`, which a fresh environment without the `ai` extra reported as unused under strict mypy
- fix: the unsilence re-encode uses MoviePy `method="chain"` instead of `"compose"`; the compose path holds every kept segment in memory (measured ~15 MB per segment — 437 MB at 10 parts, 4.9 GB at 300), so several-hour recordings were OOM-killed; the fix keeps RSS flat (~98 MB) and is ~6x faster
- fix: a broken cgroup v1 "unlimited" CPU quota made `detect_cpu_count` report 1 core (the duplicate `_container_cpu_quota` returned negative quota); detection now delegates to one guarded `cgroup_cpu_quota` and ignores non-positive quotas
- fix: memory-pressure detection paired host `mem_total` with the cgroup-capped `mem_available` (permanent "high pressure" in containers, pinning the cache to 4 MB); the snapshot now treats the cgroup limit as the total
- fix: the render pool `BrokenProcessPool` path dropped a job it had popped for submission; `submit` is guarded and the outer exception path re-queues jobs that were in flight when the pool broke
- fix: progress accounting counts real completions; worker peak RSS is recorded in SQLite (`clips.peak_rss`) and folded into the run's peak report ("peak rss … workers …")
- fix: the admission gate now compares against the same `usable_memory()` the render planner uses, and `notify_oom` no longer leaks across batches (`configure()` clears it)
- fix: `decode_audio` no longer allocates a padded 2x buffer, `frame_db`/`enhance_audio` avoid full-clip resize copies, and `kv_get` refreshes its access time at most every 30 s
- fix: `estimate_render_bytes` raised to match the observed MoviePy+OpenCV behaviour (24 frame buffers, 10 audio copies)
- feat: worker RSS affects the batch: `BatchResult` reports the parent/worker peak (`peak_rss_mb`) and the run summary includes the worker maximum read back from the per-video databases
- feat: `skip.denoise`, `skip.audio_enhance` and `skip.pauses` are wired exactly as documented; the never-implemented `skip.snap` is removed from the schema and the docs
- feat: the server streams uploads to a temporary file and deletes it on failure (no more in-memory buffering of a 1 GiB upload)
- feat: `/api/jobs` refuses new work with 429 when `MAX_PENDING_JOBS` (default 8) is reached instead of queueing forever
- feat: the server hides `/docs`, `/redoc` and `/openapi.json` when auth is enabled; CORS is same-origin by default (no headers at all) and a wildcard origin is served without credentials
- feat: the server fails fast on a partial auth pair and on a non-loopback bind without auth; `AUTH_*` misconfiguration can never silently make the API public
- feat: a WebSocket can authenticate with a single-use 60-second ticket minted by `POST /api/jobs/{id}/ticket` (`?token=` stays for backwards compatibility)
- fix: non-ASCII credentials compare as "wrong" (401), never as an internal error; client-facing job failures report a generic message
- fix: deleting a job also deletes its cached ZIP from `CACHE_DIR` (the lifespan eviction already did)
- feat: the desktop app shows `done:<rc>` markers; a finished run reports "Finished." (or failures) instead of a bare clear
- feat: the Docker image runs as a non-root user; the compose service is loopback-only by default with a read-only root filesystem, all capabilities dropped, `no-new-privileges`, a noexec tmpfs and memory/PID limits
- feat: the five sherpa-onnx speech-enhancement models are verified by SHA256 at download; Stable Diffusion thumbnails pin the model revision
- feat: `tests/memory/` — the opt-in Linux memory-regression suite (`AUTOCLIP_MEMORY_TESTS=1`, `make test-memory`): child-process RSS-tree polling against named, measured budgets (M1-M5, M9); fails when the meter never sampled
- fix: the desktop app no longer aborts when TkinterDnD is installed: tkinterdnd2 calls XInitThreads on X11 builds and hard-aborts the process (xcb assertion, uncatchable by Python); DnD is now probed in a subprocess once per process and the app simply runs without drag-and-drop where the extension cannot load (the Add-videos button is always there); the desktop-app CI legs were crashing the interpreter in AutoclipApp() construction
- fix: the flaky test_main_ranges_are_given_per_clip_kind was a MoviePy temp-file race, not a timing issue: MoviePy derives its temporary audio name from the file name only and places it in the current working directory, so two same-stem clips rendered concurrently (short/talk/x.mp4 and long/talk/x.mp4) raced each other and one lost its temp audio mid-encode (Broken pipe, "No such file or directory" from ffmpeg); the temp audio now gets a unique path next to the output (the unsilence re-encode gets the same treatment); on 4-core machines the test failed in half of the runs, now 8/8 under taskset
- ci: no step in ci.yml, pr-gate.yml or build.yml is ever skipped: every step runs (`if: always()`) and OS differences (Xvfb for Linux) live inside the shell, so a failing lint or type-check no longer masks every check after it; failures report everywhere instead of short-circuiting the pipeline
- ci: the release build only starts after the WHOLE pipeline passes on the commit: a 3-OS x 3-Python matrix running ruff, format, mypy, vulture, deptry and pytest with the 100% branch-coverage gate (the same commands as ci.yml, inlined as the `ci` job) plus the Linux memory-regression benchmarks; any failed leg skips the build and the release, which must be green before `build`/`installers`/`release` run at all. The PR gate runs the benchmarks on Linux too
- fix: restore the `@traced` decorator on `process_video` (a scripted edit had consumed it into the helper above the function; the app pane lost the `[START] process_video` line)

## [4.0.0] — 2026-11-13 11:08:55 UTC (tag `v4.0.0`, commit `bf27517`)

- ci: the binary smoke test builds one short clip via the 4.0 file schema; the old 3.x JSON silently degraded to defaults, produced zero clips, and every build target failed at "Check the binary" before any release was cut
- feat: reduce the config file to nine keys (seven then two: `llm.system_prompt` and `image.prompt`); everything else is derived at run time or passed as a runtime override
- feat: invalid config *values* now warn and fall back to the default instead of aborting the run
- feat: remove the LLM api_key field (Ollama is local and needs no API key)
- feat: the file sets the LLM system prompt (`llm.system_prompt`, default empty = the built-in editor messages) and the Stable Diffusion thumbnail prompt (`image.prompt`)
- feat: Whisper model downloads run automatically on first use; the consent prompt and `consent` option are gone
- feat: every Ollama call has a 180 s timeout and an 8k context window (a server-side overflow silently truncated the prompt before)
- feat: the LLM re-rank constrains the reply with a JSON schema and validates it (scores clamped to 0-10, titles cut to 80 characters, ids outside the candidate list dropped)
- feat: the run asks Ollama once for its model list (`/api/tags`); a missing model disables the AI helpers instead of failing inside every clip
- fix: a worker killed by the OS (out of memory) is no longer counted as finished before the in-process retry runs — progress could over-count otherwise
- fix: `record_job` now folds the current RSS of the process into the peak history; the adaptive budget no longer sees only the synthetic utilization of in-process runs
- feat: the server's upload page previews the final look before processing: one representative frame with the configured layout, caption theme, font, position and a mock caption (with the highlight word) as a PNG; no job is created, nothing is transcribed, the throwaway upload is deleted before the response returns — the file is uploaded twice (preview once, then the job)
- feat: a resource-admission gate in the render pool: before each submission the engine re-checks memory pressure and, when a job is in flight, holds back new submissions until a clip finishes (never starves an idle batch); an OOM-killed worker defers the next submission too
- feat: the engine now reports real peak RSS into its resource history instead of a synthetic 0, so the adaptive CPU budget is fed by measurement, not by threads x workers / cores
- fix: the server sanitises the uploaded filename; a traversing or absolute name no longer writes outside the job folder
- fix: the e2e ladder passes its per-case output folder to the CLI (everything landed in the user's default output folder and polluted shared originals); stale assertions about log format and clip dimensions were replaced with checks derived from the code itself
- feat: the AI helpers share a per-run circuit breaker: one failed Ollama call (timeout, missing model, off-schema reply) disables them for the rest of the run with one log line, so a hung server costs one 180 s stall instead of N — the heuristic result is kept
- chore: the dead EMA helper was removed; the `silence_threshold` runtime decision is labelled accurately; persisted utilization samples are restored on configure()
- refactor: the desktop app lost the unused control kinds and the advanced/visible_when machinery; the option catalogue stays exactly the nine file keys
- feat: a sidecar `.json`/`.srt` next to the video (`<stem>.json` preferred) is the transcript; `--transcript`, `AUTOCLIP_TRANSCRIPT` and `transcript_file` are gone
- feat: downloaded subtitles are fetched for the video's original language; the `subtitles` option is gone
- feat: language for downloads always follows the video's original track
- feat: explicit device selection is removed; GPU use is probed and automatic (no `--device` flag)
- feat: `--offline` is removed; AI is controlled by `--skip llm` and Whisper downloads are automatic
- feat: the proxy is gone entirely (`--proxy`, `AUTOCLIP_PROXY`, `download.proxy`); downloads use the network directly
- feat: `--log-level`, `AUTOCLIP_LOG_LEVEL` and the `logging` key are gone; logging is internal: DEBUG in debug mode (`AUTOCLIP_DEBUG=1`), INFO otherwise
- feat: logging of file and console is always on (no `OFF` level; the internal level suffices)
- feat: `TitleCfg` and `LoggingCfg` are removed; the title overlay is controlled by `--skip title` alone
- feat: `download.platforms.allow`/`deny` are now `download.allow`/`download.deny` (the `FileDownloadCfg` wrapper is gone); the frozen layout is exactly nine keys
- feat: optional Ollama re-ranking, titles and social captions through one serialized AI queue
- feat: optional Stable Diffusion thumbnails (serialized in the same queue; frame JPEG kept otherwise)
- feat: social captions as `<clip>.txt` sidecars and `clips.json` entries
- feat: URL-shape playlist handling (single for watch/shorts/video URLs, all otherwise, capped at 50)
- feat: automatic download format policy (quality tier, direct HTTPS over HLS/DASH, original audio track); at equal quality the least-burdensome bitrate is chosen
- feat: a stalled or failing download no longer costs the video: after the preferred format fails, the downloader tries the next-best candidate(s) (up to two alternates) before giving up; a different candidate reuses its cache when it is already present; the chosen format is logged with its resolution, codec, bitrate and protocol
- feat: automatic silence removal, speech enhancement, captions, titles and thumbnails
- fix: a video without an audio track no longer crashes the transcription stage (it is transcribed-with-skip instead)
- refactor: runtime `Config` keeps every field; `FileConfig` owns the file schema; `RuntimeOverrides` for CLI/env/app/server
- docs: rewrite README/AGENTS/docs for the nine-key schema and the 4.0 upgrade notes
- chore: bump version to 4.0.0

## [2.1.0] — 2026-10-24 14:01:53 +0100 (tag `v2.1.0`, commit `780850e`)

- feat: speech enhancement before transcription and a global device switch
- feat: clip lengths as minimum, recommended and maximum
- fix: probe the encoder with the ffmpeg MoviePy writes with
- feat: validate the config file with Pydantic instead of hand-written checks
- refactor: split the package into `core`, `cli` and `app`, including the desktop app
- fix: the output check follows the run, not a fixed config
- test: reach 100% branch coverage again
- feat: build standalone binaries for Linux, macOS and Windows (x64/arm64)
- chore: run ruff, mypy and the test suite on every commit
- feat: ship the Linux build as an AppImage and a snap
- fix: type-check against the stubs of the oldest supported dependencies
- fix: make the snapcraft recipe valid for core24
- test: pin multilingual in the CPU transcription test
- fix: make desktop app tests independent of host operating system
- Report CI failures as annotations the runner can parse
- Serialise log writes on Windows, where appends are not atomic
- Capture pytest output at the Python level, not the fd level
- Build the check video with the bundled ffmpeg; drop Windows on ARM
- Release on a version bump instead of a tag push
- Resolve the AppImage tool and AppDir before changing directory
- Make the AppImage path fix portable; surface snap failures
- Run snapcraft as root so destructive mode can install its snaps

## [2.1.1] — 2026-10-24 15:09:50 +0100 (tag `v2.1.1`, commit `e827ac8`)

- Detect the language per segment by default

## [2.2.0] — 2026-10-27 12:10:58 +0100 (tag `v2.2.0`, commit `947dadd`)

- Release 2.2.0

## [2.3.0] — 2026-10-29 10:18:05 +0100 (tag `v2.3.0`, commit `fb6c192`)

- Assert the PyAV time base before converting it
- Start from in-memory defaults when no config file exists
- Add unit tests for transcript parsing and version consistency
- Add unit tests for E2E harness and support functions
- Refactor E2E tests and enhance manifest handling
- Implement job management and web interface for video processing
- Fix server test hang and make background work loop-safe
- Refine the HTTP server, download format choice and E2E ladder
- Make server and E2E harness tests platform-independent (Windows CI)
- Remove unused pathlib import in server websocket test

## [3.0.0] — 2026-10-29 21:36:45 +0100 (tag `v3.0.0`, commit `e3b28d2`)

- autoclip 3.0: refactor pipeline, subcommand CLI, direct-call app, packaging/installer

## [3.0.1] — 2026-10-30 07:55:34 +0100 (tag `v3.0.1`, commit `c2beed2`)

- Fix ruff SIM105 / lint in new tests (CI)
- Fix a frozen build without arguments opens the desktop app

## [3.0.2] — 2026-10-30 15:24:44 +0100 (`fix(3.0.2): section 4`, commit `5fe48b6`, merged)

- fix(3.0.2): render, cancel, bundles, transcript, process coverage
- fix(3.0.2): scoped reporter, render progress/cancel, supervision, stdin, doctor, sherpa
- fix(3.0.2): version 3.0.2, CLI help and init errors
- feat: GUI consent dialog and transcript consent config option
- feat(app): bounded resizable panes (20-80%) and taller footer buttons
- feat: vulture and deptry quality gates; finish Whisper fallback packaging
- Add pydub/MoviePy unsilence preprocessing and config option
- Harden worst-case paths: ffmpeg wrapper retries, robust pool shutdown,
  server archive/eviction, whisper download retries
- Reach full coverage; fix lint/mypy/vulture/deptry checks

## [3.0.5] — 2026-11-01 17:53:31 +0100 (commit `c02cdb8`)

- Gracefully fall back when noisereduce is unavailable
- Fix impossible source assertion error type
- Fix HEVC rendering of composited captioned clips
- Decode unsilence audio without ffprobe; fix installer job
- Fix the curl readiness flag in the installer job
- Make the snap build non-blocking and robust

## [3.0.8] — 2026-11-03 12:00:13 +0100 (commit `924d1bf`)

- Add clip processing mode, unsilence-by-default and OS videos output default

## [3.0.9] — 2026-11-03 13:44:29 +0100 (commit `74d2c42`)

- 3.0.9: default half of CPU cores, sequential, lighter OOM-safe renders
- Tests: adapt defaults to half CPUs and coverage

## [3.0.10] — 2026-11-03 18:31:40 +0100 (commit `23cfb77`)

- 3.0.10: logger_decorator by spec + stdout tee to `.log`
- 3.0.10: selected wrapping, v3.0.10 release

## [3.0.11] — 2026-11-05 07:05:09 +0100 (version bump + merged operation decorator)

### Added

- System health logging (`autoclip/core/log.py`) exposing `redact_url`, `safe_path_text`,
  `system_profile` and `health_check`; “system health before X” lines emitted before each
  pipeline stage (input, preprocess/unsilence, transcript, selection, render, package,
  download, application).
- Input metadata, downloader, and output-file metadata logging with paths and sidecars.
- New tests in `tests/unit/test_infra.py::test_log_redaction_helpers` plus updated
  `test_download` assertions for the new output lines.

### Changed

- `batch.py`, `pipeline.py`, `runner.py`, `render.py`, `download.py`, `unsilence.py`,
  `app/session.py` and `cli/__init__.py` now emit safe-path and health lines.
- `batch.py`: per-input `system health before input X/Y` plus verbose per-input logging.
- `log.py`: safe import of `MB` and `cgroup_memory_available` inside `health_check`;
  all error handling uses `LOG`, avoiding undefined names inside `system_profile`.

### Fixed

- `download.py`: redundant cache block removed; correct handling of `cached` early-return.
- `log.py`: exception logging inside `system_profile` now uses the module logger.
- CLI/app `input` logging expanded to show all supplied items with metadata.

### Tests / quality

- Full `pytest` suite passes locally (~940+ tests); `ruff`, format, and `mypy` are all
  clean after the change.
- Coverage remains ≥ 95% (current repository target is 100%).
- Files modified: ~25, 700+ insertions / 100+ deletions vs `main`.
- Unified `logger_decorator` and `traced` into one universal `traced` decorator: direct use or with a label,
  with `[START]` / `[END]` prints and structured `START` / `END` / `FAIL` logging on one path. Removed the
  duplicated decorator stack and updated every call site.
- Every production function (including private helpers) is now wrapped with `traced`; nested calls are
  intentionally not double-logged so the inner tree does not swamp the outer operation's lines.
- `.log` records are flushed and `os.fsync()` is called on the file descriptor before the caller regains
  control, so completed log lines are durable even after a crash.
- New `docs/logging.md`: logging architecture, redaction/privacy rules, durability guarantees and verification
  recipes.
- Release script now expects `CHANGELOG.md`, `README.md`, `AGENTS.md` and `docs/` to be updated together.
- Tests: `test_logging_file_syncs_to_disk` proves the file handler syncs to disk.
