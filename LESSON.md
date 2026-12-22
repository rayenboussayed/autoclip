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

## 2026-12-20 - Qt 6.12 deprecates the filter-invalidation API twice

- **When / trigger:** `QSortFilterProxyModel.invalidateFilter()` raised a `DeprecationWarning`
  under Qt 6.12 (and this repo turns deprecation warnings from its own modules into errors).
- **Why it matters:** the documented replacement `invalidateRowsFilter()` is *also* deprecated in
  6.12; following the first warning blindly lands on a second one.
- **What to solve:** the current protocol, not the first suggested rename.
- **Investigation:**
  1. `dir(QSortFilterProxyModel)` in the installed PySide6 lists `invalidateFilter`,
     `invalidateRowsFilter`, `invalidateColumnsFilter`, `beginFilterChange` and `endFilterChange`.
  2. Qt's release notes (6.9+, hardened in 6.10) present `beginFilterChange()` /
     `endFilterChange(Direction)` as the replacement for all `invalidate*Filter` calls.
- **Root cause:** the invalidation API was redesigned around an explicit begin/end pair so the
  proxy can update persistent indexes correctly.
- **Solution:** set the filter state between `beginFilterChange()` and
  `endFilterChange(QSortFilterProxyModel.Direction.Rows)`.
- **Verification:** `tests/unit/test_app.py` runs with `filterwarnings = error::DeprecationWarning:autoclip`
  and no warning is printed; the proxy filters (search test).
- **Prevention:** when a Qt (or any library) deprecation appears, check `dir()` of the class and the
  release notes for the *latest* API before renaming; never silence the warning.
- **Resources:** https://doc.qt.io/qt-6/qsortfilterproxymodel.html, `autoclip/app/qt/reference.py`.
- **Related / supersedes:** none.

## 2026-12-20 - Qt widget tests in a container without libEGL

- **When / trigger:** `from PySide6.QtWidgets import QApplication` failed with
  `ImportError: libEGL.so.1: cannot open shared object file` although the PySide6 wheel was installed.
- **Why it matters:** the failure is at dynamic-load time, so no Python-level fallback can help,
  and plain `pytest.importorskip("PySide6")` passes (QtCore is fine) while the widget import fails.
- **What to solve:** run the offscreen tests without a full graphics stack, without installing
  system packages.
- **Investigation:**
  1. `ldd` on `libQt6Gui.so.6` showed exactly one missing library: `libEGL.so.1`.
  2. The only EGL on the machine was Chromium's `/usr/lib/chromium/libEGL.so` - a 0-symbol stub
     (`nm -D`), which fails with `undefined symbol: eglQueryString`.
  3. The offscreen platform plugin never creates a GL context, so the loader only needs the
     symbols to resolve.
- **Root cause:** Qt links libEGL even for widget-only apps, and this container ships no Mesa.
- **Solution:** compile a local stub `libEGL.so.1` (functions returning 0) under `/tmp/opencode/qtlibs`
  and run tests with `LD_LIBRARY_PATH=/tmp/opencode/qtlibs QT_QPA_PLATFORM=offscreen`. It is a test
  aid, never a project dependency; real desktops and CI have Mesa.
- **Verification:** `QApplication` starts with `platformName() == "offscreen"` and the full
  `tests/unit/test_app.py` suite passes.
- **Prevention:** guard the widget import with `pytest.skip(allow_module_level=True)` on `ImportError`
  (not just `importorskip("PySide6")`), and keep GUI tests display-free via the offscreen plugin.
- **Resources:** https://doc.qt.io/qt-6/qpa.html, `tests/unit/test_app.py`.
- **Related / supersedes:** supersedes the old headless-Tk notes (Tk is gone).

## 2026-12-21 - Consolidating duplicate helpers: keep the union of the callers' contracts

- **When / trigger:** `split_csv` moved from the app to `core/io.py` and the CLI's `_csv` was
  replaced with it. The app's version split a *string*; the CLI's also split *each element* of a
  repeated option (`["a,b", "c"]` -> `a b c`). Two CLI tests failed in the full suite.
- **Why it matters:** the app tests and the CLI tests each passed in isolation - only the full
  suite (both consumers) exposed it. A "deduplication" that drops one caller's semantics is a
  behaviour change disguised as a refactor.
- **What to solve:** the shared helper must satisfy every former caller, not the first one.
- **Investigation:**
  1. The two failures were located by mapping the progress line's failure positions to the
     collection order (72 results per line x index), then running the two candidate files.
  2. `assert cli._csv(["a,b", " c , ,d "]) == ["a", "b", "c", "d"]` failed with `['a,b', 'c , ,d']`:
     the new implementation treated a sequence as already-tokenised.
- **Root cause:** the app implementation was taken as "the" definition without checking the CLI
  variant's extra behaviour.
- **Solution:** normalise a sequence by joining it with commas first, then run the one string
  parser: `text = values if isinstance(values, str) else ",".join(...)`.
- **Verification:** `tests/unit/test_cli_download.py` (both cases), `tests/unit/test_session_direct.py`
  and `tests/unit/test_app.py` pass.
- **Prevention:** before replacing a duplicated helper, diff the implementations call site by call
  site and keep the union; move the callers' existing tests with it.
- **Resources:** `autoclip/core/io.py`, `tests/unit/test_cli_download.py`.
- **Related / supersedes:** none.

## 2026-12-21 - Never pipe a quality gate through `tail`

- **When / trigger:** a full pytest run was started as `pytest -q -n 8 2>&1 | tail -45` to keep the output small.
  The run completed (the loky shutdown warnings proved it), but the summary and the exit code were lost:
  the pipeline's exit status was `tail`'s 0, and the last 45 lines were all warnings.
- **Why it matters:** a gate whose result cannot be read is not a gate - the whole 10-minute run had to be repeated.
- **What to solve:** keep the complete log and the real exit code, then read the summary out of the log.
- **Investigation:**
  1. The background result showed only `resource_tracker` warnings.
  2. `tail` had discarded everything before them, and the shell reports the last pipeline stage.
- **Root cause:** output filtering was applied to the stream that carries the verdict.
- **Solution:** run `pytest ... > gate.log 2>&1; echo EXIT=$? >> gate.log`, then grep the log for the summary.
- **Verification:** the rerun's log ends with `EXIT=0` and the coverage table.
- **Prevention:** never filter or truncate a gate's output; filter the *log file* afterwards.
- **Resources:** none.
- **Related / supersedes:** none.

## 2026-12-21 - `pgrep -f <pattern>` matches the shell command doing the check

- **When / trigger:** repeated `pgrep -f "python -m pytest -q"` liveness checks printed `[gate alive]` long
  after the gate process had died - the checking shell's own command line contained the pattern.
- **Why it matters:** it turned a dead job into "still running" for many turns, and the buffered log looked plausible.
- **What to solve:** a liveness check that can only match the target.
- **Investigation:**
  1. `ps -o ... -p $(pgrep -f ...)` showed the shell doing the check, not pytest.
  2. Filtering `ps` by `comm == "python"` (not just the argument text) listed no process: the gate was gone.
- **Root cause:** `-f` matches the full command line of every process, including the checker's.
- **Solution:** match the executable (`pgrep -x`) or filter `ps` on the process name, and check CPU time to
  tell "working" from "hung".
- **Verification:** `ps -eo ... | awk '$6=="python" && /pytest/'` returned nothing while the log was stale.
- **Prevention:** in a watcher script, assemble the pattern at runtime so its own command line cannot match
  (as `after_gate.sh` does).
- **Resources:** `pgrep(1)`.
- **Related / supersedes:** none.

## 2026-12-21 - A picked mobile file is not a path

- **When / trigger:** the mobile thin client took `QFileDialog.getOpenFileName`'s result and handed it to
  `Path(...)` and `open()`; on a phone the picker returns a `content://` URI (Android) or a
  security-scoped URL (iOS) and the upload would fail on the first real device.
- **Why it matters:** it works perfectly on the desktop, so no local test caught it - the failure only
  exists on the platform the app is for.
- **What to solve:** treat the picker result as an opaque URI, not a filesystem path.
- **Investigation:**
  1. Read Qt's Android/iOS platform file dialog sources: both return URIs and grant access to exactly
     that document, not to a path.
  2. Checked the file APIs: Python's `open()` cannot read a content URI; Qt's `QFile` can (the Android
     content file engine, the iOS security-scoped engine).
  3. Checked the grant lifetime: the access may end when the dialog closes, so the file must be copied
     while it is open.
- **Root cause:** the desktop assumption "a user-picked file has a path" is false on mobile.
- **Solution:** `copy_to_storage()` streams the pick with `QFile` into the app's own storage (in chunks,
  never whole) and the rest of the app only ever sees that real path; saving goes the other way through
  `QFile` to the URI the save dialog returns.
- **Verification:** `tests/unit/test_mobile_window.py` covers the copy/export paths (including short
  writes and a failed commit); the URI engines themselves are not available off-device.
- **Prevention:** for anything that runs on a phone, check the API against the mobile platform notes
  before trusting the desktop behaviour.
- **Resources:** Qt platform notes for Android and iOS, `QFile` documentation, the runtime research in
  `docs/mobile.md`.
- **Related / supersedes:** none.

## 2026-12-21 - A config file named like the video is a sidecar transcript

- **When / trigger:** the frozen-binary smoke test wrote `build-check.json` (a config) next to
  `build-check.mp4`, then rendered it; the run logged "the sidecar transcript 'build-check.json' cannot
  be used (KeyError: 'segments')" and fell back to Whisper - a model download on every CI run.
- **Why it matters:** the sidecar rule is `<stem>.json` next to the video, so any JSON sharing the
  video's stem is read as a transcript. It is a silent fallback, not an error, so the smoke kept passing
  while doing much more work than intended.
- **What to solve:** name scratch files so they cannot collide, and make the smoke not need STT at all.
- **Investigation:**
  1. Reproduced locally: the render tried the config as a transcript, then refused Whisper for low RAM.
  2. `--skip stt` on a ranges run still renders: a ranges config needs no transcript.
- **Root cause:** a generic file name (`build-check`) for two different roles.
- **Solution:** `build-config.json` for the config, and `--skip stt` in the smoke run.
- **Verification:** the frozen binary rendered two clips with `--skip stt` (exit 0).
- **Prevention:** never name a helper file after the media it accompanies; pass `--skip stt` when a smoke
  run does not test transcription.
- **Resources:** `AGENTS.md` invariant 15 (subtitle precedence).
- **Related / supersedes:** none.
