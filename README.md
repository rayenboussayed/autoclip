# autoclip

Cut long videos into the best **short** and **long** clips (TikTok / Reels / Shorts and YouTube-style highlights). Every completed non-split run also exports the silence-removed source into `raw/{video}/`: a captioned render (subject to `skip.*`) and an uncaptioned copy of the optimized source, whose `.srt` carries one cue per transcript segment when a transcript is available.
Free, local, one command. Runs on **Linux, macOS and Windows** (Python 3.12+). No system ffmpeg needed.

```bash
pip install -r requirements.txt
pip install -U "Pillow>=12.3"          # security fixes; MoviePy's "<12" pin is only conservative (CI tests both)
python -m autoclip --init config.json  # starter config (seven keys; --init-full writes all nine)
python -m autoclip config.json         # or: autoclip config.json  (after `pip install -e .`)
python -m autoclip                     # no config: ./input.mp4 with the built-in defaults
python -m autoclip.app                 # the desktop app (same options, explained)
```

## The desktop app

`python -m autoclip.app` opens a native window (Qt Widgets, the look of your system) with **every option of
the config file**:

- four config tabs - *Videos*, *Clips*, *Download*, *AI* - each option with a one-line summary under it,
  plus a runtime output-folder control that is never written to the config file;
- a details panel that explains the option you clicked: **what** it does, **why** you would change
  it and **when** it is the right moment;
- *All options...* opens the same explanations in a searchable list;
- *Run* writes the config and starts the pipeline (the log appears in the window), *Stop* ends it;
  *Save config*, *Load config...* and *Reset* work on the config file;
- the config file lives in the usual per-OS folder (Linux `~/.config/autoclip/config.json`,
  macOS `~/Library/Application Support/autoclip/config.json`, Windows `%APPDATA%\autoclip\config.json`);
  a missing file is fine - the built-in defaults are kept in memory (no dialog, nothing written) until
  you press *Save config*, *Save as...* or *Run*; a broken config resets the form to the defaults
  without overwriting the file;
- drag video files onto the **Videos** list to add them (native Qt drag and drop; the
  *Add videos...* button does the same), and drag the dividers: no pane can be collapsed
  away and every pane keeps a usable minimum height;
- *Copy error* and *Copy log* in the log header put the last error (or the whole log) on the clipboard;
- `AUTOCLIP_DEBUG=1` makes an unexpected window error print its traceback and exit with status 1,
  so a test fails (the default shows the error in a dialog and the window keeps running).

The app and the command line share the same engine and the same config file - what the window builds
is exactly what `python -m autoclip config.json` would run.

## Output layout

```
{output_dir}/
  short/{video}/   {video}_{scene}_{nn}_{start}s.mp4 + .jpg cover + .srt, clips.json     (9:16, 20-60 s by default)
  long/{video}/    same, for the long clips                                               (16:9, 3-10 min by default)
  raw/{video}/     every completed non-split run: {video}_raw_01_0s.mp4 (captioned render
                   + .jpg cover + .srt caption cues) and {video}_raw_01_0s_uncaptioned.mp4
                   (plain copy of the optimized source) + a full-transcript .srt when a
                   transcript exists; clips.json lists the captioned clip                          (original shape)
  logs/            autoclip_<timestamp>.log
  .work/{video}/   autoclip.db (persists a checkpoint of finished stages and clips), the transcript cache and its .partial.jsonl resume file, the optimized source
  .work/downloads/ originals downloaded from URLs (reused by later runs)
```

Every `clips.json` row carries `start`/`end` for the processed timeline and `source_start`/`source_end` for the
original input file. `trimmed` remains the length after pause/filler cuts. A short or long kind that is not requested (or finds nothing) gets no folder; `raw/{video}/` is the exception - every completed non-split run exports it, whatever the preset (a cancelled run can stop before the export). The captioned file is a full render with burned-in cues (subject to `skip.*`, and still pause/filler-trimmed); the `_uncaptioned` sibling is a byte-for-byte copy of the optimized (silence-removed) source, so it can be slightly longer. When a transcript exists, the copy's SRT contains one cue per segment on that file's timeline; without one (or with `--skip stt`) no sidecar is written. Several videos share the same `short/`, `long/` and `raw/` folders. A *relative* `output_dir` is resolved against the current working
directory - not against the config file - so the output folder is independent of where your config lives. An absolute `output_dir`
(or the default `~/Videos/clips`) is used as-is.

## Models and caches

Nothing is downloaded twice on purpose:

* **Whisper models** live in the normal HuggingFace cache. The model is downloaded automatically on first use
  (or prefetched with `autoclip models pull`).
* **The speech enhancement model (sherpa ONNX)** is kept in `~/.cache/autoclip/models` (on Linux; the platform's cache folder
  everywhere else) and is shared by every output folder, so changing the output location no longer re-downloads it.
* **Transcripts** are cached per video in `{output_dir}/.work/{video}/{video}.transcript.json` and reused while input, model,
  language and settings agree; a stale cache is re-transcribed.
* **Downloaded originals** plus a small `autoclip-cache.json` in the originals folder make a second identical run (same URL
  and settings) succeed **without a single network call** - the originals are reused.
* **Caption sprites** are pre-rendered once per word and cached compressed (RAM LRU over SQLite), so re-runs are instant.

## Configuration

The config file has **nine keys**. Everything else is a runtime override (command-line flag or environment
variable) or derived automatically.

```json
{
  "input": ["talks/*.mp4", "https://www.youtube.com/watch?v=dQw4w9WgXcQ"],
  "clips": {
    "preset": "both",
    "scenes": "best",
    "keywords": [],
    "ranges": []
  },
  "download": {
    "allow": ["@popular"],
    "deny": []
  }
}
```

| Key | What it controls |
|---|---|
| `input` | videos, globs or http(s) URLs |
| `clips.preset` | `both`, `shorts`, `long` or `raw` - which clip families to render; `raw/{video}/` is written on every completed non-split run regardless |
| `clips.scenes` | `best`, a list, or `all` - the scene types to pick moments for |
| `clips.keywords` | words or phrases that boost a moment |
| `clips.ranges` | exact cuts (`"00:01:00-00:01:45"`) in original-source seconds, one per line (remapped through silence removal; missing spans are skipped with a warning) |
| `download.allow` | extractor families or groups (`@popular`, …) that may be downloaded |
| `download.deny` | families that are never downloaded, even when an allow entry covers them |
| `llm.system_prompt` | the system message of the local LLM (moment ranking, titles, captions); empty keeps the built-in editor messages |
| `image.prompt` | the Stable Diffusion prompt of every AI thumbnail |

The built-in clip profiles are fixed: **short** = 20-60 s at 9:16, **long** = 3-10 min at 16:9, **raw** = one
whole-source file at the original shape. Every completed non-split run also writes `raw/{video}/` with a captioned
full render and an uncaptioned copy of the silence-removed source (plus its full-transcript `.srt` when one exists),
so the `raw` preset only changes which *other* folders appear. Use `clips.ranges` or `--split` for other shapes; the `raw`
preset is mutually exclusive with both, but the always-on raw export still accompanies a `clips.ranges` run. The
global `skip.*` settings still apply within the captioned render. `clips.scenes` is `"all"`, one type, or a list: `best attractive exciting funny sad
emotional inspiring calm educational controversial`.

Runtime overrides (flags win over environment variables):

| Flag | Env var | What it does |
|---|---|---|
| `--output-dir DIR` | `AUTOCLIP_OUTPUT_DIR` | output folder |
| `--cookies BROWSER\|FILE` | `AUTOCLIP_COOKIES` | cookies for downloads |
| `--skip NAME` | `AUTOCLIP_SKIP` | skip pipeline steps (comma separated) |
| `--allow a,b` | — | platforms/@groups to permit (overrides `download.allow`) |
| `--deny c` | — | platforms/@groups to refuse (overrides `download.deny`) |
| `--split` | — | cut the video into equal 600 s parts |
| `--fresh` | — | ignore the saved checkpoint and redo the whole run |

A restarted run resumes from `{output_dir}/.work/{video}/autoclip.db`: finished stages, stored transcript and
already-rendered clips are reused, so an interrupted batch continues instead of starting over. A changed source
or setting starts fresh automatically; `--fresh` forces it. Env values apply first; an explicit flag always wins. `--init` writes a seven-key starter; `--init-full` writes every option with its default.
There is deliberately **no** flag for encode quality, machine mode or the LLM model: the engine measures the
machine and the local server and picks them itself (see *Media quality*, *Performance mode* and *AI*).

A wrong *type* or an unknown key is still fatal (`ConfigError`). A wrong *value* warns
(`config: invalid value for <path>; falling back to default`) and uses the field default, so a typo in one option no
longer aborts the run. Keys starting with `_` are ignored, so `"_comment"` entries are fine. Removed keys from 3.x
warn and are ignored (see `docs/UPGRADING-4.0.md`).

See `docs/options-reference.md` for the generated reference of the nine keys.

## Short, long and raw clips, scene types

```json
{
  "input": ["talks/*.mp4", "interview.mov"],
  "clips": {"preset": "both", "scenes": "all", "keywords": [], "ranges": []}
}
```

* `scenes` is `"all"`, one type, or a list. **Every scene type gets its own clips** (`count` is per scene type and per
  kind), so `"all"` with the default counts (5 short, 2 long per scene type) can produce up to 50 short and 20 long
  clips. Within a kind a moment picked for one scene is never reused under another label; short and long are selected
  independently, so the same content may appear in both. Scenes pick in the order listed, so in a short video the later
  ones may find fewer free moments than `count`.
* Each kind has its own length range, count and `aspect` (`9:16`, `1:1`, `4:5`, `16:9`, `original`).
  If a video is too short for a kind (e.g. 2-minute video, long clips from 3 minutes) that kind is skipped with a warning.
* **The length of a clip is `clip(minimum, maximum)`:** `min_seconds` is a hard floor (the pause removal gives cuts back
  rather than going below it), `max_seconds` is a hard ceiling (padding around the cut cannot push it over).
* `clips.ranges` cuts your own ranges (scene type `custom`), applies to the `short` and `long` kinds; `--split` cuts equal
  600 s parts into `long/{video}/` and cannot be combined with `clips.ranges`. The `raw` preset is mutually exclusive
  with both. Independently of the preset, every non-split run also writes `raw/{video}/`: the captioned full render,
  an `_uncaptioned` copy of the silence-removed source and a full-transcript `.srt`. `--split` is a pure stream-copy
  mode with no transcript, so it is the one run that does not produce this folder.
* `input` is a path, a glob or a list. One broken video or clip never stops the batch. Exit status: `0` all done,
  `1` something failed, `2` bad configuration. A transcript is picked up from a sidecar `.json`/`.srt` next to each video.

## Downloading URLs (YouTube, TikTok, Vimeo, ...)

`input` accepts **http(s) URLs next to files and globs**. A URL is downloaded with
[yt-dlp](https://github.com/yt-dlp/yt-dlp) (installed with autoclip) and then goes through exactly the
same pipeline as a local file:

```json
{
  "input": ["talks/*.mp4", "https://www.youtube.com/watch?v=dQw4w9WgXcQ"],
  "download": {"allow": ["@popular", "vimeo"], "deny": ["tiktok"]}
}
```

* **Quality and format are automatic**: the download short side follows the engine-chosen output quality
  (720/480/360 for high/medium/low). A direct HTTP(S) format beats an HLS/DASH variant with the same quality and fps (the
  segmented one reports an inflated bitrate and throttles badly), and the video's original audio track is kept over a
  higher-bitrate dub. Cookies (`--cookies`/`AUTOCLIP_COOKIES`) are a runtime-only choice; downloads use the network directly (there is no proxy option).
* **Originals** are kept in `{output_dir}/.work/downloads/` and reused by later runs; the clip folders stay clips-only.
  The output name is `<title> [<video id>]`, and a time range adds `[<start>-<end>]`.
* **Resilience:** if the chosen format stalls or fails to download, the downloader tries the next-best candidate(s)
  (at most two alternates, then the video is reported failed). A different candidate is reused from the cache when it is
  already there; the chosen format is logged with its resolution, codec, bitrate and protocol.
* **Platform policy:** `download.allow` / `download.deny` hold extractor families (`youtube`, `tiktok`, `vimeo`, ...) or
  groups. `deny` wins, the default allow list is `@popular`, and the `generic` family (any web page with a video) is only
  used when it is named - so a random link is refused before a request is made. Built-in groups are `@popular`,
  `@social`, `@video` and `@all`; name families or groups directly in allow/deny (there is no `groups` file key).
* **Playlists:** a URL whose shape names a list (channel/playlist/album) downloads every entry up to 50; a watch URL stays
  single. Metadata sidecars (`.info.json`, thumbnail, description) are always written next to the original.
* **Security:** only `http(s)` URLs with a host are accepted for downloads; `file:`, `ftp:` and similar schemes are refused
  before yt-dlp runs. A cookies file must be a readable regular file; browser names (`chrome`, `firefox`, ...) are still
  accepted. Server `OUTPUT_DIR`/`CACHE_DIR` values must be absolute paths without `..` components, and a user config cannot
  override `input` or `output_dir`.
* **Subtitles:** the video's original track is downloaded (a manual track is preferred; automatic captions are used
  when there is no manual one). A downloaded subtitle is used when it exists. A sidecar transcript (`<video-stem>.json`
  preferred over `<video-stem>.srt`) next to the video always wins.
* **Command line:** without a config file the built-in defaults run `./input.mp4` (a missing file is reported with a hint,
  exit status 2, and nothing is written); `--download-only config.json` downloads the URLs and stops; `--formats URL`
  prints every available format and the one autoclip would choose (no config file needed); `--platforms [URL]` prints the
  allow/deny policy and where a URL would go; `--allow a,b` and `--deny c` override the loaded lists for one run.
  Inspection modes create no folders and configure no logging. A run with only local files never imports yt-dlp and makes
  no network request beyond the one-time Whisper model download on the first transcribing run.

## AI (optional, local)

All local LLM calls and Stable Diffusion thumbnails go through one
process-wide lock, so even on a `performance` profile they never run concurrently. A missing backend is logged and skipped,
never fatal; the clips keep their heuristic result. The Ollama helpers need the `ai` extra (`pip install "autoclip[ai]"`);
without the `ollama` package they are disabled and the clips keep their heuristic result.

* The engine picks the Ollama model by itself: at the first AI call of the run autoclip asks the local server for its
  model list (`/api/tags`, cached once per process) and uses the largest installed model whose on-disk size fits inside
  half of the free RAM, falling back to the smallest known one (alphabetical-first when no sizes are reported). There is
  no setting for the model or the server URL - a local Ollama at `http://localhost:11434` is used automatically. When the
  server is unreachable or lists no models, the AI helpers are off for the run and the clips keep their heuristic result.
* Every Ollama call is made with a 180 s request timeout and an 8k context window (the server default can be as low
  as 4096, and an overflow silently truncates the prompt); the temperature is 0. Re-rank replies are constrained with
  a JSON schema and validated: scores are clamped to 0-10, titles are cut to 80 characters, ids outside the candidate
  list are ignored, duplicate ids keep the first and non-finite scores are dropped; an invalid reply falls back to the
  heuristic ranking, and a partial one keeps the heuristic rank for the candidates the model did not rate (they never
  get a made-up score).
* With an LLM available, highlight moments get re-rank scores, generated titles and social captions; long clips get
  heuristic titles otherwise (short clips stay title-less without a model). Captions are written as `<clip>.txt`
  sidecars when non-empty.
* Stable Diffusion thumbnails replace the frame JPEG only when `torch`/`diffusers` are installed (the weights download
  from Hugging Face on first use); otherwise the frame JPEG is kept.
* `llm.system_prompt` (file) replaces the system message of every LLM call for your house style or rating rubric
  (empty keeps the built-in editor messages); `image.prompt` (file) sets the Stable Diffusion prompt of the AI thumbnails.
* `--skip llm` skips every Ollama call. Whisper model downloads are automatic; `--skip stt` avoids Whisper entirely (a sidecar, downloaded or cached transcript is used instead).
* `--skip caption` only stops the burn-in: text is still transcribed and written as a `.srt` beside every clip in
  `short/`, `long/` and `raw/` (the uncaptioned raw copy gets the full transcript). `--skip stt` is the only way to
  suppress transcription, and then no `.srt` sidecar is written at all.

## Automatic resource use

The engine watches its own headroom and degrades gracefully instead of dying:

* The render pool re-checks memory **before every submission**; when another clip is already in flight and RAM
  is tight (or an OOM was seen), the next submission waits until a clip finishes. An idle pool always starts the
  batch - no machine configuration can deadlock the run.
* Once an Ollama call fails (timeout, missing model, off-schema reply), the AI helpers are switched off for the
  rest of the run with one log line; the heuristic result is kept.
* The resource history (peak RSS, CPU) feeds the adaptive CPU budget, so the engine gets quieter or louder on its
  own as the machine's condition changes - see the `automation ...` log lines and `AUTOCLIP_DEBUG=1` for the details.

## HTTP server (optional)

The same pipeline runs as a small FastAPI service for a web front end or another program: upload a
video, follow the steps over a WebSocket, then download a ZIP with the clips, their `.srt`/`.jpg`
sidecars and every `clips.json` (relative paths mirror the output folder, so the two indexes of a
short and a long clip do not collide). The service calls the pipeline stages one by one (probe,
transcript, selection, render) so progress is visible while the job runs; it is stateless apart from
the render cache on disk.

The upload page offers a **Preview**: it takes one representative frame of the video and renders it
with the captions and layout your config would use (a mock sentence, highlighted word, the configured
font, theme and position — never a Whisper call and never the real clip), so you can see the look
before committing to the run. The preview uploads the file once more and the PNG is discarded after
the response; nothing is written to the output folder and no job is created. A preview is an
illustration — real captions follow the transcript and the cut.

```bash
pip install -e ".[server]"
python -m autoclip.server              # http://127.0.0.1:8000/view/  (HTML) and /docs (OpenAPI)
# or
docker compose up --build
```

| endpoint | what it does |
| --- | --- |
| `GET /view/` | the HTML upload page (Jinja2 + HTMX + DaisyUI) |
| `GET /view/jobs/{job_id}` | the job page with progress and the clip links |
| `POST /api/jobs` | multipart upload: `file` plus an optional `config_json` string or `config` JSON file |
| `POST /api/preview` | one frame with the configured layout/captions, mock text; no job created, nothing transcribed |
| `GET /api/jobs/{job_id}` | state (`queued`/`running`/`completed`/`failed`/`cancelled`), step, percent, error, outputs |
| `POST /api/jobs/{job_id}/ticket` | mint a short-lived, single-use WebSocket ticket (preferred over `?token=`) |
| `GET /api/jobs/{job_id}/download` | a ZIP of the finished clips and their sidecars |
| `DELETE /api/jobs/{job_id}` | remove the job and its files |
| `WS /api/jobs/{job_id}/ws` | the current snapshot, then every step/percent update (plus keepalive frames); auth via `?ticket=` or `?token=` (ticket preferred) |

The uploaded config keeps only the nine keys; `input` and `output_dir` are always overridden because the server owns
the uploaded file and the job folder. The defaults are the same as the command line - notably the download short side
follows the engine-chosen output quality (`high` on a normal machine), source fps and the never-enlarged canvas - so a
server job produces good clips without any tuning.

| environment variable | default | meaning |
| --- | --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | where uvicorn listens; set `HOST` to `0.0.0.0` and configure both `AUTH_*` to serve the API on the network |
| `MAX_FILE_SIZE` | `1073741824` (1 GiB) | larger uploads get HTTP 413 (the optional config file / `config_json` is capped at 1 MiB regardless) |
| `MAX_PENDING_JOBS` | `8` | queued-and-running cap; excess POSTs get HTTP 429 |
| `CORS_ALLOW_ORIGINS` | `""` | comma-separated browser origins; empty = same-origin only; `*` allowed but without credentials |
| `OUTPUT_DIR` / `CACHE_DIR` | `.server/outputs` / `.server/cache` | jobs, work folders and ZIPs |
| `JOB_TTL_SECONDS` | `3600` | expired jobs are evicted in the background |
| `AUTOCLIP_SERVER_INPROCESS` | unset | test-only: the pipeline runs in the server process instead of re-entering `python -m autoclip`; never set this in production |
| `AUTH_USERNAME` / `AUTH_PASSWORD` | empty | HTTP Basic auth **only when both are set**; otherwise the API is public |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | empty | export OpenTelemetry spans to a collector (none are exported when unset) |

The number of jobs the server renders at once is **derived from the machine** (one job per two cores and per ~1.5 GiB of
free RAM, at most four, and never less than one) at the first job; it is logged as `automation max_concurrent_jobs=N`.
It cannot be configured directly - bound it with the deployment's memory/CPU limit instead (e.g. `MEM_LIMIT` in
`docker-compose.yml`); `MAX_PENDING_JOBS` remains the explicit queue cap.

If auth is enabled, connect the WebSocket with a `?ticket=` issued by `POST /api/jobs/{job_id}/ticket`
(short-lived, single-use; preferred) or `?token=<user>:<password>` (kept for backwards compatibility, put
the server behind HTTPS when it is reachable from outside — `?token=` prints the credentials in your access
logs). `docker-compose.yml` mounts two named volumes, binds the container to the loopback interface only by
default, and reads the same variables. To expose the API on the network, set `HOST` to a LAN IP or `0.0.0.0`
and configure both `AUTH_USERNAME` and `AUTH_PASSWORD` — without them, the server refuses to start.

## The mobile app (Android and iOS)

The engine cannot run on a phone - ctranslate2, OpenCV and torch have no mobile wheels, and moviepy needs
`subprocess`, which Android and iOS forbid - so the mobile product is a **thin client of the HTTP server**:
pick a video, upload it, follow the job, download the ZIP with the clips. It lives in `mobile/` and
depends on PySide6 and the standard library only; the server does all the work.

```bash
python mobile/main.py        # the same window runs on the desktop (needs the gui extra)
```

The server address (and optional HTTP Basic credentials) is typed in the window and remembered between
launches; the password never is. The server must listen on an address the phone can reach
(`HOST=0.0.0.0`) and, for anything but loopback, both auth variables - see `docs/mobile.md`.
`http` works but sends the video and the password unencrypted; the client verifies TLS certificates with
`https`. The picked video is copied into the app's own storage first, because Android hands back
`content://` URIs and iOS security-scoped URLs that a plain file path cannot read.

`.github/workflows/mobile.yml` builds both packages in CI - an **Android APK**
(`pyside6-android-deploy` on Ubuntu, JDK 17 + Android SDK + NDK r28c) and an **iOS simulator app**
(`pyside6-ios-deploy` then an unsigned `xcodebuild` on a macOS runner). Both jobs have passed on
GitHub runners, and a release run builds them too: `build.yml` calls the reusable workflow and the
release carries the APK and `autoclip-ios-simulator.zip` next to the desktop packages. Neither
package was built in this environment; see `docs/mobile.md` for the details, the limits and what CI
does not verify (a device install, signing, App Store distribution).

## Where the work runs

The GPU is used automatically when there is one and it really works (probed by encoding a test clip; NVENC/QSV/AMF/VideoToolbox,
transcriber with CUDA). Otherwise everything runs on the CPU and the log says so. A `GPU` you cannot really use is never selected.

On the CPU the transcriber is much slower: `large-v3` needs roughly ten times the time of `small`, so the engine uses
`large-v3` on CUDA and, on the CPU, `medium` only on an ample machine (at least 8 cores and 8 GiB free), otherwise `small`.
A model that does not fit into the free RAM is replaced by a smaller one; the broken `base` model is never picked.

## Media quality (chosen by the engine)

autoclip measures the machine once per run (cores, free RAM) and picks the encode tier - there is no setting for it:

| value | resolution vs 1080 short side | frame rate | audio |
| --- | --- | --- | --- |
| `high` | 80% | source | 192 kbps AAC |
| `medium` | 60% | capped at 30 fps | 128 kbps AAC |
| `low` | 40% | capped at 24 fps | 96 kbps AAC |

`high` (the default since 4.0) is used by any normal desktop (4+ cores and ≥ 3 GiB free RAM); weaker machines are stepped
down to `medium` (2 cores, ≥ 2 GiB) and then `low`. A GPU only affects speed, never the tier or the picture. The chosen
level also selects CPU/GPU encoder arguments; there are no knobs for CRF, FFmpeg presets, bitrates or frame rates.
Dimensions are rounded to even numbers and the source is never enlarged.

## GPU acceleration (automatic, with CPU fallback)

The encoder is used only if ffmpeg can **actually encode a test clip with it on this machine** (ffmpeg builds list
encoders such as `h264_nvenc` even on computers without that GPU); otherwise libx264 on the CPU is used and the log says so.
* GPU workers are capped at 3 (consumer GPUs limit simultaneous encode sessions).
* Transcription uses the GPU too when CUDA is available. A GPU that fails mid-file (missing cuBLAS, out of memory, ...) is
  retried on the CPU for that chunk; if the CPU also fails the step is skipped and logged ("transcription skipped (...):
  selecting on audio only; captions and titles need a transcript") instead of aborting the run. Voice-activity detection is
  retried without VAD when its model is unavailable.
* Only the **encode** step is on the GPU: decoding and compositing (captions, blur, layout) stay on the CPU, so expect a
  speed-up in encoding, not a 10x end-to-end gain.

## Very long videos

The transcript is produced in **5-minute chunks of the audio that is kept** after silence removal. When silence removal actually rebuilds the source, Whisper runs **inside that assembly**: each chunk is transcribed as soon as its bounded FFmpeg segments are committed, using the same ≤300 s grouping as the standalone pass and the same per-chunk playback/source offsets. Otherwise (a short video, a reused optimized file, or a cached/sidecar/subtitle transcript) the standalone pass produces the same result. The language is detected once and reused. Neither the denoiser nor Whisper ever holds more than one chunk in memory, so a 3-hour file does not need 3 hours of audio at once. Selection stays **global**, so a clip is never cut at a chunk edge and a long clip may be longer than a chunk. Very short videos are transcribed in a single pass; chunking is not user-tunable.

## Silence removal and scene boundaries (automatic)

Silence removal is always attempted before processing. The audio is scanned once in 16 kHz chunks to produce the
0.5-second loudness track and the non-silent spans. When the removable time clears the gate, only those spans are
encoded through the voice pipeline and concatenated to `{output}/.work/{stem}/optimized_{stem}.mp4`; if the source has too
little silence to be worth another encode, the original remains the source. The optimizer can resume committed video
segments after a crash and publishes both source and optimized timestamps in `clips.json`, the transcript cache and the
SQLite rows. When the assembly runs, it also transcribes each finished 5-minute chunk and records progress in a
`<stem>.transcript.partial.jsonl` next to the cache; a crash resumes both the committed segments and the unfinished
transcript chunks. Sidecar and downloaded subtitles are remapped to the playback timeline instead of being discarded.
Encoded segments are a little longer than their nominal spans (frame rounding and AAC padding), so the assembler measures
each one and publishes a monotone measured timeline; transcripts stay cached on the nominal clock and are translated once
when they enter SQLite, keeping captions, clip windows and exported `.srt` files locked to the real video.

After the optimized video exists, visible cuts are detected with PySceneDetect. A selected clip edge may move outward
to a cut within 2 seconds (a start only earlier, an end only later, bounded by the neighbouring sentence) when the
length contract remains valid; the ordinary caption, timing and rendering paths otherwise stay unchanged. The default detector is `scenedetect-headless` with `AdaptiveDetector`, so the same behavior is
available on headless Linux runners.

## Clear speech for the transcriber (on by default)

Before the audio is transcribed it is **enhanced**, so the ASR model hears clear words instead of room noise,
keyboard clicks or hum. Enhancement is automatic:

* `sherpa` (small ONNX denoiser, downloaded once on first use and SHA-256-verified) enhances the transcription audio;
  `gtcrn` is the fastest model, `dpdfnet8` the best. If the package or the model is unavailable the run transcribes
  the untouched audio instead. The clip audio, when it is denoised at all, uses `noisereduce` (spectral gating, no model).
* **Denoising only helps when there is noise.** A clean recording is damaged by it and the ASR model then drifts into
  the wrong language, so every chunk is measured first and left alone when it is clean enough.
* Enhancement is part of the transcript cache key: changing it re-transcribes the video. The cache format is unchanged,
  but the key now records detect-once decoding and the hallucination guard, so 4.0.2 transcripts are re-transcribed once.
* `--skip denoise` transcribes the untouched audio (and changes the cache key).
* `--skip audio_enhance` leaves the clip audio untouched (no high-pass, loudness or limiter).

## Transcription

* The model follows the machine: `large-v3` on CUDA; on the CPU `medium` only on an ample machine (8+ cores, 8+ GiB free),
  otherwise `small`. A model that does not fit into the free RAM is replaced by a smaller one (never `base`). The beam
  size follows the device as well (5 on CUDA, 3 on the CPU).
* The audio is transcribed in 5-minute chunks: neither the denoiser nor Whisper ever holds more than that. On a fresh
  silence-removal assembly the chunks are transcribed inside the assembly as their segments are committed; on a reused
  assembly, a cached/sidecar/subtitle transcript, or a short file, the standalone pass does the same work. The language
  is detected on the first chunk and reused for the remaining ones (no per-window re-detection), and a low-confidence
  segment surrounded by silence is dropped.
* A sidecar transcript (`<video-stem>.json` preferred, `.srt` otherwise) next to the video is used; `--skip stt` stops
  before Whisper (a sidecar, downloaded or cached transcript is still used). The language is always auto-detected.

## What it does

1. Enhances the audio and transcribes it with faster-whisper (auto language), or loads `.srt` / `.json` (or a downloaded subtitle).
2. Scores sentence-aligned windows per scene type from audio energy, speech rate, hooks and lexicons; optional local-LLM re-rank.
3. Renders each clip: denoise + loudness, cuts long pauses and "um/uh", blurred background, word-highlighted captions inside
   the safe zone, fades, H.264 + AAC (`+faststart`).

## Skipping steps

Every step runs by default. `--skip NAME` (or `AUTOCLIP_SKIP=a,b`) leaves individual steps out without changing the
rest of the config - useful for a quick render, a silent clip or a run that must not download a model:

| name | what is left out |
| --- | --- |
| `stt` | Whisper. An explicit, downloaded or cached transcript is still used; without one the run continues without text (highlight selection then falls back to audio-only windows). |
| `denoise` | Speech enhancement before Whisper **and** noise reduction of the clip audio. The transcript cache key changes. |
| `audio_enhance` | High-pass, loudness normalisation and the limiter of the clip audio; the audio stays at its original level. |
| `audio` | The audio track: clips are muted and the audio is not decoded (so pauses cannot be removed either). |
| `pauses` | Keep long pauses and filler sounds in the clips. |
| `caption` | No burned-in captions; the transcript still produces `.srt` sidecars. |
| `title` | No overlay title, even when the model generated one. |
| `fade` | No video or audio fades. |
| `thumbnail` | Keep the frame JPEG instead of generating an AI thumbnail. |
| `llm` | No Ollama calls (ranking, titles, social captions). |

`--skip audio` mutes the clips and stops audio decoding. Only `--skip stt` avoids transcription; `--skip caption` and
`--skip title` remove the burn-in and the overlay but keep the transcript and its `.srt` sidecars.

## Performance mode (chosen by the engine)

autoclip also derives the run's resource policy from the machine - there is no setting for it either. It picks one of
three profiles once per run (and the adaptive tuner refines the CPU budget inside the profile as the run progresses):

| profile | meaning | typical machine |
| --- | --- | --- |
| `performance` | Use as much CPU and memory as the limits allow | dedicated machine / servers (≥ 8 cores and ≥ 8 GiB free) |
| `resources` | Stay as lean as possible; render in-process and keep memory pressure low | laptops / shared machines (≤ 2 cores or < 1.5 GiB free) |
| `balance` | Start in the middle and adapt during the run (the usual case) | everything in between |

The choice is **adaptive, not static**: before each render batch the worker plan is recomputed from current free
memory and CPU, and after each completed batch the monitor feeds the observed utilisation into the CPU budget (a
running mean over recent samples) and nudges it up or down. If memory becomes tight or a worker dies, parallelism drops automatically; when utilisation
is below target and memory is calm, budget is raised (within the profile's bounds). Containers/cgroups (affinity and the
memory/CPU limit) are honoured on Linux; macOS and Windows use `os.cpu_count()`. Automatic values are logged
as `automation ...`, and the current CPU-budget choice is persisted under `<output_dir>/.work/adaptive.json` so the
next run starts close to the learned optimum.

## Resources, storage, logs

* Before and after every operation the script re-reads CPU count (affinity + container quota) and *free* RAM. The number
  of parallel renders, encoder threads, cache size and CPU budget are derived automatically from these readings and the
  engine-derived performance profile; they shrink under memory pressure and recover when memory is available again. A smaller Whisper
  model is chosen when the CPU one does not fit in free RAM (the shrink is CPU-only; a GPU model is used as-is); the
  larger CPU pick is reserved for performance-class machines and logged with a slow-run warning.
* One SQLite database (WAL) per video, persisted as a checkpoint of finished stages and clips; a restarted run reuses it, and `--fresh` or a changed source/setting clears it. The transcript JSON is kept between runs as before.
* Every production function is wrapped with `traced`: callers get `[START]` / `[END]` output, `START` /
  `END` / `FAIL` log records with machine state, and post-operation memory rebalancing. Nested calls are
  not double-logged, keeping the file usable instead of exploding it.
* `os.fsync()` is called after every `.log` record (after Python-level flush), so completed log lines
  are on disk before the caller regains control. See [`docs/logging.md`](docs/logging.md) for design,
  safety, and failure semantics.

## Standalone binaries

The build workflow (`.github/workflows/build.yml`) builds a standalone app for **Linux and macOS on
x64 and arm64, and Windows on x64** - no Python installation needed on the machine that runs it.
To release, bump `version` in `pyproject.toml`, `autoclip/__init__.py` and `snapcraft.yaml` (they
must match) and push to `main`: the workflow first runs the whole ci pipeline - ruff, format, mypy,
vulture, deptry and pytest with the 100% branch-coverage gate on an Ubuntu/macOS/Windows x
Python 3.12/3.13 matrix, plus the Linux memory-regression benchmarks - and the build (and
therefore the release) only starts when every one of those jobs passes on this commit; if any leg is
red, no build runs and no release is created; if an installer smoke test fails, the release still does
not publish. It then builds all five targets and creates the tag
and the release - a `.tar.gz` per Linux and macOS target, `.zip` for Windows, plus the AppImage and the snap of the two Linux targets, and the Android APK and the iOS simulator app (zipped) when the mobile workflow passed. On success the release is proven only on linux-x64 and windows-x64 (the installer smoke tests); the other archives are built and checksummed but never installed or run on their own platforms. Every push to `main` runs
the whole pipeline - ci matrix, benchmarks, the five OS builds and the installer smokes -
but publishes nothing; only a version bump publishes. A pull request that
touches the build still builds, without releasing. There is no human approval gate on the release
job: it is only green because the checks are, and every release is cut at a commit whose whole ci
matrix passed.

### Install script

Releases also ship `install.sh` / `install.ps1`:

```bash
curl -fsSL https://github.com/rayenboussayed/autoclip/releases/latest/download/install.sh | sh
```

The script verifies the downloaded archive against `SHA256SUMS` (integrity of the transfer, not proof of who
built it; releases also carry a build-provenance attestation) before extracting anything. On macOS the
quarantine attribute is kept by default and Gatekeeper will ask on first launch; an explicit opt-in strips
it: `curl -fsSL …/install.sh | AUTOCLIP_REMOVE_QUARANTINE=1 sh`. `install.ps1` has no quarantine concept.

To build it yourself (for the machine you are on):

```bash
python -m pip install -e . "pyinstaller>=6.10"
python -m PyInstaller autoclip.spec --noconfirm
./dist/autoclip/autoclip              # the desktop app (no argument)
./dist/autoclip/autoclip --gui        # the same, explicitly
./dist/autoclip/autoclip config.json  # the command line
```

`dist/autoclip/` holds the program and everything it needs, ffmpeg included. It is a folder and
not a single file because the program is big (numpy, OpenCV, the Whisper runtime and ffmpeg are
inside it) and a folder starts much faster.

Every standalone binary follows one rule: **without an argument it opens the desktop app, with one
it runs the command line** - so `autoclip config.json`, `autoclip run`, `autoclip --gui`, `--help`
and the rest work unchanged. On Windows a double-click opens a console first; the app hides it when
it is the only program using it (a launch from an existing terminal leaves that terminal alone),
because the command line still needs its output. Windows Terminal may keep its window visible; the
app opens anyway. On macOS the zip contains the `autoclip` folder, not an `.app`: open
`autoclip/autoclip` from Finder (Terminal starts, then the window opens); Gatekeeper still applies
to an unsigned download.

`python -m autoclip` keeps its old rule: with no arguments it runs `./config.json` or
`./input.mp4`. That rule belongs to the command line; the no-argument desktop app is the convention
of the packaged binary.

The optional extras - the speech enhancement and the spectral denoising - are not in the binary:
they are optional, the app works without them, and they would make it noticeably bigger.

### Linux: AppImage and snap

```bash
# the AppImage (one file, runs everywhere, no installation)
python tools/make_appimage.py --dist dist/autoclip --out dist/autoclip-x86_64.AppImage

# the snap (needs snapcraft; destructive mode installs snaps, so it needs root)
sudo snapcraft --destructive-mode
```

The build workflow does both for every Linux target and uploads them next to the other builds.
Without an argument the AppImage and the snap open the desktop app, with one they run the command
line - so `./autoclip-x86_64.AppImage config.json` still cuts clips.

## Platform notes

* **ffmpeg**: decoding uses the one on `PATH` if present, otherwise the binary bundled with `imageio-ffmpeg`. Encoding goes
  through MoviePy, which uses `FFMPEG_BINARY` if you set it, else its bundled binary - and the encoder is probed with that
  same binary, so a GPU encoder is only chosen when the build that will really encode can use it.
* **Fonts**: each OS's font folders are searched for a font covering every script in the caption; mixed Arabic+Latin text
  falls back to a covering font per token when no single font has all the glyphs (Arabic is shaped and ordered as a whole
  line). One font is chosen from the whole clip's caption text and reused for every cue and the overlay title, so the face
  stays consistent; a cue that font cannot draw keeps its own covering font. Install a Noto font for scripts your OS lacks.
  The server Docker image and snap include DejaVu and Noto fonts
  (no CJK); host installs, the standalone bundle and the AppImage rely on OS fonts. Glyph rendering on Windows/macOS was
  not verified here.
* **Arabic / Hebrew** captions are shaped in pure Python when Pillow has no libraqm (typical for Windows / macOS wheels).
  **Hindi / Thai / Khmer** need Pillow built with libraqm; a warning is logged when it is missing.
* Worker processes use `spawn` everywhere, so behaviour is identical on all three systems.

See `docs/options-reference.md` for every option and its explanation (this is the complete reference).

## Upgrading from 3.x

See `docs/UPGRADING-4.0.md` for the nine-key schema, the removed-key → runtime replacement table, the
`--flag` / `AUTOCLIP_*` equivalents, and the behaviour that is automatic now; `docs/UPGRADING-4.0.2.md` covers the
4.0.1 → 4.0.2 release (the last machine-policy knobs are removed; the engine chooses them). The 4.0.3 release adds the
fused per-chunk STT pass, the CPU `medium` pick, detect-once decoding, a hallucination guard, a one-time cache-key change
and bundled fonts; see `CHANGELOG.md` → `[4.0.3]`. The 4.0.4 release fixes progressive caption drift on
silence-removed videos and adds the `raw` preset; see `CHANGELOG.md` → `[4.0.4]`. Both changes are additive: the nine
config keys, the default `both` output and all existing caches are unchanged. The 4.0.5 release makes the `raw/`
export unconditional (both a captioned render and an uncaptioned copy with a full-transcript `.srt`), resumes a
restarted run from its last checkpoint (`--fresh` starts over), and makes `skip.caption` burn-only while `skip.stt`
remains the only way to suppress transcription and its `.srt` sidecars; see `CHANGELOG.md` → `[4.0.5]`. The 4.0.6 release refactors internals (centralized subprocess launch, shared PCM streaming, runner retry queue, transcript facade package), hardens download/server paths (URL and cookies validation, absolute output/cache paths, atomic optimizer replacement), and reaches 100% statement/branch test coverage; see `CHANGELOG.md` → `[4.0.6]`. The 4.0.7 release continues the security/performance/docs/dependency pass: safer download filename handling (control characters and NUL bytes dropped, symlinked sidecars ignored), an empty-speech-frame guard in audio enhancement, z-score reuse in moment scoring, atomic optimizer cleanup, idempotent store close with context-manager support, fixed chunk-boundary mapping in Whisper, safer server filename handling and lock-free eviction, and dependency bumps (uvicorn, httpx); see `CHANGELOG.md` → `[4.0.7]`.
`UPGRADING-3.0.md` covers the
2.x → 3.0 changes and is kept as history. 4.0 was a breaking config-schema release: old config files still load
(removed keys warn and are ignored), but their replacements moved to flags, environment variables or - for the machine
settings - to nothing at all, because the engine chooses them.

## Upgrading from 2.1

2.2 was additive: the new `download` section had defaults, so a 2.1 config ran unchanged. Nothing was removed or renamed,
so a 2.1 config is a valid 2.2 config.

## Upgrading from 2.0

`clips.style/count/min_seconds/max_seconds/ranges` -> `clips.scenes` and `clips.short` / `clips.long`; `video.aspect` and
`video.size` -> each kind's `aspect`; `clips.snap_to_cuts` -> `clips.snap_to_cuts`; clips now go to `{output_dir}/{short|long}/{video}/`.
A list of styles used to be *blended* into one ranking; now each gets separate clips.

## Security

Config files are trusted input, but: no shell is ever invoked (argument lists only), the LLM endpoint is always the local
Ollama (there is no setting for it outside the Python API, so no URL to weaken), and SQL is
parameterised; cached arrays load with `allow_pickle=False`, and ruff's bandit rules are enforced.

Downloading only happens for http(s) URLs in `input`; the platform policy is checked before any request, the
`generic` family (any web page) is refused unless it is named, and `deny` always wins. The downloader exposes
no `exec`/`netrc_cmd`-style option: cookies come from a browser store or a Netscape `cookies.txt`, never from a
command. Metadata files (`.info.json`, thumbnail, description) are written next to the original in
`.work/downloads/`, not into the clip folders.

## Changelog

See [`CHANGELOG.md`](CHANGELOG.md) for release-by-release notes. The current code is version `4.0.9`.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy autoclip mobile tests tools
pytest            # fails below 100% branch coverage (currently 100%); real ffmpeg, real worker processes
pre-commit install   # the same checks on every commit (ruff, mypy and the test suite)
```

`tests/unit` is the offline suite that `pytest` runs by default. `tests/e2e` holds the opt-in checks
that use the real internet: the downloader smoke test and the command-line end-to-end cases driven
by [`tests/assets/youtube.json`](tests/assets/youtube.json).

```bash
AUTOCLIP_NETWORK_TESTS=1 pytest tests/e2e/test_network.py --no-cov   # the real yt-dlp API
AUTOCLIP_E2E_TESTS=1 pytest tests/e2e -m e2e --no-cov                # downloads, renders, keeps results
```

Every end-to-end case writes its config, stdout, stderr, log and output files to
`tests/results/<timestamp>/`; `run.json` and `environment.json` describe the run. The run also keeps a
flat `clips/` folder with every rendered `.mp4` (and its `.srt`/`.jpg` sidecars), a `clips.json`
index and `clips/index.html` - a gallery that plays the clips in a browser, so the result can be
inspected without opening the nested case folders. The folder is ignored by git.
`AUTOCLIP_E2E_RESULTS` changes its parent, `AUTOCLIP_E2E_URL` replaces the short BBC News clip, and
`AUTOCLIP_E2E_COOKIES` points at a Netscape `cookies.txt` when YouTube asks for one.
`AUTOCLIP_E2E_TESTS=1` also enables the `network` tests; `AUTOCLIP_NETWORK_TESTS=1` alone does not
run the e2e cases.

The manifest cases walk a **download ladder**: since 4.0 removed `download.time_range`, a level **downloads the full
videos**; `AUTOCLIP_E2E_LEVEL` only labels the `levels.json` ledger, it never shortens the sources, so a full run means
hours of real network. Originals live in `tests/.cache/e2e/` (or `AUTOCLIP_E2E_CACHE`), `levels.json` compares the
clips of a level with the previous one, and the e2e workflow runs only on manual dispatch.

`tests/e2e/test_server_e2e.py` starts the real server (`python -m autoclip.server`) on a free port,
uploads the generated fixture video, follows the WebSocket, downloads the ZIP, probes the rendered
clip and deletes the job - no network needed beyond localhost. It runs with the other `e2e` cases:

```bash
AUTOCLIP_E2E_TESTS=1 pytest tests/e2e/test_server_e2e.py -m e2e --no-cov
```

The `e2e` GitHub workflow runs the end-to-end cases by hand (Actions -> e2e -> Run workflow) and keeps
`tests/results/` as a downloadable artifact; `network.yml` runs the downloader checks weekly.

### Memory regression

`tests/memory/` is the opt-in memory-regression suite. It measures peak RSS of the engine in child
processes (the parent's tree, polled every 10 ms) for three shapes of work: `process_video` on the 40 s
fixture, the many-parts optimized-source assembly, a 720p render at `medium` quality, and the CLI as a
subprocess (fixture and many-parts). Budgets live in `tests/memory/budgets.py`; they are measured
values with headroom, recalibrated in the file's header comment - not guesses.

```bash
AUTOCLIP_MEMORY_TESTS=1 pytest tests/memory --no-cov   # Linux only; self-skips elsewhere
make test-memory                                       # the same, via the Makefile
```

The suite writes `tests/results/memory/<timestamp>/metrics.json` with the wall time and peak of every
case. The gate refuses to pass when a meter never sampled (`MIN_SAMPLES`), so a broken poller cannot
silently "pass" a budget. CI runs it on Linux (the release gate and the PR gate); it does not run on
macOS or Windows, where the fixtures and budgets are not calibrated.

The package has four parts:

```
autoclip/
  core/   the engine: config, media, audio, transcript, moments, captions, render, runner, store
  cli/    the command line: python -m autoclip config.json
  app/    the desktop app:  python -m autoclip.app   (Qt Widgets, native look)
  server/ the optional HTTP/WebSocket service: python -m autoclip.server
```

`core` knows nothing about a user interface; the CLI, the app and the server are thin layers on top of
it, and the app keeps its behaviour (reading and writing the config, starting and stopping the
pipeline) in `app/session.py`, so it can be tested without a display. The server imports FastAPI only
when it is used, because the runtime `server` extra is optional.

`tools/compare_stt.py` compares transcription models and enhancement backends on one scene of a video:

```bash
python tools/compare_stt.py VIDEO --start 4956 --duration 120 \
    --conditions raw,gtcrn,dpdfnet2,dpdfnet8,noisereduce --models tiny,base,small,medium,large-v3
```

The measured result is in [docs/stt-comparison.md](docs/stt-comparison.md).

`tools/verify_output.py` checks the clips listed in the `short/` and `long/` `clips.json` files: every
one exists, is a valid video with audio, has the right shape and the length the run recorded, and comes
with its `.srt` sidecar and `.jpg` thumbnail. It does not inspect `raw/`, so the captioned raw clip and
the `_uncaptioned` derivative are outside its current scope.

```bash
python tools/verify_output.py OUTPUT_DIR
```
