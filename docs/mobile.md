# The mobile app: a thin client for Android and iOS

The record of the mobile work: why the app is a client, how it is built, what CI proves and what
it does not. The desktop Qt migration is in `qt-migration.md`.

## Why a thin client

The engine cannot run on a phone, and this was established before any UI work:

| dependency | mobile availability |
| --- | --- |
| ctranslate2 (faster-whisper) | no Android/iOS wheels |
| OpenCV | no mobile wheels |
| torch (Stable Diffusion thumbnails) | no mobile wheels |
| moviepy + ffmpeg via `subprocess` | `subprocess` is unavailable on Android and iOS |

PySide6 itself does ship for both platforms, so the phone app is a **client of the existing
FastAPI server** (`autoclip.server`): the phone uploads the video, follows the job and downloads
the result ZIP. The server does the work. `mobile/` therefore depends on PySide6 and the
standard library only - never on `autoclip.core`.

## Connecting to the server

The server binds `127.0.0.1` by default and refuses a non-loopback bind without
authentication, so a phone cannot reach it out of the box:

```bash
HOST=0.0.0.0 PORT=8000 AUTH_USERNAME=me AUTH_PASSWORD=secret python -m autoclip.server
```

Then enter `http://<server-ip>:8000` (and the user/password) in the app. Things to know:

- `http` is accepted but sends the video and the Basic password unencrypted - use `https` on an
  untrusted network. The client verifies TLS certificates, so a self-signed certificate is
  rejected (install it on the phone or use a trusted one).
- Uploads are capped by the server's `MAX_FILE_SIZE` (1 GiB by default).
- The window submits no clip settings: the server's defaults apply. It follows one job at a
  time; the download button and the delete action appear once the job exists.

## Layout

```
mobile/
  main.py                  the deploy entry point (Android requires this exact name)
  autoclip_mobile/
    api.py                 the server API: urllib/http.client only, no Qt, streams both ways
    window.py              the Qt Widgets window, the file layer and the worker-thread bridge
    app.py                 QApplication bootstrap + main()
```

`api.py` and the file layer of `window.py` are covered to 100% statement+branch by
`tests/unit/test_mobile_api.py` and `tests/unit/test_mobile_window.py`; the full client-server API
journey against a real server is `tests/e2e/test_server_e2e.py::test_the_mobile_client_round_trip`
(opt in with `AUTOCLIP_E2E_TESTS=1`). The e2e test drives `autoclip_mobile.api.Client`, not the
window - the window is covered by the unit tests against a scripted client.

Both deployment tools take the folder around the entry point as the project and bundle every
`.py` file under it, so `mobile/` being a separate root is what keeps the engine out of the APK.
The pytest `pythonpath` and mypy `mypy_path` settings are what let the tests import
`autoclip_mobile` from there.

## Phone file access (the non-obvious part)

- Android's file picker returns a `content://` URI; iOS returns a security-scoped URL. Python's
  `open()` cannot read either - only Qt's `QFile` - and the grant may end when the dialog
  closes. The app therefore copies the picked file into its own storage immediately (in chunks,
  on a worker thread), and everything after that sees a real path.
- Saving goes the same way in reverse: the archive is downloaded atomically into app storage
  (`.part` + rename, and a body shorter than its `Content-Length` raises instead of being
  accepted), then exported with `QSaveFile`. The export is atomic where the destination supports
  rename; on a content provider it falls back to a direct write, so a crash during the export can
  leave a partial file at the destination - the archive in app storage stays intact for a retry.
- No storage permission is needed: the picker grants access to exactly the picked file.

## Packaging

Both tools share one `pysidedeploy.spec`, but ours is **generated per run and not committed**
(it records absolute paths of wheels, SDK and project). The workflow passes everything on the
command line instead.

### Android (`pyside6-android-deploy`)

- Host: Ubuntu. Needs JDK 17 (python-for-android's requirement), the Android SDK and **NDK r28c**
  (`28.2.13676358`) - the first NDK whose Clang defaults to 16 KB page-aligned segments, which
  Android 15+ requires - plus the autotools host packages p4a's recipes use (`autoconf`,
  `automake`, `libtool`, `libltdl-dev`, which defines the `LT_SYS_SYMBOL_USCORE` macro libffi
  needs). The `ubuntu-24.04` runner image supplies the SDK (`platform-tools`,
  `platforms;android-35`, `build-tools;35.0.0`); the workflow installs and pins only the NDK.
- The build runs in two phases. `pyside6-android-deploy --init` only generates the
  deployment files (`buildozer.spec`, jars, recipes); the workflow then pins
  `android.skip_update = True` in that spec and runs `buildozer android debug` itself - the
  exact command the tool would run. The tool deletes any `buildozer.spec` before generating a
  new one (so a pinned spec cannot be committed) and exposes no buildozer settings, and
  buildozer 1.6.0 resolves the SDK's preview build-tools (`38.0.0-rc2`) to the normalised
  name `38.0.0rc2`, which `sdkmanager` cannot install; `skip_update` turns that SDK update
  off, which is safe because the runner image already ships the SDK.
- The Android PySide6/Shiboken6 wheels come from
  `https://download.qt.io/official_releases/QtForPython/` (`cp310-abi3`), not PyPI; `qtpip` is the
  documented downloader but requires a commercial Qt license. The wheels keep their original
  file names - the tool reads the target architecture out of them.
- Output: an `.apk` (debug mode; release mode makes an `.aab`), collected into `artifacts/`.
  The APK is arm64-v8a and carries the project version (`buildozer.spec`'s `version`, which the
  workflow sets from `pyproject.toml`; buildozer's template default is `0.1`) - the version is
  part of the APK's file name.

### iOS (`pyside6-ios-deploy`)

- Host: macOS with a full Xcode (the `macos-15` runner). The tool only *generates* an Xcode
  project (`mobile/deployment/ios_arm64_simulator/autoclip.xcodeproj`); Xcode builds it (and signs
  it for a device). The workflow builds the simulator variant with ad-hoc signing
  (`CODE_SIGN_IDENTITY="-"`, `CODE_SIGNING_REQUIRED=NO`): no Apple account or certificate is
  assumed, and the app is arm64-simulator (Apple Silicon). An *empty* identity breaks the
  generated script phases, which run `codesign` with `$EXPANDED_CODE_SIGN_IDENTITY` ("The
  specified item could not be found in the keychain").
- The iOS wheels are `ios_arm64_simulator` (`cp315`), also from download.qt.io, with their
  original names.
- The generated project has no shared scheme, so `xcodebuild` addresses the target directly
  (`-derivedDataPath` is refused without a scheme; `CONFIGURATION_BUILD_DIR` pins the output).
- For a LAN server on iOS, the local-network privacy prompt needs
  `NSLocalNetworkUsageDescription` in `Info.plist`; the deploy tool regenerates the plist on
  every run, so that (like ATS settings and trimming the unused usage strings) is a release step.

## What CI proves, and what it does not

`.github/workflows/mobile.yml` builds both packages from this source on the documented runners and
uploads the artifacts. Both jobs have passed on GitHub runners: the iOS simulator app and the
Android APK (arm64-v8a debug, 163 MB, ~9 min). Getting the Android job green needed two
environment/upstream fixes, both recorded in the workflow: buildozer 1.6.0 cannot install the
SDK's preview build-tools, and libffi's `autogen.sh` needs `libltdl-dev`.

The workflow is also **reusable** (`workflow_call`): `build.yml` calls it on release runs and manual
dispatches, and its `release` job attaches the APK and `autoclip-ios-simulator.zip` (the `.app`,
zipped because an app bundle is a directory tree) to the GitHub release next to the desktop
packages, with both files covered by `SHA256SUMS`. A release does not publish when the mobile build
fails. The phone artifacts must be built in the same run as the release because workflow artifacts
cannot cross runs.

Even a green run proves only that the packages build for the documented targets - it does not:

- install them on a device, run them, or publish them to an app store (the GitHub release carries
  the files; it is not an install path);
- configure release signing (an Android keystore, an Apple identity);
- inspect the package contents (the APK being arm64-v8a and the thin client being the only
  bundled code are construction arguments, not something the workflow checks);
- make the App Store path possible: LGPL Qt on the App Store is blocked by Apple's DRM terms -
  a commercial Qt license is the usual answer, a product decision, not a build one.

## Future improvements (not implemented)

- Qt Quick Controls instead of Qt Widgets for a native-feeling touch UI (the logic in `api.py`
  and the worker bridge would move unchanged).
- Resumable uploads and a foreground service (Android) / background `NSURLSession` (iOS): the OS
  suspends or kills the app mid-transfer, and today an interrupted upload is simply retried.
- A job list (the server keeps jobs for its TTL) instead of one job at a time.
- Release signing and store publishing once identities and the Qt license question are settled.
