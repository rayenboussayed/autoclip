# Qt migration: the desktop app from Tkinter to PySide6

Status: accepted, implemented in `autoclip/app/qt/` (D-008 in `AGENTS.md`).
Sources: the Qt for Python documentation (mobile development overview, getting started,
deployment index), PyPI metadata for the package matrix, and a repository audit of
`autoclip/app/` and its tests.

## Decision

- **PySide6-Essentials + Qt Widgets** for the desktop window.
- `fields.py` (the option catalogue) and `session.py` (config I/O, run behaviour) stay
  toolkit-free; only `app/qt/` imports Qt.
- **Qt Quick/QML** is the technology for a future *mobile client*, not a port of the
  desktop window.
- The mobile product is a thin client over the existing FastAPI server, not the engine
  on a phone.

## Why not PyQt6

| | PySide6 | PyQt6 |
|---|---|---|
| License | LGPLv3 (or commercial Qt) | GPLv3 (or commercial Riverbank) |
| Effect on autoclip | its own terms stay possible; ship notices, license texts and a Qt source offer | the whole app would have to be GPLv3 |
| Tooling | official Qt project: `pyside6-designer`, `pyside6-deploy`, `pyside6-android-deploy`, `pyside6-ios-deploy` | no mobile deployment |

The repository currently has **no LICENSE file**: this must be fixed regardless
(any license works with LGPL Qt, as long as Qt stays dynamically linked).

## Why Widgets on desktop, Quick on mobile

- Widgets map almost 1:1 from Tk (`ttk.Notebook` -> `QTabWidget`, `Text` -> `QPlainTextEdit`,
  `PanedWindow` -> `QSplitter`, `Treeview` -> `QTableView`), stay pure Python (no QML layer) and
  are directly drivable by pytest-qt. This is what Qt recommends for form-heavy desktop apps.
- Qt's mobile docs and examples are Qt Quick-first (touch, GPU scene graph, Material style).
  Widgets are desktop-oriented and are not the mobile UI Qt recommends.

## Mobile: what is actually possible

`pyside6-android-deploy` (Linux/macOS host, JDK, Android SDK/NDK) and `pyside6-ios-deploy`
(macOS + Xcode) exist, but the engine cannot run on a phone unchanged:

| Dependency | Mobile verdict |
|---|---|
| ctranslate2 (faster-whisper) | no mobile wheels; a full cross-compile of a C++ extension would be needed |
| opencv-python-headless | no mobile wheels |
| torch/diffusers (AI extra) | no mobile wheels; ExecuTorch is not the Python API |
| moviepy + ffmpeg | pure Python but shells out to the ffmpeg binary, and `subprocess` does not exist on Android/iOS |

Conclusion: a **thin Qt Quick client** (submit a job, follow the WebSocket progress, preview and
download the ZIP) against `autoclip.server` is the realistic mobile product; today a mobile
browser already reaches the server's web UI. A full on-device pipeline is a research project and
would hit App Store rules on downloading/executing code.

## Packaging

- Desktop: the existing PyInstaller folder build keeps working; `autoclip.spec` now collects the
  PySide6 modules and excludes Tkinter, PyQt5/6 and PySide2 (a headless build also excludes
  PySide6). The build and PR-gate jobs install `.[server,gui]` and set `AUTOCLIP_REQUIRE_GUI=1`,
  so a bundle without Qt fails the build instead of shipping. Qt's plugins are staged by
  PyInstaller's `hook-PySide6`; on Linux the xcb platform plugin needs the system xcb libraries
  (`libxcb-cursor0`, `libxkbcommon-x11`, ...), which a real desktop has.
- The snap has no KDE extension: the bundle ships its own Qt, and the extension's
  `kde-qt6-core24-sdk` content snap is amd64-only (the arm64 snap could not build); it declares
  the standard desktop/x11/wayland/opengl/audio plugs instead. The AppImage `AppRun` exports
  `QT_PLUGIN_PATH`, `QT_QPA_PLATFORM_PLUGIN_PATH` and `LD_LIBRARY_PATH` into the bundled PySide6 so
  it does not depend on the host's Qt.
- Mobile: `pyside6-android-deploy` for an APK/AAB; `pyside6-ios-deploy` generates an Xcode project
  (macOS only, and LGPL/GPL Qt on the App Store is blocked by Apple's DRM terms - a commercial Qt
  license is the usual answer). The thin client these package is `mobile/`; its record is
  `docs/mobile.md`.

## Package matrix (verified against PyPI metadata)

| Package | Version | Notes |
|---|---|---|
| PySide6-Essentials | 6.12.1 | abi3 wheels for Python 3.10-3.15; manylinux_2_34 x86_64, macOS 14+, Windows x64/arm64; ~251 MB installed |
| shiboken6 | 6.12.1 | pinned by Essentials |
| pytest-qt | 4.5.0 | works with pytest 9 |

`PySide6` (the meta-package) is deliberately avoided: it also pulls WebEngine and Pdf
(hundreds of MB more). No conflict with numpy 2.5, opencv-python-headless 5, Pillow, moviepy or
pydantic - PySide6 only depends on shiboken6. Keep `opencv-python-headless` (the GUI OpenCV wheel
bundles its own Qt plugins and can break Qt platform-plugin loading).

## Testing

- Widget tests run with `QT_QPA_PLATFORM=offscreen` (set in `tests/conftest.py`) through pytest-qt,
  with no display and no Xvfb.
- `session.py` and `controller.py` hold the behaviour, so most tests need no widget at all.
- A container without the GL/xcb runtime cannot import QtWidgets (`libEGL.so.1`); the widget import
  is guarded with a module-level skip. See `LESSON.md` (2026-12-20).

## Future suggestions (not implemented)

- `QProcess` as the run backend: real cancellation of a stuck native encode and crash isolation
  (today the pipeline runs in a worker thread, as before).
- Batched log appends in `LogView` for very long runs.
- A Qt Quick thin client for Android/iOS.
- A macOS `.app` bundle and a Qt-aware snap.
- Pruning unused Qt modules and plugins from the frozen bundle to cut its size.
