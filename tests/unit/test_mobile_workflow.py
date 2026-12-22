"""The mobile workflow must build the thin client for Android and iOS.

The tools it drives exit 0 even when they fail, need exact versions (JDK 17, NDK r28c) and match
the mobile wheels by file name - these checks keep the contract honest.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = (ROOT / ".github" / "workflows" / "mobile.yml").read_text(encoding="utf-8")


def _job(name: str) -> str:
    """The text of one top-level job (job keys are indented by two spaces)."""
    match = re.search(rf"^  {name}:\n(.*?)(?=^  [\w-]+:\n|\Z)", WORKFLOW, re.MULTILINE | re.DOTALL)
    assert match, f"the mobile workflow has no {name!r} job"
    return match.group(1)


def test_the_android_job_builds_and_collects_the_apk() -> None:
    android = _job("android")
    assert "pyside6-android-deploy" in android
    # JDK 17 is a hard requirement of python-for-android, and the NDK must be r28c
    assert 'java-version: "17"' in android
    assert "ndk;28.2.13676358" in android
    # the tool swallows its own failures and exits 0, and buildozer's output folder depends on
    # its configuration: the APK is found, not assumed at one path
    assert "find mobile -maxdepth 2 -name '*.apk'" in android
    assert "-print -quit" in android  # find|head would die of SIGPIPE under pipefail
    assert "artifacts/*.apk" in android
    # buildozer's own error is only in its log, which must survive the run and reach the annotations
    assert "--keep-deployment-files" in android
    assert "buildozer log" in android
    # the deploy tool deletes any buildozer.spec and exposes no buildozer settings, so the
    # spec is generated first, the SDK update pinned off, then buildozer's own command runs
    assert "--init" in android
    assert "android.skip_update = True" in android
    assert "python -m buildozer android debug" in android


def test_the_android_job_passes_the_mobile_folder_as_the_project() -> None:
    """The project is the entry point's folder, so the engine is never bundled into the APK."""
    android = _job("android")
    assert "working-directory: mobile" in android
    assert "--wheel-pyside" in android and "--wheel-shiboken" in android
    assert "--sdk-path" in android and "--ndk-path" in android


def test_the_mobile_wheel_names_keep_their_platform_tags() -> None:
    """Both deploy tools derive the target from the wheel file name: renaming it aborts the build."""
    assert "android_aarch64.whl" in WORKFLOW
    assert "ios_arm64_simulator.whl" in WORKFLOW
    assert WORKFLOW.count("${name##*/}") == 2  # saved under its original name


def test_the_ios_job_generates_and_builds_an_unsigned_simulator_app() -> None:
    ios = _job("ios")
    assert "runs-on: macos-15" in ios  # arm64: the iOS kit is arm64-only
    assert "requirements-ios.txt" in ios  # tqdm, which pyside6-ios-deploy imports
    assert "pyside6-ios-deploy" in ios
    # the tool exits 0 after printing its own failure: the generated project is the result
    assert "test -d deployment/ios_arm64_simulator/autoclip.xcodeproj" in ios
    assert "xcodebuild" in ios
    assert "-sdk iphonesimulator" in ios and "-arch arm64" in ios
    # no Apple account is assumed: ad-hoc signing ("-") needs no certificate or keychain
    # identity, and an empty identity breaks the generated codesign script phases
    assert 'CODE_SIGN_IDENTITY="-"' in ios
    assert "CODE_SIGNING_REQUIRED=NO" in ios
    assert "autoclip.app" in ios


def test_the_ios_job_caches_only_the_python_framework() -> None:
    """The unpacked wheels are reused by existence, so caching them would mix PySide6 versions."""
    ios = _job("ios")
    assert "path: ~/.pyside6_ios" in ios
    assert "mobile/deployment" not in ios


def test_the_mobile_wheels_come_from_download_qt_io() -> None:
    """The mobile wheels are not on PyPI, and qtpip needs a commercial Qt license."""
    assert "https://download.qt.io/official_releases/QtForPython" in WORKFLOW
    assert "qtpip download" not in WORKFLOW
    # one exact version everywhere: the wheel tags and the host PySide6 must match
    assert 'QT_VERSION: "6.12.1"' in WORKFLOW
    assert "PySide6-Essentials==$QT_VERSION" in WORKFLOW
    assert "PySide6==$QT_VERSION" in WORKFLOW


def test_the_mobile_workflow_is_reusable_from_the_release_build() -> None:
    """build.yml calls it as a job: without workflow_call GitHub rejects the caller."""
    assert "\n  workflow_call:\n" in WORKFLOW


def test_the_apk_carries_the_project_version() -> None:
    """buildozer's template version is 0.1; the APK is a release asset named after its version."""
    android = _job("android")
    assert 'tomllib.load(open("../pyproject.toml", "rb"))' in android
    assert 'sed -i "s/^version = .*/version = $VERSION/" buildozer.spec' in android
    # a silent miss would ship 0.1 again: the pin is checked, like the skip_update one
    assert 'grep -qx "version = $VERSION" buildozer.spec' in android


def test_the_mobile_workflow_runs_itself_and_mobile_changes() -> None:
    assert "workflow_dispatch" in WORKFLOW
    assert WORKFLOW.count('- "mobile/**"') == 2  # push and pull_request
