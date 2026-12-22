"""The build workflow must ship what the installers download (and check it really works)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = (ROOT / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")


def _job(name: str, workflow: str = WORKFLOW) -> str:
    """The text of one top-level job in ``workflow`` (job keys are indented by two spaces)."""
    match = re.search(rf"^  {name}:\n(.*?)(?=^  [\w-]+:\n|\Z)", workflow, re.MULTILINE | re.DOTALL)
    assert match, f"the workflow has no {name!r} job"
    return match.group(1)


def test_the_build_installs_and_requires_the_server_and_gui_extras() -> None:
    """Without the extras the bundle has no FastAPI or no Qt: the frozen smoke and the window fail."""
    build = _job("build")
    assert '".[server,gui]"' in build
    assert "AUTOCLIP_REQUIRE_SERVER" in build
    assert "AUTOCLIP_REQUIRE_GUI" in build


def test_the_frozen_binary_serves_the_pages() -> None:
    """A bundle without the server templates answers 500 on /view/; the smoke must catch that."""
    build = _job("build")
    assert " serve " in build
    assert "/view/" in build


def test_the_release_ships_tar_gz_for_unix_and_zip_for_windows() -> None:
    """install.sh downloads autoclip-<target>.tar.gz; install.ps1 downloads the Windows .zip."""
    release = _job("release")
    assert "tar -czf" in release
    assert "zip -qr" in release
    assert "*-windows-*" in release


def test_the_release_publishes_checksums_and_installers() -> None:
    """Both installers verify SHA256SUMS, so the release must contain it and the scripts themselves."""
    release = _job("release")
    assert "SHA256SUMS" in release
    assert "install.sh" in release
    assert "install.ps1" in release


def test_the_release_attests_its_assets() -> None:
    """Build provenance makes a tampered release detectable."""
    release = _job("release")
    assert "attest-build-provenance" in release
    assert "attestations: write" in release
    assert "id-token: write" in release


def test_the_installers_are_run_against_the_real_build() -> None:
    """A checksum that matches a broken archive is still a broken install: run both scripts."""
    installers = _job("installers")
    assert "install.sh" in installers and "install.ps1" in installers
    assert "autoclip-linux-x64" in installers and "autoclip-windows-x64" in installers


def test_the_release_asset_names_match_the_installers() -> None:
    """The workflow names the assets; the scripts hard-code them. Drift breaks every install."""
    artifacts = set(re.findall(r"artifact: (autoclip-[\w-]+)", _job("build")))
    assert {
        "autoclip-linux-x64",
        "autoclip-linux-arm64",
        "autoclip-macos-x64",
        "autoclip-macos-arm64",
        "autoclip-windows-x64",
    } <= artifacts
    assert 'asset="autoclip-$target.tar.gz"' in (ROOT / "install.sh").read_text(encoding="utf-8")
    assert '$asset = "autoclip-windows-x64.zip"' in (ROOT / "install.ps1").read_text(encoding="utf-8")


def test_the_release_gate_runs_the_whole_pipeline_on_a_matrix() -> None:
    """The release must not be reachable unless every OS x Python leg is green (lint, types, tests)."""
    ci = _job("ci")
    assert "needs: check" in ci
    assert "if: needs.check.outputs.build == 'true'" in ci
    assert "uses: ./.github/workflows/ci.yml" in ci  # one definition of the matrix, invoked here
    callee = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "workflow_call" in callee
    legs = _job("test", callee)
    for os_name in ("ubuntu-latest", "macos-latest", "windows-latest"):
        assert os_name in legs
    for py in ("3.12", "3.13"):
        assert py in legs
    for cmd in ("ruff check .", "ruff format --check .", "mypy autoclip mobile tests tools", "vulture", "deptry .", "pytest"):
        assert cmd in legs
    assert "xvfb-run -a pytest" in legs  # the desktop app tests need a display on Linux
    assert "fail-fast: false" in legs  # one leg must not cancel the others


def test_the_build_needs_the_gate_jobs() -> None:
    """Nothing is built unless the whole pipeline (check + ci legs + memory) passed."""
    build = _job("build")
    assert "needs: [check, ci, memory]" in build
    assert "if: needs.check.outputs.build == 'true'" in build


def test_the_release_gate_includes_the_memory_benchmarks() -> None:
    """The benchmarks are part of the release gate, not an optional extra."""
    memory = _job("memory")
    assert "AUTOCLIP_MEMORY_TESTS=1" in memory
    assert "tests/memory" in memory
    assert "if: needs.check.outputs.build == 'true'" in memory


def test_every_commit_builds_the_gate() -> None:
    """Every commit on main gets the full matrix + builds; only the release is version-gated."""
    check = _job("check")
    assert "BUILD=false" not in check
    assert "EXISTS=false" in check  # the release-only decision still keys off the tag, not the build


def test_the_release_builds_the_phone_apps() -> None:
    """The APK and the iOS app are release assets: the same run builds them and publishes."""
    mobile = _job("mobile")
    assert "uses: ./.github/workflows/mobile.yml" in mobile
    # a release run (or a manual dispatch, which is how the wiring is exercised without a release)
    assert "needs.check.outputs.release == 'true'" in mobile
    assert "github.event_name == 'workflow_dispatch'" in mobile
    release = _job("release")
    assert "needs: [check, build, installers, mobile]" in release
    # downloaded as directories under artifacts/: each mobile artifact needs its own branch
    assert "autoclip-android-apk)" in release
    assert "autoclip-ios-simulator)" in release
    assert "*.apk" in release  # the APK is covered by SHA256SUMS like the desktop packages
    assert "Assert the phone apps" in release  # a missing phone build stops the publish


def test_the_appimagetool_download_is_pinned() -> None:
    """A moving continuous tag is not an installer tool; pin the release and verify its sha."""
    build = _job("build")
    assert "appimagetool/releases/download/1.9.1/" in build
    assert "continuous/" not in build
    assert "sha256sum -c" in build


def test_the_snap_is_required_for_the_linux_targets() -> None:
    """Both snaps ship, or the release does not publish; a snap failure is not a warning."""
    build = _job("build")
    assert "::error file=snapcraft.yaml::" in build
    assert "continuing without snap" not in build
    assert "continuing without .snap" not in build


def test_the_pr_gate_runs_the_same_legs_as_ci_yml() -> None:
    """pr-gate.yml carries a near-copy of the ci matrix; keep the two honest or they drift silently."""
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    pr = (ROOT / ".github" / "workflows" / "pr-gate.yml").read_text(encoding="utf-8")
    legs = _job("verify", pr)
    ci_job = _job("test", ci)
    for cmd in (
        "ruff check .",
        "ruff format --check .",
        "mypy autoclip mobile tests tools",
        "vulture",
        "deptry .",
        "xvfb-run -a pytest",
        "fail-fast: false",
    ):
        assert cmd in legs, f"pr-gate's verify leg drifted from ci.yml: {cmd}"
        assert cmd in ci_job, f"ci.yml is missing the leg pr-gate uses: {cmd}"
    for os_name in ("ubuntu-latest", "macos-latest", "windows-latest"):
        assert os_name in legs
        assert os_name in ci_job
    for py in ("3.12", "3.13"):
        assert py in legs
        assert py in ci_job


def test_the_release_and_installers_need_check_and_build() -> None:
    """The release is several hops away from the gate, and it waits for the installers and the phone apps."""
    assert "needs: [check, build, installers, mobile]" in _job("release")
    assert "if: needs.check.outputs.release == 'true' && needs.installers.result == 'success' && needs.mobile.result == 'success'" in _job(
        "release"
    )
    assert "needs: [check, build]" in _job("installers")
