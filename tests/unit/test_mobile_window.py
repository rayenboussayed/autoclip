"""The mobile window: staging, upload, polling, download, delete and settings.

The real client is replaced by a scripted fake (the window's only collaborator), and every
blocking call still goes through the real worker-thread bridge, so the tests exercise the actual
signal delivery on the offscreen platform plugin.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

try:
    from PySide6.QtCore import QSettings, QStandardPaths, QTimer
    from PySide6.QtWidgets import QApplication, QFileDialog
except ImportError as error:  # pragma: no cover - a Linux box without the GL/xcb runtime
    pytest.skip(f"Qt widgets unavailable: {error}", allow_module_level=True)

from pytestqt.qtbot import QtBot

from autoclip_mobile import app as app_module
from autoclip_mobile import window as window_module
from autoclip_mobile.api import Credentials, JobStatus, ServerError
from autoclip_mobile.window import MAX_POLL_FAILURES, MobileWindow, app_storage, copy_to_storage, export_file


class FakeClient:
    """The server client, scripted per test and recording what the window asked it to do."""

    instances: list[FakeClient] = []
    submit_result: str | Exception = "job-1"
    statuses: list[JobStatus | Exception] = []
    status_error: Exception | None = None
    download_error: Exception | None = None
    delete_error: Exception | None = None

    def __init__(self, url: str, *, credentials: Credentials | None = None) -> None:
        self.url = url
        self.credentials = credentials
        self.videos: list[Path] = []
        self.downloaded: list[Path] = []
        self.deleted: list[str] = []
        self.status_calls = 0
        FakeClient.instances.append(self)

    def submit(self, video: Path) -> str:
        if isinstance(FakeClient.submit_result, Exception):
            raise FakeClient.submit_result
        self.videos.append(video)
        return FakeClient.submit_result

    def status(self, job_id: str) -> JobStatus:
        self.status_calls += 1
        if FakeClient.status_error is not None:
            raise FakeClient.status_error
        item = FakeClient.statuses.pop(0) if FakeClient.statuses else JobStatus(job_id, "running", "rendering", 50.0, "half")
        if isinstance(item, Exception):
            raise item
        return item

    def download(self, job_id: str, destination: Path) -> Path:
        if FakeClient.download_error is not None:
            raise FakeClient.download_error
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"zip")
        self.downloaded.append(destination)
        return destination

    def delete(self, job_id: str) -> None:
        if FakeClient.delete_error is not None:
            raise FakeClient.delete_error
        self.deleted.append(job_id)


@pytest.fixture
def mobile(qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MobileWindow:
    """A window wired to the fake client, with a private settings file and no timer races."""
    FakeClient.instances = []
    FakeClient.submit_result = "job-1"
    FakeClient.statuses = []
    FakeClient.status_error = None
    FakeClient.download_error = None
    FakeClient.delete_error = None
    monkeypatch.setattr(window_module, "Client", FakeClient)
    monkeypatch.setattr(MobileWindow, "POLL_MS", 600_000)  # drive _poll by hand
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    win = MobileWindow(settings=settings, storage=tmp_path / "storage")
    qtbot.addWidget(win)
    return win


def _choose(win: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, path: Path) -> None:
    """Pretend the file dialog returned ``path``, press the picker and wait for the staged copy."""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(path), ""))
    win.choose.click()
    qtbot.waitUntil(lambda: win._staged is not None and not win._busy, timeout=5000)


def _start(win: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path) -> None:
    """Pick a video, set the server and press upload; waits for the job to be created."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    _choose(win, monkeypatch, qtbot, video)
    win.server.setText("127.0.0.1:8000")
    win.upload.click()
    qtbot.waitUntil(lambda: win._job is not None and not win._busy, timeout=5000)


def _complete(win: MobileWindow, qtbot: QtBot) -> None:
    """Finish the current job with a completed status."""
    FakeClient.statuses = [JobStatus("job-1", "completed", "completed", 100.0, "done", outputs=("a.mp4",))]
    win._poll()
    qtbot.waitUntil(lambda: not win._busy, timeout=5000)


# -- staging -----------------------------------------------------------------------------------


def test_the_picker_stages_the_video_at_once(mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path) -> None:
    """The URI grant may end with the dialog, so the copy happens on pick, not on upload."""
    source = tmp_path / "holiday.mp4"
    source.write_bytes(b"payload")
    _choose(mobile, monkeypatch, qtbot, source)
    assert mobile.video_label.text() == "holiday.mp4"
    staged = tmp_path / "storage" / "uploads" / "holiday.mp4"
    assert staged.read_bytes() == b"payload"
    assert mobile.upload.isEnabled()


def test_cancelling_the_picker_changes_nothing(mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: ("", ""))
    mobile.choose.click()
    assert mobile._picked is None
    assert mobile._staged is None


def test_upload_without_a_video_is_refused(mobile: MobileWindow) -> None:
    mobile.upload.click()
    assert "choose a video first" in mobile.log.toPlainText()
    assert FakeClient.instances == []


# -- the server fields -------------------------------------------------------------------------


def test_an_address_that_is_not_http_is_reported(
    mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path
) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    _choose(mobile, monkeypatch, qtbot, video)
    mobile.server.setText("ftp://example.com")
    mobile.upload.click()
    assert "unsupported scheme" in mobile.log.toPlainText()
    assert FakeClient.instances == []


def test_a_password_without_a_user_is_refused(mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    _choose(mobile, monkeypatch, qtbot, video)
    mobile.server.setText("http://127.0.0.1:8000")
    mobile.password.setText("secret")
    mobile.upload.click()
    assert "enter a user name for the password" in mobile.log.toPlainText()
    assert FakeClient.instances == []


def test_non_ascii_credentials_are_refused(mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    _choose(mobile, monkeypatch, qtbot, video)
    mobile.server.setText("http://127.0.0.1:8000")
    mobile.username.setText("üser")
    mobile.upload.click()
    assert "only accepts ASCII credentials" in mobile.log.toPlainText()
    assert FakeClient.instances == []


# -- the job -----------------------------------------------------------------------------------


def test_upload_creates_a_job_and_frees_the_staged_copy(
    mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path
) -> None:
    _start(mobile, monkeypatch, qtbot, tmp_path)
    assert mobile._job == "job-1"
    assert mobile._timer.isActive()
    assert "job job-1 queued" in mobile.log.toPlainText()
    sent = FakeClient.instances[0].videos[0]
    assert sent == tmp_path / "storage" / "uploads" / "clip.mp4"
    assert not sent.exists()  # the upload succeeded: the phone keeps no second copy
    assert mobile.server.text() == "http://127.0.0.1:8000"  # normalised and written back
    assert mobile.delete.isEnabled()


def test_a_poll_shows_progress_then_stops_when_the_job_completes(
    mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path
) -> None:
    _start(mobile, monkeypatch, qtbot, tmp_path)
    FakeClient.statuses = [JobStatus("job-1", "running", "rendering", 42.0, "clip 1/3")]
    mobile._poll()
    qtbot.waitUntil(lambda: not mobile._busy, timeout=5000)
    assert mobile.progress.value() == 42
    assert "rendering" in mobile.status.text()

    _complete(mobile, qtbot)
    assert not mobile._timer.isActive()
    assert mobile.progress.value() == 100
    assert mobile.download.isEnabled()
    assert "finished: 1 output file(s)" in mobile.log.toPlainText()


def test_a_failed_job_is_reported_and_stops_polling(
    mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path
) -> None:
    _start(mobile, monkeypatch, qtbot, tmp_path)
    FakeClient.statuses = [JobStatus("job-1", "failed", "failed", 100.0, "boom", error="no audio stream")]
    mobile._poll()
    qtbot.waitUntil(lambda: not mobile._busy, timeout=5000)
    assert not mobile._timer.isActive()
    assert "failed: no audio stream" in mobile.log.toPlainText()
    assert not mobile.download.isEnabled()  # a failed job has nothing to download


def test_a_poll_error_is_reported_and_the_window_stays_usable(
    mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path
) -> None:
    _start(mobile, monkeypatch, qtbot, tmp_path)
    FakeClient.statuses = [ServerError(404, "job not found")]
    mobile._poll()
    qtbot.waitUntil(lambda: not mobile._busy, timeout=5000)
    assert "server error 404: job not found" in mobile.log.toPlainText()
    assert mobile._timer.isActive()  # one error is transient: keep following


def test_repeated_poll_failures_stop_following(mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path) -> None:
    _start(mobile, monkeypatch, qtbot, tmp_path)
    FakeClient.status_error = OSError("network is unreachable")
    for _ in range(MAX_POLL_FAILURES):
        mobile._poll()
        qtbot.waitUntil(lambda: not mobile._busy, timeout=5000)
    assert not mobile._timer.isActive()
    assert "giving up on the job after repeated failures" in mobile.log.toPlainText()


def test_a_successful_poll_resets_the_failure_count(
    mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path
) -> None:
    _start(mobile, monkeypatch, qtbot, tmp_path)
    FakeClient.status_error = OSError("blip")
    mobile._poll()
    qtbot.waitUntil(lambda: not mobile._busy, timeout=5000)
    FakeClient.status_error = None
    mobile._poll()
    qtbot.waitUntil(lambda: not mobile._busy, timeout=5000)
    assert mobile._failures == 0  # the second poll succeeded and cleared the count
    FakeClient.status_error = OSError("blip")
    for _ in range(MAX_POLL_FAILURES - 1):
        mobile._poll()
        qtbot.waitUntil(lambda: not mobile._busy, timeout=5000)
    assert mobile._timer.isActive()  # fewer than MAX consecutive failures


def test_starting_a_new_upload_stops_following_the_old_job(
    mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path
) -> None:
    _start(mobile, monkeypatch, qtbot, tmp_path)
    assert mobile._timer.isActive()
    video = tmp_path / "second.mp4"
    video.write_bytes(b"video")
    _choose(mobile, monkeypatch, qtbot, video)
    mobile.upload.click()
    qtbot.waitUntil(lambda: not mobile._busy, timeout=5000)
    # the timer was restarted for the new job; the old one is not polled any more
    assert mobile._job == "job-1"
    assert len(FakeClient.instances) == 2


def test_polling_does_nothing_before_a_job_exists(mobile: MobileWindow) -> None:
    mobile._poll()  # no job
    mobile._job = "job-1"
    mobile._poll()  # a job but no client
    assert mobile._busy is False


def test_polling_is_skipped_while_a_call_is_in_flight(
    mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path
) -> None:
    _start(mobile, monkeypatch, qtbot, tmp_path)
    calls = FakeClient.instances[0].status_calls
    mobile._busy = True
    mobile._poll()
    assert FakeClient.instances[0].status_calls == calls  # no second call was started


def test_a_malformed_poll_result_is_ignored(mobile: MobileWindow) -> None:
    mobile._polled("not a status")  # never crashes, releases the UI
    assert mobile._busy is False


def test_a_failing_upload_is_reported(mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path) -> None:
    FakeClient.submit_result = OSError("network is unreachable")
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    _choose(mobile, monkeypatch, qtbot, video)
    mobile.server.setText("http://127.0.0.1:8000")
    mobile.upload.click()
    qtbot.waitUntil(lambda: not mobile._busy, timeout=5000)
    assert "OSError: network is unreachable" in mobile.log.toPlainText()
    assert mobile.upload.isEnabled()
    assert mobile._job is None


# -- download and delete -----------------------------------------------------------------------


def test_download_saves_the_archive(mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path) -> None:
    _start(mobile, monkeypatch, qtbot, tmp_path)
    _complete(mobile, qtbot)
    target = tmp_path / "out" / "results.zip"
    target.parent.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(target), ""))
    mobile.download.click()
    qtbot.waitUntil(lambda: "saved" in mobile.log.toPlainText(), timeout=5000)
    assert target.read_bytes() == b"zip"
    # the archive is downloaded into app storage first, then exported to the picked destination
    local = tmp_path / "storage" / "downloads" / "autoclip-job-1.zip"
    assert local.read_bytes() == b"zip"
    assert FakeClient.instances[0].downloaded == [local]


def test_a_cancelled_save_dialog_keeps_the_archive_in_app_storage(
    mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path
) -> None:
    _start(mobile, monkeypatch, qtbot, tmp_path)
    _complete(mobile, qtbot)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: ("", ""))
    mobile.download.click()
    qtbot.waitUntil(lambda: not mobile._busy, timeout=5000)
    local = tmp_path / "storage" / "downloads" / "autoclip-job-1.zip"
    assert local.read_bytes() == b"zip"  # no destination: the archive stays where the app can share it
    assert "saved" in mobile.log.toPlainText()


def test_a_failing_download_is_reported(mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path) -> None:
    _start(mobile, monkeypatch, qtbot, tmp_path)
    _complete(mobile, qtbot)
    FakeClient.download_error = ServerError(409, "job not completed")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(tmp_path / "x.zip"), ""))
    mobile.download.click()
    qtbot.waitUntil(lambda: "server error 409" in mobile.log.toPlainText(), timeout=5000)


def test_downloading_before_a_job_does_nothing(mobile: MobileWindow) -> None:
    mobile._start_download()
    assert mobile._busy is False


def test_deleting_the_job_forgets_it(mobile: MobileWindow, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, tmp_path: Path) -> None:
    _start(mobile, monkeypatch, qtbot, tmp_path)
    mobile.delete.click()
    qtbot.waitUntil(lambda: mobile._job is None and not mobile._busy, timeout=5000)
    assert FakeClient.instances[0].deleted == ["job-1"]
    assert "job deleted from the server" in mobile.log.toPlainText()
    assert not mobile.delete.isEnabled()


def test_deleting_before_a_job_does_nothing(mobile: MobileWindow) -> None:
    mobile._start_delete()
    assert mobile._busy is False


# -- settings ----------------------------------------------------------------------------------


def test_the_saved_address_is_restored_at_startup(tmp_path: Path, qtbot: QtBot) -> None:
    path = str(tmp_path / "settings.ini")
    first = QSettings(path, QSettings.Format.IniFormat)
    first.setValue("server/url", "http://10.0.0.2:8000")
    first.setValue("server/username", "me")
    first.sync()
    win = MobileWindow(settings=QSettings(path, QSettings.Format.IniFormat), storage=tmp_path / "storage")
    qtbot.addWidget(win)
    assert win.server.text() == "http://10.0.0.2:8000"
    assert win.username.text() == "me"
    assert win.password.text() == ""


def test_closing_remembers_the_address_but_never_the_password(mobile: MobileWindow, tmp_path: Path) -> None:
    mobile.server.setText("http://192.168.1.10:8000")
    mobile.username.setText("me")
    mobile.password.setText("hunter2")
    mobile.close()
    saved = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    assert saved.value("server/url") == "http://192.168.1.10:8000"
    assert saved.value("server/username") == "me"
    assert "hunter2" not in Path(tmp_path / "settings.ini").read_text(encoding="utf-8")


# -- the application ---------------------------------------------------------------------------


def test_the_application_shows_the_window(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    shown: list[bool] = []

    class RecordingWindow(MobileWindow):
        def show(self) -> None:
            shown.append(True)
            super().show()

    application = QApplication.instance()
    assert isinstance(application, QApplication)
    monkeypatch.setattr(app_module, "MobileWindow", RecordingWindow)
    QTimer.singleShot(0, application.quit)
    assert app_module.main([]) == 0
    assert shown == [True]


def test_create_application_makes_one_when_none_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeApplication:
        """Stands in for QApplication when no instance exists yet."""

        made: list[list[str]] = []
        names: dict[str, str] = {}

        def __init__(self, argv: list[str]) -> None:
            self.argv = argv
            FakeApplication.made.append(argv)

        def setApplicationName(self, name: str) -> None:
            FakeApplication.names["name"] = name

        def setApplicationDisplayName(self, name: str) -> None:
            FakeApplication.names["display"] = name

        def setOrganizationName(self, name: str) -> None:
            FakeApplication.names["org"] = name

        @staticmethod
        def instance() -> None:
            return None

    monkeypatch.setattr(app_module, "QApplication", FakeApplication)
    app_module.create_application(["autoclip"])
    assert FakeApplication.made == [["autoclip"]]
    assert FakeApplication.names == {"name": "autoclip", "display": "autoclip", "org": "autoclip"}


# -- the file layer ----------------------------------------------------------------------------


def test_app_storage_is_an_absolute_folder() -> None:
    assert app_storage().is_absolute()


def test_app_storage_falls_back_to_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(QStandardPaths, "writableLocation", lambda *args: "")
    assert app_storage() == Path.home()


def test_a_picked_file_is_copied_into_storage(tmp_path: Path) -> None:
    source = tmp_path / "video.mp4"
    source.write_bytes(b"payload")
    target = copy_to_storage(str(source), tmp_path / "uploads")
    assert target == tmp_path / "uploads" / "video.mp4"
    assert target.read_bytes() == b"payload"


def test_an_unreadable_pick_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(OSError, match="cannot read"):
        copy_to_storage(str(tmp_path / "missing.mp4"), tmp_path / "uploads")


def test_a_copy_whose_target_cannot_be_opened_is_an_error(tmp_path: Path) -> None:
    source = tmp_path / "video.mp4"
    source.write_bytes(b"payload")
    (tmp_path / "uploads" / "video.mp4").mkdir(parents=True)  # a directory where the file goes
    with pytest.raises(OSError, match="cannot write"):
        copy_to_storage(str(source), tmp_path / "uploads")


@pytest.mark.parametrize(("written", "committed"), [(0, True), (7, False)])
def test_a_short_write_or_a_failed_commit_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, written: int, committed: bool
) -> None:
    class FakeSaveFile:
        """A writer that fails the way a full disk does."""

        def __init__(self, path: str) -> None:
            self.path = path

        def open(self, mode: object) -> bool:
            return True

        def write(self, chunk: bytes) -> int:
            return written

        def cancelWriting(self) -> None:
            pass

        def commit(self) -> bool:
            return committed

        def errorString(self) -> str:
            return "disk full"

    monkeypatch.setattr(window_module, "QSaveFile", FakeSaveFile)
    source = tmp_path / "video.mp4"
    source.write_bytes(b"payload")
    with pytest.raises(OSError, match="disk full"):
        copy_to_storage(str(source), tmp_path / "uploads")


def test_the_archive_is_exported_to_the_picked_destination(tmp_path: Path) -> None:
    source = tmp_path / "a.zip"
    source.write_bytes(b"zip")
    destination = tmp_path / "out" / "b.zip"
    destination.parent.mkdir()
    export_file(source, str(destination))
    assert destination.read_bytes() == b"zip"


def test_an_export_that_cannot_open_the_destination_is_an_error(tmp_path: Path) -> None:
    source = tmp_path / "a.zip"
    source.write_bytes(b"zip")
    with pytest.raises(OSError, match="cannot write"):
        export_file(source, str(tmp_path))  # a directory cannot be opened for writing


@pytest.mark.parametrize(("written", "committed"), [(0, True), (3, False)])
def test_a_short_export_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, written: int, committed: bool) -> None:
    class FakeSaveFile:
        """A destination that accepts the open but writes short or cannot commit."""

        def __init__(self, path: str) -> None:
            self.path = path

        def setDirectWriteFallback(self, enabled: bool) -> None:
            pass

        def open(self, mode: object) -> bool:
            return True

        def write(self, chunk: bytes) -> int:
            return written

        def cancelWriting(self) -> None:
            pass

        def commit(self) -> bool:
            return committed

        def errorString(self) -> str:
            return "disk full"

    monkeypatch.setattr(window_module, "QSaveFile", FakeSaveFile)
    source = tmp_path / "a.zip"
    source.write_bytes(b"zip")
    with pytest.raises(OSError, match="disk full"):
        export_file(source, str(tmp_path / "b.zip"))
