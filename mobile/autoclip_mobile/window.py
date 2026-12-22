"""The mobile window: choose a video, upload it, follow the job, download the result.

The thin client of the autoclip server. It runs on a phone, so it must not import the engine
(see :mod:`autoclip_mobile.api`); the heavy work happens on the server it talks to.

Every blocking call (copy, upload, poll, download) runs on a short-lived worker thread and comes
back through a Qt signal - the UI thread never waits on the network or on a gigabyte copy.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QFile, QFileInfo, QIODevice, QObject, QSaveFile, QSettings, QStandardPaths, QTimer, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from autoclip_mobile.api import CHUNK, Client, Credentials, JobStatus, ServerError, normalize_base_url

#: Which files the picker offers (the server accepts anything its engine can read).
VIDEO_FILTER = "Videos (*.mp4 *.mkv *.webm *.mov *.m4v *.avi);;All files (*)"


# -- files -------------------------------------------------------------------------------------
# Android hands the picker back a content:// URI and iOS a security-scoped URL: Python's open()
# cannot read either, only Qt's QFile, and the grant may end when the dialog closes. So a picked
# file is copied into the app's own storage at once, and a saved one is written back through QFile.


def app_storage() -> Path:
    """The app's private storage - the one place a phone lets it write without a picker."""
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    return Path(base or Path.home())


def copy_to_storage(source: str, target_dir: Path) -> Path:
    """Copy a picked file into ``target_dir`` (chunked) and return its real path."""
    origin = QFile(source)
    if not origin.open(QIODevice.OpenModeFlag.ReadOnly):
        raise OSError(f"cannot read {source}: {origin.errorString()}")
    try:
        name = Path(QFileInfo(source).fileName()).name or "input.bin"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / name
        writer = QSaveFile(str(target))
        if not writer.open(QIODevice.OpenModeFlag.WriteOnly):
            raise OSError(f"cannot write {target}: {writer.errorString()}")
        while chunk := origin.read(CHUNK).data():
            if writer.write(chunk) != len(chunk):
                writer.cancelWriting()
                raise OSError(f"cannot write {target}: {writer.errorString()}")
        if not writer.commit():
            raise OSError(f"cannot write {target}: {writer.errorString()}")
    finally:
        origin.close()
    return target


def export_file(source: Path, destination: str) -> None:
    """Write ``source`` to the destination the save picker returned (a path or a content URI).

    ``QSaveFile`` writes a temporary file and renames it, so a failure leaves an existing
    destination untouched. A content provider cannot always rename, so there it falls back to a
    direct write (the archive stays in app storage for a retry either way).
    """
    target = QSaveFile(destination)
    target.setDirectWriteFallback(True)
    if not target.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(f"cannot write {destination}: {target.errorString()}")
    with source.open("rb") as reader:
        while chunk := reader.read(CHUNK):
            if target.write(chunk) != len(chunk):
                message = target.errorString()
                target.cancelWriting()
                raise OSError(f"cannot write {destination}: {message}")
    if not target.commit():
        raise OSError(f"cannot write {destination}: {target.errorString()}")


# -- threading ---------------------------------------------------------------------------------

#: Consecutive failed polls after which a job is no longer followed (the server may have dropped it).
MAX_POLL_FAILURES = 5


class _Signals(QObject):
    """The outcome of one background call, delivered on the UI thread."""

    done = Signal(object)
    failed = Signal(object)


def _run(work: Callable[[], object], signals: _Signals) -> None:
    """Run ``work`` off the UI thread and report through ``signals``.

    ``signals`` is captured by the closure and deleted after delivery. It is deliberately not
    parented to the window: a call that outlives a closed window must not emit into a deleted
    object (Qt drops the connection of a destroyed receiver on its own).
    """

    def target() -> None:
        try:
            signals.done.emit(work())
        except Exception as error:  # isolation boundary: every failure becomes a message, never a crash
            signals.failed.emit(error)
        finally:
            signals.deleteLater()

    threading.Thread(target=target, daemon=True).start()


def _describe(error: BaseException) -> str:
    """A short, user-readable error (the server's own text wins over a bare status code)."""
    if isinstance(error, ServerError):
        return f"server error {error.status}: {error.message}"
    return f"{type(error).__name__}: {error}"


# -- the window --------------------------------------------------------------------------------


class MobileWindow(QWidget):
    """The one window of the mobile client."""

    #: How often a running job is polled.
    POLL_MS = 1000

    def __init__(self, *, settings: QSettings | None = None, storage: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("autoclip")
        self._settings = settings if settings is not None else QSettings("autoclip", "mobile")
        self._storage = storage if storage is not None else app_storage()
        self._picked: str | None = None
        self._staged: Path | None = None
        self._job: str | None = None
        self._client: Client | None = None
        self._busy = False
        self._completed = False
        self._failures = 0
        self._timer = QTimer(self)
        self._timer.setInterval(self.POLL_MS)
        self._timer.timeout.connect(self._poll)
        self._build_ui()
        self._restore()

    # -- construction --------------------------------------------------------------------------

    def _build_ui(self) -> None:
        """Lay the window out: server form, video picker, actions, progress, log."""
        self.server = QLineEdit()
        self.server.setPlaceholderText("http://192.168.1.10:8000")
        self.username = QLineEdit()
        self.username.setPlaceholderText("optional")
        self.password = QLineEdit()
        self.password.setPlaceholderText("optional")
        self.password.setEchoMode(QLineEdit.EchoMode.Password)

        form = QFormLayout()
        form.addRow("Server", self.server)
        form.addRow("User", self.username)
        form.addRow("Password", self.password)
        server_box = QGroupBox("Server")
        server_box.setLayout(form)

        self.choose = QPushButton("Choose video…")
        self.video_label = QLabel("no video chosen")
        self.video_label.setWordWrap(True)
        picker = QHBoxLayout()
        picker.addWidget(self.choose)
        picker.addWidget(self.video_label, 1)

        self.upload = QPushButton("Upload and process")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.status = QLabel("ready")
        self.status.setWordWrap(True)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.download = QPushButton("Download results")
        self.download.setEnabled(False)
        self.delete = QPushButton("Delete job on server")
        self.delete.setEnabled(False)

        layout = QVBoxLayout(self)
        layout.addWidget(server_box)
        layout.addLayout(picker)
        layout.addWidget(self.upload)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addWidget(self.log, 1)
        layout.addWidget(self.download)
        layout.addWidget(self.delete)

        self.choose.clicked.connect(self._choose_video)
        self.upload.clicked.connect(self._start_upload)
        self.download.clicked.connect(self._start_download)
        self.delete.clicked.connect(self._start_delete)

    def _restore(self) -> None:
        """Reload the last server address and user (never the password: QSettings is plain text)."""
        self.server.setText(str(self._settings.value("server/url", "")))
        self.username.setText(str(self._settings.value("server/username", "")))

    def _save(self) -> None:
        """Remember the server address and user for the next launch (flushed at once)."""
        self._settings.setValue("server/url", self.server.text().strip())
        self._settings.setValue("server/username", self.username.text().strip())
        self._settings.sync()

    # -- helpers -------------------------------------------------------------------------------

    def _note(self, message: str) -> None:
        """Append one line to the log and show it as the status."""
        self.log.appendPlainText(message)
        self.status.setText(message)

    def _set_busy(self, busy: bool) -> None:
        """Disable the actions that would collide with the call in flight."""
        self._busy = busy
        self.upload.setEnabled(not busy and self._staged is not None)
        self.choose.setEnabled(not busy)
        self.download.setEnabled(not busy and self._completed)
        self.delete.setEnabled(not busy and self._job is not None)

    def _make_client(self) -> Client | None:
        """The client for the current fields, or None (with a message) when they are invalid."""
        try:
            url = normalize_base_url(self.server.text())
        except ValueError as error:
            self._note(str(error))
            return None
        username, password = self.username.text(), self.password.text()
        if password and not username:
            self._note("enter a user name for the password")
            return None
        if not (username.isascii() and password.isascii()):
            # the server decodes Basic credentials as ASCII: anything else can never authenticate
            self._note("the server only accepts ASCII credentials")
            return None
        credentials = Credentials(username, password) if username else None
        self.server.setText(url)
        self._save()
        return Client(url, credentials=credentials)

    def _background(self, work: Callable[[], object], on_done: Callable[[object], None]) -> None:
        """Run ``work`` in a thread and hand its result (or error) back to the UI."""
        signals = _Signals()
        signals.done.connect(on_done)
        signals.failed.connect(self._failed)
        _run(work, signals)

    # -- actions -------------------------------------------------------------------------------

    def _choose_video(self) -> None:
        """Ask for the video and copy it into app storage at once.

        The picker returns a content URI (Android) or a security-scoped URL (iOS) whose access
        grant may end when the dialog closes, so the copy happens now, not at upload time.
        """
        path, _ = QFileDialog.getOpenFileName(self, "Choose a video", "", VIDEO_FILTER)
        if not path:
            return
        self._picked = path
        self._staged = None
        self.video_label.setText(QFileInfo(path).fileName())
        self._set_busy(True)
        self._note(f"copying {QFileInfo(path).fileName()}…")
        uploads = self._storage / "uploads"
        self._background(lambda: copy_to_storage(path, uploads), self._staged_ready)

    def _staged_ready(self, result: object) -> None:
        """The picked file is readable under its real path: uploading may start."""
        self._staged = Path(str(result))
        self._note(f"ready to upload {self._staged.name}")
        self._set_busy(False)

    def _start_upload(self) -> None:
        """Upload the staged video and create a job."""
        if self._staged is None:
            self._note("choose a video first")
            return
        client = self._make_client()
        if client is None:
            return
        self._client = client
        self._job = None
        self._completed = False
        self._failures = 0
        self._timer.stop()  # a previous job is no longer followed
        self.progress.setValue(0)
        self._set_busy(True)
        staged = self._staged
        self._note(f"uploading {staged.name}…")

        def work() -> object:
            try:
                return client.submit(staged)
            finally:
                # the staged copy exists only for the upload: the phone keeps no second copy,
                # whether the upload succeeded or not (a retry picks the video again)
                staged.unlink(missing_ok=True)

        self._background(work, self._uploaded)

    def _uploaded(self, result: object) -> None:
        """A job was created: start following it."""
        self._job = str(result)
        self._staged = None
        self._note(f"job {self._job} queued")
        self._timer.start()
        self._set_busy(False)

    def _poll(self) -> None:
        """Fetch the job status (skipped while another call is in flight)."""
        job, client = self._job, self._client
        if self._busy or job is None or client is None:
            return
        self._set_busy(True)
        self._background(lambda: client.status(job), self._polled)

    def _polled(self, result: object) -> None:
        """Show the status; stop following when the job finished."""
        if isinstance(result, JobStatus):
            self._failures = 0
            self.progress.setValue(round(result.percent))
            self.status.setText(f"{result.step}: {result.message} ({result.percent:.0f}%)")
            if result.finished:
                self._timer.stop()
                if result.state == "completed":
                    self._completed = True
                    self.progress.setValue(100)
                    self._note(f"finished: {len(result.outputs)} output file(s)")
                else:
                    self._note(f"{result.state}: {result.error or result.message}")
        self._set_busy(False)

    def _start_download(self) -> None:
        """Download the result archive and save it where the user asks."""
        job, client = self._job, self._client
        if job is None or client is None:
            return
        downloads = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation)
        suggested = str(Path(downloads or Path.home()) / f"autoclip-{job}.zip")
        destination, _ = QFileDialog.getSaveFileName(self, "Save results", suggested, "ZIP archive (*.zip)")
        local = self._storage / "downloads" / f"autoclip-{job}.zip"
        self._set_busy(True)
        self._note(f"downloading to {destination or local}…")

        def work() -> object:
            # The download into app storage is atomic; the export is committed by QSaveFile where
            # the destination supports it, and the archive stays for a retry either way.
            saved = client.download(job, local)
            if destination:
                export_file(saved, destination)
                return Path(destination)
            return saved

        self._background(work, self._downloaded)

    def _downloaded(self, result: object) -> None:
        """The archive is on disk."""
        self._note(f"saved {result}")
        self._set_busy(False)

    def _start_delete(self) -> None:
        """Remove the job and its files from the server."""
        job, client = self._job, self._client
        if job is None or client is None:
            return
        self._set_busy(True)
        self._background(lambda: client.delete(job), self._deleted)

    def _deleted(self, _result: object) -> None:
        """The server removed the job: forget it."""
        self._job = None
        self._completed = False
        self._timer.stop()
        self._note("job deleted from the server")
        self._set_busy(False)

    def _failed(self, error: BaseException) -> None:
        """A background call failed: report it, and stop following a job that keeps failing."""
        self._note(_describe(error))
        if self._job is not None:
            self._failures += 1
            if self._failures >= MAX_POLL_FAILURES:
                self._timer.stop()
                self._note("giving up on the job after repeated failures")
        self._set_busy(False)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Stop polling and remember the address when the window closes."""
        self._timer.stop()
        self._save()
        super().closeEvent(event)
