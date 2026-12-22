"""The autoclip mobile thin client.

Uploads a video to an autoclip server, follows the job and downloads the result. It depends on
PySide6 and the standard library only - never on :mod:`autoclip.core`, whose compiled
dependencies have no mobile wheels.
"""

from __future__ import annotations

__all__ = ["api", "app", "window"]
