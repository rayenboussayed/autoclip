"""Constants shared by the transcript submodules."""

from __future__ import annotations

import re

WHISPER_SR = 16000  # Whisper models expect 16 kHz mono audio
CJK = "\u3040-\u30ff\u3400-\u9fff\u0e00-\u0e7f"  # scripts written without spaces: Japanese, Chinese, Thai
SRT_TIME = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{1,3})\s*-->\s*(\d+):(\d\d):(\d\d)[,.](\d{1,3})")
WHISPER_RAM_MB = {"tiny": 400, "base": 500, "small": 1100, "medium": 2600, "large-v3": 4200}
WHISPER_NEVER_FIT = frozenset({"base"})
TRANSCRIPT_CACHE_FORMAT = 2

__all__ = ["CJK", "SRT_TIME", "TRANSCRIPT_CACHE_FORMAT", "WHISPER_NEVER_FIT", "WHISPER_RAM_MB", "WHISPER_SR"]
