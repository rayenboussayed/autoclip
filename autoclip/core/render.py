"""Rendering one clip: layout on the output canvas, captions, title, fades, encode and cover image."""

from __future__ import annotations

import functools
import logging
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .audio import Timeline, build_audio, compute_keep, enhance_audio
from .captions import Y_CENTER, build_captions, caption_cues, render_text_image, safe_top
from .config import VideoCfg
from .derive.constants import (
    BACKGROUND_BLUR,
    BACKGROUND_DIM,
    audio_fade_seconds,
    output_fps,
    quality_profile,
    quality_short_side,
    title_display_seconds,
    video_fade_seconds,
)
from .derive.policy import background_kind
from .fonts import covers_letters, find_font, find_shared_font
from .log import safe_path_text, speed_text, traced
from .media import AUDIO_SR
from .models import Encoder, RenderJob, Span, Word
from .store import Cache, Store


#: A MoviePy clip. MoviePy ships no type stubs, so this Protocol describes the surface autoclip uses.
class MoviePyClip(Protocol):
    w: int
    h: int
    duration: float
    fps: float

    def with_effects(self, _effects: list[object]) -> MoviePyClip: ...

    def with_audio(self, audio: object) -> MoviePyClip: ...

    def with_duration(self, duration: float) -> MoviePyClip: ...

    def with_position(self, pos: object) -> MoviePyClip: ...

    def without_mask(self) -> MoviePyClip: ...

    def subclipped(self, start: float, end: float) -> MoviePyClip: ...

    def image_transform(self, _func: object) -> MoviePyClip: ...

    def write_videofile(self, *args: object, **kwargs: object) -> None: ...

    def save_frame(self, filename: str, t: float = 0.0, with_mask: bool = True) -> None: ...

    def get_frame(self, t: float = 0.0) -> np.ndarray: ...


log = logging.getLogger("autoclip")


def even(v: float) -> int:
    """Nearest even integer >= 2 (H.264 with yuv420p needs even dimensions)."""
    return max(2, round(v / 2) * 2)


def canvas_size(aspect: str, short_side: int, src_w: int, src_h: int, *, fill: bool = False) -> tuple[int, int]:
    """Output ``(width, height)`` for an ``aspect`` such as "9:16" ("original" keeps the source size).

    The source is never enlarged: the requested canvas is scaled down as a whole - keeping its aspect -
    until the source just covers it (``fill``) or fits inside it (``fit``). A 720p source therefore stays
    720p instead of being blown up before encoding again.
    """
    if aspect == "original" or (src_w <= 0 or src_h <= 0):
        return even(src_w), even(src_h)
    a, _, b = aspect.partition(":")
    ratio = float(a) / float(b)
    w, h = (short_side, short_side / ratio) if ratio < 1 else (short_side * ratio, short_side)
    scale = max(w / src_w, h / src_h) if fill else min(w / src_w, h / src_h)
    if scale > 1:
        w, h = w / scale, h / scale
    return even(w), even(h)


def estimate_render_bytes(size: tuple[int, int], seconds: float) -> int:
    """Rough peak RAM of one render job, measured against real 720p-1080p MoviePy/OpenCV renders.

    Interpreter + libraries, ~24 frame buffers in flight, ~10 s of decoded audio in a handful of copies, caption band.
    """
    w, h = size
    return int(220 * (1 << 20) + 24 * w * h * 3 + 10 * seconds * AUDIO_SR * 4 + 3 * w * (h // 4) * 4)


def blur_function(sigma: float, dim: float) -> Callable[[np.ndarray], np.ndarray]:
    """Frame function: Gaussian blur followed by dimming (OpenCV, which is much faster than Pillow's)."""
    import cv2

    return lambda frame: (cv2.GaussianBlur(frame, (0, 0), sigma) * (1 - dim)).astype(np.uint8)


@functools.cache
def _resize_effect() -> type:
    """MoviePy ``Resize`` using OpenCV instead of Pillow-LANCZOS (about 5x faster per frame)."""
    import cv2
    from moviepy import vfx

    class CvResize(vfx.Resize):  # type: ignore[misc]
        """``vfx.Resize`` with ``cv2.resize`` (INTER_AREA when shrinking, INTER_LINEAR when enlarging)."""

        def resizer(self, pic: Any, new_size: Any) -> Any:
            w, h = (round(v) for v in new_size)
            shrinking = w * h < pic.shape[0] * pic.shape[1]
            return cv2.resize(pic, (w, h), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)

    return CvResize


def resize_to(clip: MoviePyClip, w: int, h: int) -> MoviePyClip:
    """Resize a MoviePy clip to exactly ``w x h``."""
    return clip.with_effects([_resize_effect()(new_size=(int(w), int(h)))])


def fill_to(clip: MoviePyClip, w: int, h: int) -> MoviePyClip:
    """Scale ``clip`` to cover ``w x h`` and centre-crop."""
    from moviepy import vfx

    scale = max(w / clip.w, h / clip.h)
    big = resize_to(clip, max(w, math.ceil(clip.w * scale)), max(h, math.ceil(clip.h * scale)))
    return big.with_effects([vfx.Crop(x_center=big.w / 2, y_center=big.h / 2, width=w, height=h)])


def layout(fg: MoviePyClip, size: tuple[int, int], cfg: VideoCfg, duration: float) -> list[MoviePyClip]:
    """Video layers on the canvas: filled, or the whole frame on a blurred / coloured / image background."""
    from moviepy import ColorClip, ImageClip
    from PIL import ImageColor

    w, h = size
    if cfg.layout == "fill":
        return [fill_to(fg, w, h)]
    scale = min(w / fg.w, h / fg.h)
    front = fg if abs(scale - 1) < 1e-3 else resize_to(fg, even(fg.w * scale), even(fg.h * scale))
    if (front.w, front.h) == (w, h):
        return [front]
    bg = cfg.background
    kind = background_kind(bg)
    if kind == "color":
        back = ColorClip((w, h), color=ImageColor.getrgb(bg)[:3]).with_duration(duration)
    elif kind == "image":
        try:
            back = fill_to(ImageClip(bg).with_duration(duration), w, h)
        except Exception as e:  # a missing image must not cost the clip
            log.warning("background image '%s' unavailable (%s): using blur", bg, e)
            small = fill_to(fg, max(2, even(w / 6)), max(2, even(h / 6)))
            back = resize_to(small.image_transform(blur_function(max(0.5, BACKGROUND_BLUR / 6), BACKGROUND_DIM)), w, h)
    else:  # blur at 1/6 resolution, then scale up: 6x less work, same look
        small = fill_to(fg, max(2, even(w / 6)), max(2, even(h / 6)))
        back = resize_to(small.image_transform(blur_function(max(0.5, BACKGROUND_BLUR / 6), BACKGROUND_DIM)), w, h)
    return [back, front.with_position("center")]


def _is_hevc(name: str) -> bool:
    """Whether an ffmpeg encoder name is an H.265/HEVC one."""
    lowered = name.lower()
    return "265" in lowered or "hevc" in lowered


@traced("encode_video")
def encode(comp: MoviePyClip, dst: Path, fps: float, encoder: Encoder, threads: int, video: VideoCfg, quality: str) -> None:
    """Write the chosen codec + AAC (yuv420p; faststart and the ``hvc1`` tag for MP4) with the ``encoder``."""
    t0 = time.perf_counter()
    mp4 = dst.suffix.lower() == ".mp4"
    # Write to a ``.part`` sibling (keeping the container extension so ffmpeg infers the muxer) and
    # rename on success so a killed job leaves no half-written clip.
    target = dst.with_name(f"{dst.stem}.part{dst.suffix}")
    # MoviePy derives its temporary audio from the *file name* (not the full path) and places it in the
    # current working directory, so two same-stem clips rendered concurrently (e.g. short/talk/x.mp4 and
    # long/talk/x.mp4) raced each other and one lost its temp audio mid-encode. Give the temp audio a
    # unique path next to the output instead.
    import uuid

    temp_audio = target.with_name(f".{target.stem}.{os.getpid()}-{uuid.uuid4().hex}.temp-audio.m4a")
    # MoviePy's ``write_videofile`` ignores its ``pixel_format`` argument, so a mask-bearing
    # CompositeVideoClip would otherwise reach libx265 as raw ``rgba`` (i444). Forcing the
    # output format here is what keeps HEVC encoders from rejecting the input.
    params = ["-pix_fmt", "yuv420p", *encoder.params]
    if mp4 and _is_hevc(encoder.name):
        params += ["-tag:v", "hvc1"]  # QuickTime/Safari only play HEVC in MP4 with this tag
    if mp4:
        params += ["-movflags", "+faststart"]
    try:
        comp.write_videofile(
            str(target),
            fps=fps,
            codec=encoder.name,
            audio_codec="aac",
            audio_bitrate=f"{quality_profile(quality).aac_bitrate_kbps}k",
            preset=encoder.preset,
            pixel_format="yuv420p",
            threads=threads,
            ffmpeg_params=params,
            temp_audiofile=str(temp_audio),
            logger=None,
        )
    finally:
        temp_audio.unlink(missing_ok=True)
    log.info(
        "  encoded %.1fs of video in %.1fs (%s, %s, %d threads)",
        comp.duration,
        time.perf_counter() - t0,
        speed_text(comp.duration, time.perf_counter() - t0),
        encoder.name,
        threads,
    )
    if target.exists():
        target.replace(dst)
        log.info("encoded output: %s", safe_path_text(dst))


@traced("render_clip")
def render_clip(vclip: MoviePyClip, job: RenderJob, store: Store, cache: Cache) -> tuple[tuple[int, int], list[Span]]:
    """Render one clip: enhance audio, cut pauses/fillers, lay out, caption, fade, encode, cover image.

    Args:
        vclip: Open MoviePy ``VideoFileClip`` of the source (audio disabled).
        job: What to render and with which settings; ``job.moment.trimmed`` is set to the final length.
        store / cache: Transcript words come from ``store``; caption sprites are cached in ``cache``.

    Returns:
        The output ``(width, height)`` and the caption lines on the trimmed timeline.
    """
    from moviepy import AudioArrayClip, CompositeVideoClip, ImageClip, afx, concatenate_videoclips, vfx

    moment, cfg, src, dst, threads, has_audio = job.moment, job.cfg, job.src, job.dst, job.threads, job.has_audio
    kcfg = cfg.clips.kind(job.kind)  # the length the clip may have
    start, dur = moment.start, moment.end - moment.start
    has_audio = has_audio and not cfg.skip.audio  # a muted clip needs no decoding either
    title_on = not cfg.skip.title
    words = [Word(w.start - start, w.end - start, w.text, w.pseudo) for w in store.window_words(moment.start, moment.end)]
    # Only build font candidates when captions or a title actually need a shared font.
    font_candidates: list[str] = []
    if cfg.captions.enabled or (title_on and moment.title):
        font_candidates = [w.text.upper() if cfg.captions.uppercase else w.text for w in words]
        if title_on and moment.title:
            font_candidates.append(moment.title)
    font = find_shared_font(font_candidates) if (cfg.captions.enabled or (title_on and moment.title)) else None
    audio = (
        enhance_audio(
            src,
            start,
            dur,
            threads,
            enhance=not cfg.skip.audio_enhance and not job.audio_ready,
            denoise=not cfg.skip.denoise and not job.audio_ready,
        )
        if has_audio
        else None
    )
    keep = compute_keep(audio, words, dur, job.fillers, kcfg.min_seconds) if audio is not None and not cfg.skip.pauses else [(0.0, dur)]

    parts, kept = [], []  # clamp to the real video stream: containers often report a slightly longer duration
    for a, b in keep:
        end = min(start + b, float(vclip.duration))
        if end - (start + a) > 0.05:
            parts.append(vclip.subclipped(start + a, end))
            kept.append((a, end - start))
    if not parts:
        raise ValueError(f"window {start:.1f}-{moment.end:.1f}s lies outside the video")
    fg = concatenate_videoclips(parts) if len(parts) > 1 else parts[0]
    moment.trimmed = round(float(fg.duration), 2)
    if moment.trimmed < kcfg.min_seconds - 0.5:
        log.info("clip is %.1fs, shorter than the requested %s minimum of %.0fs", moment.trimmed, job.kind, kcfg.min_seconds)
    size = canvas_size(
        job.aspect,
        quality_short_side(cfg.quality),
        vclip.w,
        vclip.h,
        fill=cfg.video.layout == "fill",
    )
    overlays = []
    timeline = Timeline(kept)
    if cfg.captions.enabled and words:
        captions, lines = build_captions(words, timeline, cfg, cache, size, fg.duration, fillers=job.fillers, font=font)
    else:
        # skip.caption only removes the burn: the transcript still produces the .srt sidecar.
        captions, lines = None, caption_cues(words, timeline, cfg, size, job.fillers) if words else []
    if captions is not None:
        overlays.append(captions)
    title_display = title_display_seconds(moment.title, fg.duration) if (title_on and moment.title) else 0.0
    if title_on and moment.title:
        cc = cfg.captions
        title_font = font if font is not None and covers_letters(font, moment.title) else find_font(moment.title)
        art = render_text_image(moment.title, title_font, int(min(size) / 13), cc, int(size[0] * 0.92))
        top = safe_top(Y_CENTER["top"], size[1], size[0], cc, art.shape[0])
        overlays.append(ImageClip(art).with_duration(title_display).with_position(("center", top)))

    comp = CompositeVideoClip(layout(fg, size, cfg.video, fg.duration) + overlays, size=size).with_duration(fg.duration)
    if not cfg.skip.fade:
        video_fade = video_fade_seconds(fg.duration, kind=job.kind)
        comp = comp.with_effects([vfx.FadeIn(video_fade), vfx.FadeOut(video_fade)])
    if audio is not None:
        mono = build_audio(audio, kept, fg.duration)
        del audio  # the full-window array is no longer needed while the clip is encoded
        sound = AudioArrayClip(np.stack([mono, mono], axis=1), fps=AUDIO_SR)
        if not cfg.skip.fade:
            audio_fade = audio_fade_seconds(fg.duration)
            sound = sound.with_effects([afx.AudioFadeIn(audio_fade), afx.AudioFadeOut(audio_fade)])
        comp = comp.with_audio(sound)
    fps = output_fps(vclip.fps, cfg.quality)
    # Flattening here drops the per-overlay alpha from the frames MoviePy sends to ffmpeg,
    # so the encoder never sees an rgba/i444 stream (libx265 main profile rejects i444).
    comp = comp.without_mask()
    cover_t = min(
        max(0.5, title_display / 2 if title_on and moment.title else 1.0),
        max(0.0, fg.duration - 0.1),
    )
    comp.save_frame(str(dst.with_suffix(".jpg")), t=cover_t, with_mask=False)
    encode(comp, dst, float(fps), job.encoder, threads, cfg.video, cfg.quality)
    del comp  # release the composite's frame buffer before returning
    return size, lines
