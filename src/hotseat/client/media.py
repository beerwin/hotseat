"""Audio and video attachments, prepared with ffmpeg.

Audio is converted to 16 kHz mono WAV (what speech and sound encoders take; small and always
decodable). A video becomes frames at an interval, scaled down, plus its sound track, so a model that
sees and hears gets both; llama.cpp's own video input passes only the frames.
"""

from __future__ import annotations

import base64
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

AUDIO_SUFFIXES = frozenset({".wav", ".mp3", ".flac", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".wma", ".aif",
                            ".aiff", ".mka", ".amr", ".caf"})
VIDEO_SUFFIXES = frozenset({".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".wmv", ".mpg", ".mpeg", ".flv",
                            ".3gp", ".ts", ".mts", ".m2ts", ".ogv"})
WAV_BYTES_PER_S = 16000 * 2          # 16 kHz, mono, 16-bit

INSTALL_HINT = {
    "win32": "install it with `winget install Gyan.FFmpeg`",
    "darwin": "install it with `brew install ffmpeg`",
}.get(sys.platform, "install it with your package manager (e.g. `sudo apt install ffmpeg`)")


class MediaError(Exception):
    """Why a media file can't be attached; shown to the user."""


@dataclass
class MediaLimits:
    max_audio_s: int = 600           # longer audio is cut (the model would spend thousands of tokens)
    frame_interval_s: float = 2.0    # one video frame every this many seconds…
    max_frames: int = 24             # …but no more than this many (the interval grows for long videos)
    frame_side: int = 448            # frames are scaled to fit this square (~250 tokens each)


@dataclass
class Clip:
    """Which part of a file to take, and how."""
    start: float = 0.0               # seconds
    end: float | None = None         # None: to the end
    sound: bool = True               # False: only a video's frames
    frames: bool = True              # False: only a video's sound
    reduce_noise: bool = False       # filter steady background noise out of the sound


# Rumble below speech, then ffmpeg's FFT denoiser. It removes steady noise (hiss, hum, a fan); other people
# talking are not noise to it. Measured on tone bursts in white noise at three levels: pauses get about ten
# times quieter and the tones lose 1-5%. Its noise tracking (tn=1) did almost nothing on the same sound.
NOISE_FILTER = "highpass=f=80,afftdn=nr=20:nf=-25"


def parse_time(value) -> float:
    """Seconds from 90, "90", "90s", "1:30" or "1:02:03.5"."""
    parts = re.sub(r"(?<=\d)\s*s$", "", str(value).strip()).split(":")
    try:
        if not 1 <= len(parts) <= 3:
            raise ValueError
        seconds = 0.0
        for p in parts:
            seconds = seconds * 60 + float(p)
    except ValueError:
        raise MediaError(f"{value!r} is not a time; use seconds (90) or minutes and seconds (1:30)") from None
    if not 0 <= seconds < float("inf"):
        raise MediaError(f"{value!r} is not a time in the file")
    return seconds


@dataclass
class Prepared:
    duration: float                  # of the original
    audio_wav: bytes = b""           # 16 kHz mono WAV; empty if there is no sound
    audio_cut: bool = False          # the sound was cut to max_audio_s
    frames: list[tuple[float, bytes]] | None = None   # (seconds, JPEG) for videos
    interval: float = 0.0
    start: float = 0.0               # the part taken, in the original's time
    end: float = 0.0


def ffmpeg_path() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    if sys.platform == "win32":      # winget installs it without always updating this process's PATH
        base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
        hits = sorted(base.glob("*FFmpeg*/**/bin/ffmpeg.exe")) if base.is_dir() else []
        if hits:
            return str(hits[-1])
    for p in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(p).is_file():
            return p
    return None


def _run(args: list[str], timeout: float = 300) -> subprocess.CompletedProcess:
    from ..backend.procutil import popen_kwargs
    kw = {k: v for k, v in popen_kwargs().items() if k == "creationflags"}   # no console window
    return subprocess.run(args, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL, **kw)


def _ffmpeg() -> str:
    exe = ffmpeg_path()
    if not exe:
        raise MediaError(f"audio and video need ffmpeg, which wasn't found; {INSTALL_HINT}")
    return exe


def probe(path: Path) -> tuple[float, bool, bool]:
    """(duration in seconds, has video, has audio), from ffmpeg's description of the file."""
    out = _run([_ffmpeg(), "-hide_banner", "-i", str(path)], timeout=60).stderr.decode("utf-8", "replace")
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", out)
    if not m:
        raise MediaError(f"{path.name} can't be read as audio or video")
    duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    video = bool(re.search(r"Stream #\S+.*: Video: (?!mjpeg|png)", out))   # cover art isn't video
    audio = bool(re.search(r"Stream #\S+.*: Audio:", out))
    return duration, video, audio


def _wav(path: Path, limits: MediaLimits, start: float = 0.0, length: float | None = None,
         reduce_noise: bool = False) -> bytes:
    seek = ["-ss", f"{start:.3f}"] if start else []
    take = limits.max_audio_s if length is None else min(length, limits.max_audio_s)
    p = _run([_ffmpeg(), "-hide_banner", "-loglevel", "error", *seek, "-i", str(path), "-vn",
              *(["-af", NOISE_FILTER] if reduce_noise else []), "-ac", "1", "-ar", "16000",
              "-c:a", "pcm_s16le", "-t", f"{take:g}", "-f", "wav", "-"])
    if p.returncode != 0 or len(p.stdout) <= 44:
        err = p.stderr.decode("utf-8", "replace").strip().splitlines()
        raise MediaError(f"{path.name}: couldn't convert its sound ({err[-1] if err else 'no audio'})")
    return p.stdout


def _span(path: Path, duration: float, clip: Clip) -> tuple[float, float]:
    end = duration if clip.end is None else min(clip.end, duration)
    if clip.start >= duration and clip.start > 0:
        raise MediaError(f"{path.name} is {clock(duration)} long; there is nothing at {clock(clip.start)}")
    if end <= clip.start and clip.end is not None:
        raise MediaError(f"the end ({clock(clip.end)}) must come after the start ({clock(clip.start)})")
    return clip.start, end


def prepare_audio(path: Path, limits: MediaLimits, clip: Clip | None = None) -> Prepared:
    clip = clip or Clip()
    duration, _, audio = probe(path)
    if not audio:
        raise MediaError(f"{path.name} has no sound")
    start, end = _span(path, duration, clip)
    wav = _wav(path, limits, start, None if clip.end is None else end - start, clip.reduce_noise)
    return Prepared(duration, wav, audio_cut=end - start > limits.max_audio_s + 0.5, start=start, end=end)


def prepare_video(path: Path, limits: MediaLimits, clip: Clip | None = None) -> Prepared:
    clip = clip or Clip()
    duration, video, audio = probe(path)
    if not video and not clip.sound:
        raise MediaError(f"{path.name} has no picture, only sound")
    if not video or not clip.frames:
        return prepare_audio(path, limits, clip)    # e.g. an .mp4 with only sound
    start, end = _span(path, duration, clip)
    interval = max(limits.frame_interval_s, (end - start) / max(1, limits.max_frames))
    side = limits.frame_side
    scale = f"scale='min({side},iw)':'min({side},ih)':force_original_aspect_ratio=decrease"
    frames = []
    t = start
    while len(frames) < limits.max_frames and (t < end or not frames):
        # Seeking before the input jumps to the nearest keyframe and decodes from there: fast however
        # long the video is (a filter over the whole file would decode all of it).
        p = _run([_ffmpeg(), "-hide_banner", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(path), "-an",
                  "-frames:v", "1", "-vf", scale, "-q:v", "4", "-f", "image2pipe", "-c:v", "mjpeg", "-"], timeout=60)
        if p.returncode == 0 and p.stdout:
            frames.append((t, p.stdout))
        elif not frames and t == start:
            err = p.stderr.decode("utf-8", "replace").strip().splitlines()
            raise MediaError(f"{path.name}: couldn't read its frames ({err[-1] if err else 'no frames'})")
        t += interval
    wav, cut = b"", False
    if audio and clip.sound:
        try:
            wav = _wav(path, limits, start, None if clip.end is None else end - start, clip.reduce_noise)
            cut = end - start > limits.max_audio_s + 0.5
        except MediaError:
            wav = b""
    return Prepared(duration, wav, audio_cut=cut, frames=frames, interval=interval, start=start, end=end)


def clock(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def audio_part(wav: bytes) -> dict:
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode(), "format": "wav"}}


def audio_seconds(part: dict) -> float:
    """Length of an input_audio part (16 kHz mono WAV), from its size."""
    data = (part.get("input_audio") or {}).get("data", "")
    return max(0.0, (len(data) * 3 / 4 - 44) / WAV_BYTES_PER_S)
