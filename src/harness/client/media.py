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
class Prepared:
    duration: float                  # of the original
    audio_wav: bytes = b""           # 16 kHz mono WAV; empty if there is no sound
    audio_cut: bool = False          # the sound was cut to max_audio_s
    frames: list[tuple[float, bytes]] | None = None   # (seconds, JPEG) for videos
    interval: float = 0.0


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


def _wav(path: Path, limits: MediaLimits) -> bytes:
    p = _run([_ffmpeg(), "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
              "-c:a", "pcm_s16le", "-t", str(limits.max_audio_s), "-f", "wav", "-"])
    if p.returncode != 0 or len(p.stdout) <= 44:
        err = p.stderr.decode("utf-8", "replace").strip().splitlines()
        raise MediaError(f"{path.name}: couldn't convert its sound ({err[-1] if err else 'no audio'})")
    return p.stdout


def prepare_audio(path: Path, limits: MediaLimits) -> Prepared:
    duration, _, audio = probe(path)
    if not audio:
        raise MediaError(f"{path.name} has no sound")
    return Prepared(duration, _wav(path, limits), audio_cut=duration > limits.max_audio_s + 0.5)


def prepare_video(path: Path, limits: MediaLimits) -> Prepared:
    duration, video, audio = probe(path)
    if not video:
        return prepare_audio(path, limits)          # e.g. an .mp4 with only sound
    interval = max(limits.frame_interval_s, duration / max(1, limits.max_frames))
    side = limits.frame_side
    scale = f"scale='min({side},iw)':'min({side},ih)':force_original_aspect_ratio=decrease"
    frames = []
    t = 0.0
    while len(frames) < limits.max_frames and (t < duration or not frames):
        # Seeking before the input jumps to the nearest keyframe and decodes from there: fast however
        # long the video is (a filter over the whole file would decode all of it).
        p = _run([_ffmpeg(), "-hide_banner", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(path), "-an",
                  "-frames:v", "1", "-vf", scale, "-q:v", "4", "-f", "image2pipe", "-c:v", "mjpeg", "-"], timeout=60)
        if p.returncode == 0 and p.stdout:
            frames.append((t, p.stdout))
        elif not frames and t == 0.0:
            err = p.stderr.decode("utf-8", "replace").strip().splitlines()
            raise MediaError(f"{path.name}: couldn't read its frames ({err[-1] if err else 'no frames'})")
        t += interval
    wav, cut = b"", False
    if audio:
        try:
            wav, cut = _wav(path, limits), duration > limits.max_audio_s + 0.5
        except MediaError:
            wav = b""
    return Prepared(duration, wav, audio_cut=cut, frames=frames, interval=interval)


def clock(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def audio_part(wav: bytes) -> dict:
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode(), "format": "wav"}}


def audio_seconds(part: dict) -> float:
    """Length of an input_audio part (16 kHz mono WAV), from its size."""
    data = (part.get("input_audio") or {}).get("data", "")
    return max(0.0, (len(data) * 3 / 4 - 44) / WAV_BYTES_PER_S)
