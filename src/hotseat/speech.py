"""Speech models: what is said in a recording, with whisper.cpp's whisper-cli (config/speech.yaml).

Each recording is one whisper-cli run, so nothing stays in memory between them. A CPU runner works next to
the loaded language model; one marked `gpu: true` gets the machine to itself, as a picture does."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import PLATFORM, for_platform
from .images import ImageRunner, _str_list, _tail

log = logging.getLogger(__name__)

NATIVE_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg"}     # whisper-cli reads these itself
FORMATS = ("json", "text", "verbose_json", "srt", "vtt")
_LANGUAGE = re.compile(r"[A-Za-z]{2,20}")


class SpeechRunner(ImageRunner):
    """A whisper.cpp build: its whisper-cli program."""
    gpu: bool = False                  # needs the GPU's memory: the language model is unloaded meanwhile


class SpeechModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = ""
    description: str = ""
    model: str                         # the ggml file (whisper-cli -m)
    runner: list[str] = Field(default_factory=list)   # tried in order: the first present here is used
    language: str = "auto"             # used when a request names none; auto: detected from the first 30 s
    args: list[str] = Field(default_factory=list)     # any other whisper-cli flags
    # The language model the client's transcribe tool has correct misheard words (a model id, or auto:chat for
    # Hotseat's choice; "": none). The endpoint itself always gives the raw transcript.
    proofread_with: str = "auto:chat"

    @field_validator("model", mode="before")
    @classmethod
    def _file(cls, v):
        return str(for_platform(v) or "")

    @field_validator("runner", "args", mode="before")
    @classmethod
    def _lists(cls, v):
        return _str_list(v)


class SpeechSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default: str | None = None         # the model to use when a request names none (not set: the first)
    runners: dict[str, SpeechRunner] = Field(default_factory=dict)
    models: dict[str, SpeechModel] = Field(default_factory=dict)
    base_dir: Path = Field(default=Path("."), exclude=True)   # relative paths are resolved against this

    def resolve(self, p: str) -> Path:
        path = Path(os.path.expandvars(os.path.expanduser(p)))
        return path if path.is_absolute() else (self.base_dir / path).resolve()

    def ordered(self) -> list[SpeechModel]:
        """The models, the default one first."""
        return sorted(self.models.values(), key=lambda m: m.id != self.default)

    def pick(self, model_id: str | None) -> SpeechModel:
        """The model asked for. No name, or OpenAI's (whisper-1), means the default one, or if it can't run here
        the first that can."""
        if not self.models:
            raise KeyError("no speech models; add them to speech.yaml")
        if model_id in self.models:
            return self.models[model_id]
        if model_id in (None, "", "auto", "whisper-1"):
            return next((m for m in self.ordered() if not self.problem(m)), self.ordered()[0])
        raise KeyError(f"unknown speech model {model_id!r}; known: {', '.join(self.models)}")

    def runner_for(self, m: SpeechModel) -> tuple[str, SpeechRunner]:
        names = m.runner or list(self.runners)
        for n in names:
            r = self.runners.get(n)
            if r is None:
                raise FileNotFoundError(f"{m.id}: unknown runner {n!r}; known: {', '.join(self.runners) or 'none'}")
            if r.path and self.resolve(r.path).is_file():
                return n, r
        raise FileNotFoundError(f"no runner for {m.id} on this system ({PLATFORM}): {', '.join(names) or 'none listed'}")

    def problem(self, m: SpeechModel) -> str:
        """Why the model can't run here, or ""."""
        try:
            self.runner_for(m)
        except FileNotFoundError as e:
            return str(e)
        path = self.resolve(m.model)
        return "" if path.is_file() else f"{m.id}: missing file: {path}"


def load_speech(path: Path) -> SpeechSettings:
    """The speech models; none when the file doesn't exist."""
    if not path.is_file():
        return SpeechSettings(base_dir=path.parent)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = {k: dict(v or {}, id=k) for k, v in (data.get("models") or {}).items()}
    return SpeechSettings(default=data.get("default"), runners=data.get("runners") or {}, models=models, base_dir=path.parent)


@dataclass
class Segment:
    start: float                       # seconds
    end: float
    text: str


@dataclass
class Transcript:
    model: str
    runner: str
    language: str                      # what was spoken, as detected or asked for (hu, en, …)
    seconds: float                     # how long it took
    segments: list[Segment]

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments)

    @property
    def duration(self) -> float:
        return self.segments[-1].end if self.segments else 0.0


class SpeechError(Exception):
    pass


def check_language(language: str) -> str:
    """A language for whisper-cli: a code (hu) or an English name (hungarian)."""
    if not _LANGUAGE.fullmatch(language):
        raise ValueError(f"language {language!r}: use a code such as hu or en, or leave it out")
    return language.lower()


def _clock(seconds: float, sep: str) -> str:
    ms = max(0, round(seconds * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{sep}{ms % 1000:03d}"


def to_srt(segments: list[Segment], offset: float = 0.0) -> str:
    return "\n".join(f"{i}\n{_clock(s.start + offset, ',')} --> {_clock(s.end + offset, ',')}\n{s.text}\n"
                     for i, s in enumerate(segments, 1))


def to_vtt(segments: list[Segment]) -> str:
    return "WEBVTT\n\n" + "\n".join(f"{_clock(s.start, '.')} --> {_clock(s.end, '.')}\n{s.text}\n" for s in segments)


def _read(out: Path) -> tuple[str, list[Segment]]:
    # A character whose bytes end up in two tokens can be cut in half: keep the rest of the text.
    data = json.loads(out.read_bytes().decode("utf-8", "replace"))
    segments = [Segment(s["offsets"]["from"] / 1000, s["offsets"]["to"] / 1000, s["text"].strip())
                for s in data.get("transcription") or []]
    return (data.get("result") or {}).get("language", ""), [s for s in segments if s.text]


def _to_wav(src: Path, dst: Path) -> None:
    """For formats whisper-cli can't read (m4a, a video)."""
    from .client.media import Clip, MediaError, MediaLimits, prepare_audio
    try:
        dst.write_bytes(prepare_audio(src, MediaLimits(max_audio_s=24 * 3600), Clip(frames=False)).audio_wav)
    except MediaError as e:
        raise SpeechError(str(e)) from e


async def transcribe(settings: SpeechSettings, m: SpeechModel, audio: Path, *, work_dir: Path, log_file: Path,
                     language: str | None = None, prompt: str = "", temperature: float | None = None) -> Transcript:
    """Run whisper-cli on a recording; its output is appended to `log_file`. Cancelling stops it."""
    problem = settings.problem(m)
    if problem:
        raise FileNotFoundError(problem)
    name, r = settings.runner_for(m)
    work = work_dir / f"speech-{uuid.uuid4().hex[:8]}"
    work.mkdir(parents=True, exist_ok=True)
    try:
        if audio.suffix.lower() not in NATIVE_SUFFIXES:
            await asyncio.to_thread(_to_wav, audio, work / "audio.wav")
            audio = work / "audio.wav"
        cmd = [str(settings.resolve(r.path)), *r.args, "-m", str(settings.resolve(m.model)), *m.args,
               "-l", language or m.language, "-oj", "-of", str(work / "out")]
        if prompt:
            cmd += ["--prompt", prompt]
        if temperature is not None:
            cmd += ["-tp", str(temperature)]
        cmd += ["-f", str(audio)]
        log_file.parent.mkdir(parents=True, exist_ok=True)
        start = log_file.stat().st_size if log_file.exists() else 0
        t0 = time.monotonic()
        with log_file.open("ab") as lf:
            lf.write(f"\n==== {datetime.now():%Y-%m-%d %H:%M:%S} {m.id} on {name}\n".encode())
            lf.flush()
            # What was said is not logged: whisper-cli prints it on stdout.
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=lf,
                env={**os.environ, **r.env}, cwd=str(work))
            try:
                code = await proc.wait()
            except BaseException:          # cancelled (the client left): stop it
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await asyncio.shield(proc.wait())
                raise
        seconds = time.monotonic() - t0
        out = work / "out.json"
        if code != 0 or not out.is_file():  # it exits with 0 when it can't read the sound
            detail = _tail(log_file, start)
            raise SpeechError(f"{m.id} on {name} failed (exit code {code})" + (f":\n{detail}" if detail else ""))
        found, segments = _read(out)
        t = Transcript(m.id, name, found or language or "", seconds, segments)
        log.info("%s on %s: %.0f s of speech (%s) in %.1f s", m.id, name, t.duration, t.language, seconds)
        return t
    finally:
        shutil.rmtree(work, ignore_errors=True)
