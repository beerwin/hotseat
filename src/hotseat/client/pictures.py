"""Pictures from Hotseat's image models (POST /v1/images/generations), for the chat window.

The request runs on a worker thread; it can take minutes (SDXL here: ~10). Stopping asks Hotseat
to cancel it by id (a blocked read can't be interrupted from another thread); Hotseat kills sd-cli
and answers the waiting request."""

from __future__ import annotations

import base64
import threading
import uuid
from dataclasses import dataclass, field
from typing import Callable

import httpx

from .agent import Finished


@dataclass
class PictureMade:
    model: str
    runner: str
    seed: int
    seconds: float
    files: list[tuple[str, bytes]] = field(default_factory=list, compare=False)   # (path, PNG data)
    negative_prompt: str = ""       # what the model was told to avoid ("" none)
    notes: list[str] = field(default_factory=list)
    full_prompt: str = ""           # what the model got, when its prompt template added to the prompt


class PictureJob:
    transport: httpx.BaseTransport | None = None     # tests: a scripted hotseat

    def __init__(self, base_url: str, model: str, prompt: str, negative_prompt: str | None = None,
                 seed: int | None = None):
        """negative_prompt: what the picture should not show (None: the model's default).
        seed: None for a random one (Hotseat picks it and says which)."""
        self.base_url, self.model, self.prompt, self.negative_prompt = base_url, model, prompt, negative_prompt
        self.seed = seed
        self.cancelled = False
        self.id = uuid.uuid4().hex
        self._http = httpx.Client(timeout=httpx.Timeout(10, read=None), transport=self.transport)

    def run(self, emit: Callable[[object], None]) -> None:  # worker thread
        try:
            r = self._http.post(self.base_url + "/v1/images/generations",
                                json={"model": self.model, "prompt": self.prompt, "response_format": "b64_json",
                                      "id": self.id, **({"negative_prompt": self.negative_prompt}
                                                        if self.negative_prompt is not None else {}),
                                      **({"seed": self.seed} if self.seed is not None else {})})
            if self.cancelled:
                emit(Finished(cancelled=True))
                return
            if r.status_code != 200:
                try:
                    msg = r.json()["error"]["message"]
                except Exception:
                    msg = r.text[:500]
                emit(Finished(error=f"{self.model}: {msg}"))
                return
            d = r.json()
            files = [(x.get("path", ""), base64.b64decode(x["b64_json"])) for x in d["data"]]
            emit(PictureMade(d.get("model", self.model), d.get("runner", ""), d.get("seed", 0),
                             d.get("seconds", 0.0), files, d.get("negative_prompt") or "", d.get("notes") or [],
                             d["data"][0].get("revised_prompt") or "" if d["data"] else ""))
            emit(Finished())
        except Exception as e:
            emit(Finished(cancelled=True) if self.cancelled else Finished(error=f"{self.model}: {e}"))
        finally:
            self._http.close()

    def cancel(self) -> None:
        """Ask Hotseat to stop the picture (any thread; returns at once). The waiting request then
        ends with Finished(cancelled=True)."""
        self.cancelled = True

        def ask():
            try:
                with httpx.Client(timeout=10, transport=self.transport) as c:
                    c.post(self.base_url + "/hotseat/images/cancel", json={"id": self.id})
            except httpx.HTTPError:
                pass
        threading.Thread(target=ask, daemon=True).start()
