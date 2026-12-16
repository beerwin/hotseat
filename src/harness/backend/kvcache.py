"""Keep a model's KV cache across unloads, using llama-server's slot save/restore.

Before a model is stopped (swap, idle unload, shutdown) every slot holding tokens is written to
<kv_cache_dir>/<model id>/slot<N>.bin. When the model starts again the slots are restored, so a
conversation continues without re-reading its whole prompt. A manifest records a signature of the
model file, context and flags; a cache saved under different settings is thrown away instead of
restored, since it wouldn't fit.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

MANIFEST = "manifest.json"


class KVCache:
    def __init__(self, root: Path, plain_program: str | None = None):
        self.root = root
        self.plain_program = plain_program

    def dir_for(self, model_id: str) -> Path:
        return self.root / model_id

    @staticmethod
    def signature(srv, plain_program: str | None = None) -> str:
        """Model file (name, size, mtime: not its folder, so moving the models keeps their caches), context,
        flags and the runner build. `plain_program`: the harness's llama_server; a runner that is just that
        program signs like it (caches from before runners stay valid, under any runner name)."""
        parts = {"ctx": srv.spec.ctx, "args": list(getattr(srv, "model_args", srv.spec.args))}
        runner = getattr(srv, "runner", None)
        if runner is not None and runner.name != "default" and not (
                plain_program and os.path.normcase(str(runner.program)) == os.path.normcase(str(plain_program))):
            parts["runner"] = runner.identity()   # a cache written by another build isn't restored
        p = srv.files.model
        try:
            st = Path(p).stat()
            parts["model"] = [Path(p).name, st.st_size, int(st.st_mtime)]
        except OSError:
            parts["model"] = [Path(p).name]
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]

    def _manifest(self, model_id: str) -> dict:
        try:
            return json.loads((self.dir_for(model_id) / MANIFEST).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    async def save(self, srv) -> dict:
        """Save every slot that holds tokens. Returns {slot id: tokens saved}."""
        if srv.files.mmproj is not None:
            log.info("%s: loaded with its vision file; llama-server can't save its KV cache then", srv.spec.id)
            return {}
        d = self.dir_for(srv.spec.id)
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        saved: dict[str, int] = {}
        async with httpx.AsyncClient(timeout=httpx.Timeout(10, read=600)) as c:
            slots = (await c.get(srv.base_url + "/slots")).json()
            for slot in slots:
                sid = slot["id"]
                name = f"slot{sid}.bin"
                r = await c.post(f"{srv.base_url}/slots/{sid}", params={"action": "save"}, json={"filename": name})
                if r.status_code != 200:
                    log.warning("%s: can't save its KV cache: %s", srv.spec.id, _error(r))
                    return {}
                n = int(r.json().get("n_saved") or 0)
                if n > 0:
                    saved[str(sid)] = n
                else:
                    (d / name).unlink(missing_ok=True)
        for f in d.glob("slot*.bin"):
            if f.stem[4:] not in saved:
                f.unlink(missing_ok=True)
        manifest = {"model": srv.spec.id, "signature": self.signature(srv, self.plain_program), "slots": saved,
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        (d / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        if saved:
            size = sum(f.stat().st_size for f in d.glob("slot*.bin")) / 2**20
            log.info("%s: saved KV cache of %d slot(s), %d tokens, %.0f MB in %.1fs",
                     srv.spec.id, len(saved), sum(saved.values()), size, time.monotonic() - t0)
        return {int(k): v for k, v in saved.items()}

    async def restore(self, srv) -> dict:
        """Restore the slots saved for this model, if they were saved with the same settings."""
        d = self.dir_for(srv.spec.id)
        manifest = self._manifest(srv.spec.id)
        if not manifest.get("slots") or srv.files.mmproj is not None:
            return {}
        if manifest.get("signature") != self.signature(srv, self.plain_program):
            log.info("%s: settings changed since its KV cache was saved; discarding it", srv.spec.id)
            shutil.rmtree(d, ignore_errors=True)
            return {}
        t0 = time.monotonic()
        restored: dict[int, int] = {}
        async with httpx.AsyncClient(timeout=httpx.Timeout(10, read=600)) as c:
            for sid in manifest["slots"]:
                r = await c.post(f"{srv.base_url}/slots/{sid}", params={"action": "restore"},
                                 json={"filename": f"slot{sid}.bin"})
                if r.status_code != 200:
                    log.warning("%s: can't restore slot %s: %s", srv.spec.id, sid, _error(r))
                    (d / f"slot{sid}.bin").unlink(missing_ok=True)
                    continue
                restored[int(sid)] = int(r.json().get("n_restored") or 0)
        if restored:
            log.info("%s: restored KV cache of %d slot(s), %d tokens in %.1fs",
                     srv.spec.id, len(restored), sum(restored.values()), time.monotonic() - t0)
        return restored


def _error(r: httpx.Response) -> str:
    try:
        err = r.json().get("error")
        return err.get("message") if isinstance(err, dict) else str(err)
    except ValueError:
        return f"HTTP {r.status_code}"
