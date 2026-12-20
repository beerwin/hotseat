"""A stand-in for whisper.cpp's whisper-cli: writes <-of>.json. The --prompt picks what happens: "fail" exits
with an error, "slow" waits 60 s (for cancelling), "quiet" finds no speech. The first segment's text is the
command line, so tests can check what was passed."""

import json
import os
import sys
import time

args = sys.argv[1:]
prompt = args[args.index("--prompt") + 1] if "--prompt" in args else ""
print("whisper_init: loading model", file=sys.stderr, flush=True)
if prompt == "fail":
    print("error: failed to initialize whisper context", file=sys.stderr, flush=True)
    sys.exit(3)
if prompt == "slow" or os.path.getsize(args[args.index("-f") + 1]) == 99:
    time.sleep(60)
segments = [] if prompt == "quiet" else [
    {"offsets": {"from": 0, "to": 2500}, "text": " " + json.dumps(args)},
    {"offsets": {"from": 2500, "to": 61040}, "text": " Második mondat."}]
with open(args[args.index("-of") + 1] + ".json", "wb") as f:
    f.write(json.dumps({"result": {"language": "hu"}, "transcription": segments}, ensure_ascii=False)
            .encode().replace("ő".encode(), b"\xc5"))
