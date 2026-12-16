"""A stand-in for stable-diffusion.cpp's sd-cli: writes small 'pictures' where -o says.

Prompts: "fail" exits with an error; "slow" waits 60 s (for cancelling). Each picture's bytes are
the command line, so tests can check what was passed."""

import json
import sys
import time

args = sys.argv[1:]
out = args[args.index("-o") + 1]
prompt = args[args.index("-p") + 1]
n = int(args[args.index("-b") + 1]) if "-b" in args else 1
print("[I] loading tensors completed", flush=True)
if prompt == "fail":
    print("[E] could not allocate the compute buffer", flush=True)
    sys.exit(3)
if prompt == "slow":
    time.sleep(60)
for i in range(n):
    path = out.replace("%d", str(i)) if "%d" in out else out
    with open(path, "wb") as f:
        f.write(b"\x89PNG" + json.dumps(args).encode())
print("[I] 1/1 images saved", flush=True)
