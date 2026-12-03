"""Stand-in for server/mlx_worker.py: same line protocol, no MLX needed.

Writes every request it receives to $FAKE_MLX_LOG (JSON lines) so tests can
check what the Engine sent. Behaviour switches (env):
  FAKE_MLX_FAIL_LOAD=1   -> the load command fails
  FAKE_MLX_EXIT_ON_SYNTH=1 -> the process dies on the first synth (crash test)
"""

import json
import os
import sys

import numpy as np


def main():
    log = os.environ.get("FAKE_MLX_LOG")

    def reply(**kw):
        sys.stdout.write(json.dumps(kw) + "\n")
        sys.stdout.flush()

    reply(event="started", ok=True, mlx="fake")
    for line in sys.stdin:
        req = json.loads(line)
        if log:
            with open(log, "a", encoding="utf-8") as f:
                rec = dict(req)
                if req.get("cmd") == "load":  # which worker / number format the Engine asked for
                    rec["dtype_env"] = os.environ.get("VOXCPM_MPS_DTYPE")
                if req.get("cmd") == "synth":
                    rec["ref_shape"] = list(np.load(req["ref_tokens"]).shape)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        cmd = req.get("cmd")
        if cmd == "load":
            if os.environ.get("FAKE_MLX_FAIL_LOAD") == "1":
                reply(id=req["id"], ok=False, error="OSError: cannot download weights")
            else:
                reply(id=req["id"], ok=True, seconds=0.1, sample_rate=24000)
        elif cmd == "synth":
            if os.environ.get("FAKE_MLX_EXIT_ON_SYNTH") == "1":
                sys.exit(3)
            n = int(round(float(req["duration_s"]) * 24000))
            t = np.arange(n) / 24000
            np.save(req["out"], (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
            reply(id=req["id"], ok=True, samples=n, sample_rate=24000, seconds=0.01)
        elif cmd == "synth_vox":  # VoxCPM2: 48 kHz, ~0.05 s per character
            n = int(round(0.05 * len(req["text"]) * 48000))
            t = np.arange(n) / 48000
            np.save(req["out"], (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
            reply(id=req["id"], ok=True, samples=n, sample_rate=48000, seconds=0.01)
        elif cmd == "quit":
            reply(id=req["id"], ok=True)
            break
        else:
            reply(id=req.get("id"), ok=True)


if __name__ == "__main__":
    main()
