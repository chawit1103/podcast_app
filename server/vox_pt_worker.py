"""Original VoxCPM2 (PyTorch) generation worker for podcast_app.

Runs inside its own virtual environment (podcast_app/.vox-venv, made by
setup_voxcpm2_pt.command), NOT the app's Python. Same line protocol as
mlx_worker.py, so the app drives it with the same client (mlx_backend.MlxWorker):
one JSON object per line on stdin/stdout, logs on stderr, audio as .npy.

Why it exists: the mlx-audio port of VoxCPM2 sounded wavy to the user while
this original sounded good (2026-11-15, same clip, transcript and seed).
On Apple Silicon the number format is set by VOXCPM_MPS_DTYPE, which the app
passes (float16 by default: about 5x faster than float32 on a MacBook Air M4,
audio within 1 dB log-spectral distance of float32).

Requests:  {"id", "cmd": "load", "model"}
           {"id", "cmd": "synth_vox", "text", "ref_audio" (clip path), "prompt_audio",
            "prompt_text", "inference_timesteps", "cfg_value", "seed", "out" (.npy)}
           {"id", "cmd": "ping"} | {"id", "cmd": "quit"}
Replies:   {"id", "ok": true, ...} | {"id", "ok": false, "error": "..."}
"""

import json
import sys
import time
import traceback


def main() -> None:
    out = sys.stdout
    sys.stdout = sys.stderr  # anything a library prints goes to the log, never into the protocol

    def reply(**kw):
        out.write(json.dumps(kw, ensure_ascii=False) + "\n")
        out.flush()

    try:
        import numpy as np
        import torch
        from voxcpm import VoxCPM
    except Exception as e:  # environment problem: report and stop
        reply(event="started", ok=False, error=f"{type(e).__name__}: {e}")
        return
    reply(event="started", ok=True, torch=getattr(torch, "__version__", "?"))

    model, device = None, "cpu"
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        rid = None
        try:
            req = json.loads(line)
            rid, cmd = req.get("id"), req.get("cmd")
            if cmd == "load":
                t = time.time()
                device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
                model = VoxCPM.from_pretrained(req["model"], load_denoiser=False, optimize=False, device=device)
                reply(id=rid, ok=True, seconds=round(time.time() - t, 1), device=f"{device} (PyTorch)",
                      sample_rate=int(model.tts_model.sample_rate))
            elif cmd == "synth_vox":
                if model is None:
                    raise RuntimeError("VoxCPM2 model is not loaded")
                seed = int(req.get("seed") or 0)  # VoxCPM2 always samples: same seed -> same take
                torch.manual_seed(seed)
                np.random.seed(seed)
                kw = {"text": req["text"], "reference_wav_path": req["ref_audio"],
                      "inference_timesteps": int(req.get("inference_timesteps", 10)),
                      "cfg_value": float(req.get("cfg_value", 2.0))}
                if req.get("prompt_audio") and req.get("prompt_text"):  # clip + its transcript
                    kw.update(prompt_wav_path=req["prompt_audio"], prompt_text=req["prompt_text"])
                t = time.time()
                audio = np.asarray(model.generate(**kw), dtype=np.float32).reshape(-1)
                np.save(req["out"], audio)
                reply(id=rid, ok=True, samples=int(audio.size), sample_rate=int(model.tts_model.sample_rate),
                      seconds=round(time.time() - t, 2))
            elif cmd == "ping":
                reply(id=rid, ok=True)
            elif cmd == "quit":
                reply(id=rid, ok=True)
                break
            else:
                raise ValueError(f"unknown command: {cmd}")
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            reply(id=rid, ok=False, error=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:  # Ctrl+C or the app shutting down
        pass
