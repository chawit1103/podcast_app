"""MLX generation worker for podcast_app.

Runs inside the MLX virtual environment (podcast_app/.mlx-venv), NOT the app's
Python, so mlx-audio and its dependencies never touch the app environment.
The app talks to it with one JSON object per line on stdin/stdout; logs go to
stderr (the app writes them to data/logs/mlx_worker.log). Large arrays are
exchanged as .npy files.

Requests:  {"id", "cmd": "load", "model"}
           {"id", "cmd": "synth", "text", "ref_tokens" (.npy, [T, 8] int32),
            "ref_text", "duration_s", "num_steps", "language", "out" (.npy)}
           {"id", "cmd": "synth_vox", "text", "ref_audio" (wav path), "prompt_audio",
            "prompt_text", "inference_timesteps", "cfg_value", "instruct", "seed",
            "out" (.npy)}   VoxCPM2: clones from the voice's original WAV clip
           {"id", "cmd": "ping"} | {"id", "cmd": "quit"}
Replies:   {"id", "ok": true, ...} | {"id", "ok": false, "error": "..."}
"""

import json
import sys
import time
import traceback


def main() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):  # Thai text in JSON lines: UTF-8 on every OS
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    import numpy as np

    out = sys.stdout

    def reply(**kw):
        out.write(json.dumps(kw, ensure_ascii=False) + "\n")
        out.flush()

    try:
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model
    except Exception as e:  # environment problem: report and stop
        reply(event="started", ok=False, error=f"{type(e).__name__}: {e}")
        return
    reply(event="started", ok=True, mlx=getattr(mx, "__version__", "?"))

    model = None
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
                model = load_model(req["model"])
                reply(id=rid, ok=True, seconds=round(time.time() - t, 1),
                      sample_rate=int(getattr(model, "sample_rate", 24000) or 24000))
            elif cmd == "synth":
                if model is None:
                    raise RuntimeError("MLX model is not loaded")
                ref = np.load(req["ref_tokens"]).astype(np.int32)
                if req.get("seed") is not None:  # alternative take: reproducible sampling
                    mx.random.seed(int(req["seed"]))
                kw = {"text": req["text"], "language": req.get("language", "th"),
                      "ref_tokens": mx.array(ref), "ref_text": req.get("ref_text"),
                      "num_steps": int(req.get("num_steps", 32)),
                      "class_temperature": float(req.get("class_temperature", 0.0))}
                if req.get("duration_s"):
                    kw["duration_s"] = float(req["duration_s"])
                t = time.time()
                chunks, sr = [], None
                for r in model.generate(**kw):
                    chunks.append(np.array(r.audio, dtype=np.float32).reshape(-1))
                    sr = sr or getattr(r, "sample_rate", None)
                audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
                np.save(req["out"], audio)
                reply(id=rid, ok=True, samples=int(audio.size), sample_rate=int(sr or 24000),
                      seconds=round(time.time() - t, 2))
            elif cmd == "synth_vox":
                if model is None:
                    raise RuntimeError("MLX model is not loaded")
                if req.get("seed") is not None:  # same seed -> same take (VoxCPM2 always samples)
                    mx.random.seed(int(req["seed"]))
                kw = {"text": req["text"], "ref_audio": req["ref_audio"],
                      "inference_timesteps": int(req.get("inference_timesteps", 10)),
                      "cfg_value": float(req.get("cfg_value", 2.0))}
                if req.get("prompt_audio") and req.get("prompt_text"):
                    kw.update(prompt_audio=req["prompt_audio"], prompt_text=req["prompt_text"])
                if req.get("instruct"):
                    kw["instruct"] = req["instruct"]
                t = time.time()
                chunks, sr = [], None
                for r in model.generate(**kw):
                    chunks.append(np.array(r.audio, dtype=np.float32).reshape(-1))
                    sr = sr or getattr(r, "sample_rate", None)
                audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
                np.save(req["out"], audio)
                sr = int(sr or getattr(model, "sample_rate", 48000) or 48000)
                reply(id=rid, ok=True, samples=int(audio.size), sample_rate=sr,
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
    except KeyboardInterrupt:  # Ctrl+C or the app shutting down: not an error worth a traceback in the log
        pass
