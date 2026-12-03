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
import os
import sys
import time
import traceback


def main() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):  # Thai text in JSON lines: UTF-8 on every OS
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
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
    # The voice clip is the same for every sentence of an episode, but VoxCPM.generate()
    # decodes and VAE-encodes it again (twice: as prompt and as reference) on each call.
    # Keep the encoded clip per (clip, transcript) and reuse it. The cache is only read
    # by generation (voxcpm 2.0.3), so sharing it between sentences is safe.
    prompt_caches = {}

    def prompt_cache(req):
        ref, pa, pt = req["ref_audio"], req.get("prompt_audio"), req.get("prompt_text")
        if not (pa and pt):
            pa = pt = None
        key = tuple((p, os.path.getmtime(p)) if p else None for p in (ref, pa)) + (pt,)
        hit = key in prompt_caches
        if not hit:
            if len(prompt_caches) >= 16:  # a few voices and mood clips; drop the oldest
                prompt_caches.pop(next(iter(prompt_caches)))
            prompt_caches[key] = model.tts_model.build_prompt_cache(
                prompt_text=pt, prompt_wav_path=pa, reference_wav_path=ref)
        return prompt_caches[key], hit

    def generate(req, kw):
        """-> (audio, prompt seconds, cache hit). Falls back to the public API if the
        private one changes in another voxcpm version."""
        tm = model.tts_model
        if not (hasattr(tm, "build_prompt_cache") and hasattr(tm, "_generate_with_prompt_cache")):
            return np.asarray(model.generate(**kw), dtype=np.float32).reshape(-1), 0.0, False
        t = time.time()
        cache, hit = prompt_cache(req)
        took = time.time() - t
        text = " ".join(req["text"].split())
        gen = tm._generate_with_prompt_cache(
            target_text=text, prompt_cache=cache, min_len=2, max_len=4096,
            inference_timesteps=kw["inference_timesteps"], cfg_value=kw["cfg_value"],
            retry_badcase=True, retry_badcase_max_times=3, retry_badcase_ratio_threshold=6.0,
            streaming=False)
        try:
            wav, _, _ = next(gen)
        finally:
            gen.close()
        return np.asarray(wav.squeeze(0).float().cpu().numpy(), dtype=np.float32).reshape(-1), took, hit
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
                # torch.compile works on NVIDIA GPUs only (voxcpm checks, and falls back if it fails);
                # PODCAST_VOXCPM_OPTIMIZE=0 turns it off
                optimize = device == "cuda" and os.environ.get("PODCAST_VOXCPM_OPTIMIZE", "1") != "0"
                model = VoxCPM.from_pretrained(req["model"], load_denoiser=False, optimize=optimize, device=device)
                reply(id=rid, ok=True, seconds=round(time.time() - t, 1),
                      device=f"{device} (PyTorch{', compiled' if optimize else ''})",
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
                audio, prompt_s, hit = generate(req, kw)
                np.save(req["out"], audio)
                reply(id=rid, ok=True, samples=int(audio.size), sample_rate=int(model.tts_model.sample_rate),
                      seconds=round(time.time() - t, 2), prompt_seconds=round(prompt_s, 2), prompt_cached=hit)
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
