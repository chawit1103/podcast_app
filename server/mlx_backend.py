"""MLX backend support: worker process client + OmniVoice Core helpers.

Design (measured 2026-11-01 on an M4: 2.4x faster than PyTorch/MPS, same
Whisper error rate):
  * the MLX model runs in a separate process (mlx_worker.py) inside its own
    virtual environment, so mlx-audio cannot disturb the app's Python;
  * the voice is the existing prompt.pt from the voice library: its audio tokens
    (HiggsAudio v2, same tokenizer in Core and in mlx-audio) are passed as
    ``ref_tokens`` — no re-encoding, identical reference for both backends;
  * target length (incl. the project's speed setting) and the final clean-up
    (silence trimming, loudness, fade/pad) use OmniVoice Core's own functions,
    so MLX output is shaped exactly like PyTorch output.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np

log = logging.getLogger("mlx")

APP_DIR = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).resolve().parent / "mlx_worker.py"
DEFAULT_MODEL = "mlx-community/OmniVoice-bf16"
FRAME_RATE = 25  # audio tokens per second (24 kHz / hop 960) in Core and in mlx-audio
SAMPLE_RATE = 24000


def mlx_python() -> Optional[Path]:
    """Python of the MLX environment: PODCAST_MLX_PYTHON, else podcast_app/.mlx-venv."""
    forced = os.environ.get("PODCAST_MLX_PYTHON")
    candidates = [Path(forced)] if forced else [APP_DIR / ".mlx-venv" / "bin" / "python"]
    for c in candidates:
        if c.is_file():
            return c
    return None


def worker_script() -> Path:
    return Path(os.environ.get("PODCAST_MLX_WORKER") or WORKER)


def availability() -> tuple[bool, str]:
    if sys.platform != "darwin" and not os.environ.get("PODCAST_MLX_PYTHON"):
        return False, "MLX ใช้ได้เฉพาะ Mac ที่ใช้ชิป Apple Silicon"
    if mlx_python() is None:
        return False, "ยังไม่ได้ติดตั้ง MLX — ดับเบิลคลิก podcast_app/setup_mlx.command ครั้งเดียว"
    if not worker_script().is_file():
        return False, f"ไม่พบ {worker_script().name}"
    return True, ""


# --------------------------------------------------------------- Core helpers
_estimator = None


def estimate_duration_s(text: str, ref_text: str, n_ref_tokens: int, speed: float) -> float:
    """Same target length as OmniVoice Core's generate(text, voice_clone_prompt, speed)."""
    global _estimator
    from omnivoice.models.omnivoice import OmniVoice
    from omnivoice.utils.duration import RuleDurationEstimator

    if _estimator is None:
        _estimator = RuleDurationEstimator()
    tokens = OmniVoice._estimate_target_tokens(
        SimpleNamespace(duration_estimator=_estimator), text, ref_text, n_ref_tokens, speed=float(speed or 1.0)
    )
    # mlx-audio uses ceil(duration_s * 25): subtract a hair so it lands on `tokens` exactly
    return max(1, int(tokens)) / FRAME_RATE - 0.001


def post_process(audio: np.ndarray, ref_rms: Optional[float]) -> np.ndarray:
    """Core's own post-processing: remove long silences, match loudness, fade + 0.1 s pad."""
    from omnivoice.models.omnivoice import OmniVoice, OmniVoiceGenerationConfig

    out = OmniVoice._post_process_audio(
        SimpleNamespace(sampling_rate=SAMPLE_RATE), audio.reshape(1, -1).astype(np.float32),
        ref_rms, OmniVoiceGenerationConfig(),
    )
    return np.asarray(out, dtype=np.float32).reshape(-1)


def ref_tokens_array(prompt) -> np.ndarray:
    """prompt.ref_audio_tokens is [8, T] (Core); mlx-audio expects [T, 8]."""
    t = prompt.ref_audio_tokens
    if hasattr(t, "detach"):
        t = t.detach().cpu().numpy()
    a = np.asarray(t)
    if a.ndim != 2:
        raise ValueError(f"unexpected voice prompt token shape {a.shape}")
    return np.ascontiguousarray(a.T if a.shape[0] == 8 else a).astype(np.int32)


# ---------------------------------------------------------------- the worker
class WorkerError(RuntimeError):
    pass


class MlxWorker:
    """One long-lived MLX process; callers serialise requests (Engine holds its lock)."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.proc: Optional[subprocess.Popen] = None
        self._lines: "queue.Queue[Optional[dict]]" = queue.Queue()
        self._next = 0

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, model: str, timeout: float = 900) -> dict:
        py = mlx_python()
        if py is None:
            raise WorkerError(availability()[1])
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        logf = self.log_path.open("a", encoding="utf-8")
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        self.proc = subprocess.Popen(
            [str(py), "-u", str(worker_script())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=logf, text=True, encoding="utf-8", bufsize=1, env=env, cwd=str(APP_DIR),
        )
        logf.close()  # the child keeps its own handle
        self._lines = queue.Queue()  # fresh queue: nothing left over from a previous process
        threading.Thread(target=self._read, args=(self.proc, self._lines), daemon=True, name="mlx-reader").start()
        hello = self._wait(None, 120)
        if not hello.get("ok"):
            self.stop()
            raise WorkerError(f"MLX เริ่มทำงานไม่ได้: {hello.get('error')}")
        return self.request({"cmd": "load", "model": model}, timeout)

    @staticmethod
    def _read(proc: subprocess.Popen, lines: "queue.Queue") -> None:
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                lines.put(json.loads(line))
            except ValueError:
                log.warning("mlx worker: %s", line[:200])
        lines.put(None)  # EOF: the process ended

    def _wait(self, rid, timeout: float) -> dict:
        while True:
            try:
                msg = self._lines.get(timeout=timeout)
            except queue.Empty:
                self.stop()
                raise WorkerError(f"MLX ไม่ตอบสนองภายใน {int(timeout)} วินาที (ดู data/logs/mlx_worker.log)")
            if msg is None:
                raise WorkerError("MLX หยุดทำงานกะทันหัน (ดู data/logs/mlx_worker.log)")
            if rid is None and msg.get("event") == "started":
                return msg
            if rid is not None and msg.get("id") == rid:
                return msg

    def request(self, req: dict, timeout: float) -> dict:
        if not self.alive():
            raise WorkerError("MLX ไม่ได้ทำงานอยู่")
        self._next += 1
        rid = self._next
        try:
            self.proc.stdin.write(json.dumps({**req, "id": rid}, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except OSError as e:
            raise WorkerError(f"MLX หยุดทำงาน ({e})") from e
        msg = self._wait(rid, timeout)
        if not msg.get("ok"):
            raise RuntimeError(f"MLX: {msg.get('error')}")
        return msg

    def stop(self) -> None:
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            if p.poll() is None:
                try:
                    p.stdin.write(json.dumps({"cmd": "quit", "id": -1}) + "\n")
                    p.stdin.flush()
                    p.wait(timeout=5)
                except Exception:
                    pass
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5)
        except Exception:
            log.exception("stopping MLX worker")
