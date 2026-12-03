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

from platform_util import IS_MAC, setup_hint, venv_python

log = logging.getLogger("mlx")

APP_DIR = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).resolve().parent / "mlx_worker.py"
DEFAULT_MODEL = "mlx-community/OmniVoice-bf16"
VOXCPM_MODEL = "mlx-community/VoxCPM2-8bit"  # 3.2 GB, Apache-2.0; only the LM is 8-bit
# The original VoxCPM2 (PyTorch, what the Playground runs). On 2026-11-15 the user heard the
# mlx-audio port as wavy and the original as good, with the same clip, text and seed; on MPS
# float16 was 5x faster than float32 (RTF 2.0 vs 9-27 on a MacBook Air M4) and its audio
# was within 1 dB log-spectral distance of float32 (less than 10 -> 6 diffusion steps changes).
VOX_PT_WORKER = Path(__file__).resolve().parent / "vox_pt_worker.py"
VOXCPM_PT_MODEL = "openbmb/VoxCPM2"
VOXCPM_PT_DTYPE = "float16"
# VoxCPM2 "quality" steps (diffusion timesteps) for the app's 32 / 24 / 16 setting
VOXCPM_STEPS = {32: 10, 24: 8, 16: 6}
FRAME_RATE = 25  # audio tokens per second (24 kHz / hop 960) in Core and in mlx-audio
SAMPLE_RATE = 24000


def mlx_python() -> Optional[Path]:
    """Python of the MLX environment: PODCAST_MLX_PYTHON, else podcast_app/.mlx-venv."""
    forced = os.environ.get("PODCAST_MLX_PYTHON")
    if forced:
        return Path(forced) if Path(forced).is_file() else None
    return venv_python(APP_DIR / ".mlx-venv")


def worker_script() -> Path:
    return Path(os.environ.get("PODCAST_MLX_WORKER") or WORKER)


def availability() -> tuple[bool, str]:
    if sys.platform != "darwin" and not os.environ.get("PODCAST_MLX_PYTHON"):
        return False, "MLX ใช้ได้เฉพาะ Mac ที่ใช้ชิป Apple Silicon"
    if mlx_python() is None:
        return False, "ยังไม่ได้ติดตั้ง MLX — " + setup_hint("mlx")
    if not worker_script().is_file():
        return False, f"ไม่พบ {worker_script().name}"
    return True, ""


def vox_pt_python() -> Optional[Path]:
    """Python of the original-VoxCPM2 environment: PODCAST_VOX_PYTHON, else podcast_app/.vox-venv
    (made by setup_voxcpm2_pt.command, setup_voxcpm2.bat or `podcast.py setup voxcpm2`)."""
    forced = os.environ.get("PODCAST_VOX_PYTHON")
    if forced:
        return Path(forced) if Path(forced).is_file() else None
    return venv_python(APP_DIR / ".vox-venv")


def vox_pt_worker_script() -> Path:
    return Path(os.environ.get("PODCAST_VOX_WORKER") or VOX_PT_WORKER)


def voxcpm_impl() -> str:
    """Which VoxCPM2 the app runs: "pytorch" (the original) when its environment is installed
    or the machine is not a Mac (MLX needs Apple Silicon), else "mlx" (the mlx-audio port).
    PODCAST_VOXCPM_IMPL=mlx|pytorch forces one."""
    forced = (os.environ.get("PODCAST_VOXCPM_IMPL") or "").strip().lower()
    if forced in ("mlx", "pytorch"):
        return forced
    if not IS_MAC:
        return "pytorch"
    return "pytorch" if vox_pt_python() is not None and vox_pt_worker_script().is_file() else "mlx"


def voxcpm_pt_dtype() -> str:
    d = (os.environ.get("PODCAST_VOXCPM_DTYPE") or VOXCPM_PT_DTYPE).strip().lower()
    return d if d in ("float16", "float32") else VOXCPM_PT_DTYPE


def voxcpm_availability() -> tuple[bool, str]:
    """VoxCPM2 runs either as the original (PyTorch, its own environment) or in the MLX
    environment, which then needs mlx-audio with the voxcpm2 model."""
    if voxcpm_impl() == "pytorch":
        if vox_pt_python() is None:
            return False, "ยังไม่ได้ติดตั้ง VoxCPM2 — " + setup_hint("voxcpm2")
        return True, ""
    ok, why = availability()
    if not ok:
        return ok, why
    if os.environ.get("PODCAST_MLX_PYTHON"):  # custom environment: trust it, the load reports errors
        return True, ""
    found = list((APP_DIR / ".mlx-venv" / "lib").glob("python*/site-packages/mlx_audio/tts/models/voxcpm2"))
    if not found:
        return False, "mlx-audio ในเครื่องยังไม่มี VoxCPM2 — ดับเบิลคลิก setup_mlx.command เพื่ออัปเดต"
    return True, ""


def voxcpm_steps(num_step: int) -> int:
    try:
        n = int(num_step)
    except (TypeError, ValueError):
        n = 32
    return VOXCPM_STEPS.get(n, 10)


AUDIO_EXTS = (".wav", ".mp3", ".flac", ".m4a", ".ogg")


def voice_wav(prompt_path: Path) -> Path:
    """The original clip (wav, mp3, ...) next to a voice's (or mood clip's) prompt.pt — VoxCPM2 clones from audio."""
    folder = Path(prompt_path).parent
    name = "ref.wav"
    meta = folder / "meta.json"
    if meta.is_file():
        try:
            name = json.loads(meta.read_text(encoding="utf-8")).get("ref_file") or name
        except (OSError, ValueError):
            pass
    cand = folder / Path(name).name
    if cand.is_file():
        return cand
    for ext in AUDIO_EXTS:  # e.g. a voice saved as ref.mp3; mlx-audio decodes mp3 too
        found = sorted(folder.glob(f"*{ext}"))
        if found:
            return found[0]
    raise FileNotFoundError(f"ไม่พบคลิปเสียงต้นฉบับของเสียงนี้ที่ {folder.name} — VoxCPM2 ต้องใช้คลิปต้นฉบับ")


CLIP_TEXT_MAX_S = 20.0  # Core trims longer clips before transcribing: that text is only part of the clip


def voice_ref_text(prompt_path: Path) -> str:
    """What is said in the clip voice_wav() returns, or "" when it may not match the whole clip.

    VoxCPM2 clones best with the clip *and* its transcript (A/B on 2026-11-15 with a male narrator voice:
    pitch jumps 0.017 vs 0.045 without text; the user also heard it as the best).
    Base voice: meta.json next to prompt.pt. Mood clip: the voice's meta.json -> moods[*].dir.
    """
    folder = Path(prompt_path).parent
    meta, entry = folder / "meta.json", None
    try:
        if meta.is_file():
            entry = json.loads(meta.read_text(encoding="utf-8"))
        elif folder.parent.name == "moods":
            vmeta = json.loads((folder.parent.parent / "meta.json").read_text(encoding="utf-8"))
            entry = next((m for m in (vmeta.get("moods") or {}).values() if m.get("dir") == folder.name), None)
    except (OSError, ValueError):
        entry = None
    if not entry:
        return ""
    text = (entry.get("ref_text") or "").strip()
    try:
        long_clip = float(entry.get("ref_seconds") or 0) > CLIP_TEXT_MAX_S
    except (TypeError, ValueError):
        long_clip = False
    if long_clip and entry.get("auto_transcribed"):  # transcript covers only Core's trimmed part
        return ""
    return text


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

    def start(self, model: str, timeout: float = 900, python: Optional[Path] = None,
              script: Optional[Path] = None, extra_env: Optional[dict] = None) -> dict:
        """python / script: another worker speaking the same protocol (vox_pt_worker.py)."""
        py = python or mlx_python()
        if py is None:
            raise WorkerError(availability()[1])
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        logf = self.log_path.open("a", encoding="utf-8")
        # UTF-8 pipes on every system: Windows would otherwise use the ANSI code page for Thai text
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8", **(extra_env or {}))
        self.proc = subprocess.Popen(
            [str(py), "-u", str(script or worker_script())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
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
