"""Wrapper around OmniVoice: loads the model once, keeps one generation at a time.

Set PODCAST_TTS_MOCK=1 to run the whole app without the model (for UI testing).

Environment:
  OMNIVOICE_MODEL       model name or path (default k2-fsa/OmniVoice)
  OMNIVOICE_DEVICE      force a device (cuda:0 / mps / cpu)
  OMNIVOICE_DTYPE       set to float32 to disable float16 on GPU / MPS
  OMNIVOICE_ASR_MODEL   Whisper model for auto-transcription (default: Core's)
  OMNIVOICE_ASR_DEVICE  device for Whisper, e.g. cpu to keep GPU / MPS memory free
  PODCAST_MAX_REF_MB    largest reference clip accepted (default 50)
  PODCAST_LOCK_TIMEOUT  seconds an interactive request (preview, new voice) waits
                        for a running generation before answering 'busy' (default 300)

Lifecycle (all model calls are serialised by one lock):
  idle --start_loading()--> loading --> ready
                                    \\-> error --start_loading()--> loading ...
  Whisper (ASR) is loaded lazily, at most once, the first time a reference
  clip arrives without its text. A failed ASR load leaves the TTS model
  usable and is retried on the next request.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger("engine")

SAMPLE_RATE = 24000
_MISSING = object()


def _pick_device() -> str:
    forced = os.environ.get("OMNIVOICE_DEVICE")
    if forced:
        return forced
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def max_ref_bytes() -> int:
    try:
        mb = float(os.environ.get("PODCAST_MAX_REF_MB", "50"))
    except ValueError:
        mb = 50.0
    return int(mb * 1024 * 1024)


def check_reference_file(path: Path) -> None:
    """Cheap checks before taking the model lock. Decoding errors are left to Core."""
    if not path.is_file():
        raise ValueError(f"ไม่พบไฟล์เสียงต้นแบบ: {path.name}")
    size = path.stat().st_size
    if size == 0:
        raise ValueError("ไฟล์เสียงต้นแบบว่างเปล่า")
    if size > max_ref_bytes():
        raise ValueError(f"ไฟล์เสียงต้นแบบใหญ่เกินไป ({size / 1048576:.1f} MB) ใช้คลิปสั้น 5–10 วินาที")


class EngineBusy(RuntimeError):
    """The model is busy with another request for longer than the caller wants to wait."""


def lock_timeout() -> float:
    try:
        return max(1.0, float(os.environ.get("PODCAST_LOCK_TIMEOUT", "300")))
    except ValueError:
        return 300.0


class _Acquired:
    """`with self._acquire(timeout):` — never interrupts a running model call,
    only limits how long a new request waits for its turn."""

    def __init__(self, lock: threading.Lock, timeout: Optional[float]) -> None:
        self.lock, self.timeout = lock, timeout

    def __enter__(self):
        ok = self.lock.acquire() if self.timeout is None else self.lock.acquire(timeout=self.timeout)
        if not ok:
            raise EngineBusy("เครื่องกำลังสร้างเสียงอยู่ ลองใหม่อีกครั้งหลังประโยคปัจจุบันเสร็จ")
        return self

    def __exit__(self, *exc):
        self.lock.release()
        return False


class Engine:
    def __init__(self) -> None:
        self.mock = os.environ.get("PODCAST_TTS_MOCK") == "1"
        self.model_name = os.environ.get("OMNIVOICE_MODEL", "k2-fsa/OmniVoice")
        self.asr_model_name = os.environ.get("OMNIVOICE_ASR_MODEL") or None
        self.asr_device = os.environ.get("OMNIVOICE_ASR_DEVICE") or None
        self.state = "idle"  # idle | loading | ready | error
        self.error: Optional[str] = None
        self.device = "mock" if self.mock else None
        self._model = None
        self._asr_loaded = False  # fallback if Core stops exposing _asr_pipe
        self._state_lock = threading.Lock()  # guards state transitions
        self._lock = threading.Lock()  # one model call at a time
        self._prompt_cache: dict = {}

    # ------------------------------------------------------------------ load
    def start_loading(self) -> bool:
        """Start loading in the background. Safe to call from many threads;
        also retries after a failed load. Returns True if a load was started."""
        with self._state_lock:
            if self.state in ("loading", "ready"):
                return False
            self.state = "loading"
            self.error = None
        threading.Thread(target=self._load, name="omnivoice-load", daemon=True).start()
        return True

    def _load(self) -> None:
        if self.mock:
            with self._state_lock:
                self.state = "ready"
            return
        try:
            import torch
            from omnivoice import OmniVoice

            device = _pick_device()
            dtype = torch.float32 if device == "cpu" else torch.float16
            if os.environ.get("OMNIVOICE_DTYPE") == "float32":
                dtype = torch.float32
            kwargs = {}
            if self.asr_model_name:
                kwargs["asr_model_name"] = self.asr_model_name
            if self.asr_device:
                kwargs["asr_device"] = self.asr_device
            log.info("Loading %s on %s (%s)", self.model_name, device, dtype)
            model = OmniVoice.from_pretrained(self.model_name, device_map=device, dtype=dtype, **kwargs)
        except Exception as e:  # depends on the machine / network
            log.exception("Model failed to load")
            with self._state_lock:
                self._model = None
                self.state = "error"
                self.error = f"{type(e).__name__}: {e}"
            return
        with self._lock, self._state_lock:
            self._model = model
            self.device = device
            self._asr_loaded = False
            self._prompt_cache.clear()
            self.state = "ready"
        log.info("Model ready")

    def _require_ready(self) -> None:
        state = self.state
        if state == "ready":
            return
        if state == "loading":
            raise RuntimeError("โมเดลยังไม่พร้อม")
        if state == "idle":
            raise RuntimeError("โมเดลยังไม่ได้เริ่มโหลด")
        raise RuntimeError(f"โมเดลโหลดไม่สำเร็จ: {self.error}")

    # ------------------------------------------------------------------- ASR
    @property
    def asr_loaded(self) -> bool:
        if self.mock or self._model is None:
            return False
        pipe = getattr(self._model, "_asr_pipe", _MISSING)
        return self._asr_loaded if pipe is _MISSING else pipe is not None

    def _ensure_asr(self) -> None:
        """Load Whisper once. Caller must hold self._lock."""
        if self.asr_loaded:
            return
        try:
            self._model.load_asr_model()  # uses asr_model_name / asr_device given to from_pretrained
        except Exception as e:
            log.exception("ASR model failed to load")
            raise RuntimeError(
                f"โหลดโมเดลถอดเสียง (Whisper) ไม่สำเร็จ พิมพ์ข้อความที่พูดในคลิปเองแทนได้ ({type(e).__name__}: {e})"
            ) from e
        self._asr_loaded = True

    # ---------------------------------------------------------------- voices
    def create_prompt(
        self, ref_audio: Path, ref_text: Optional[str], out_path: Path, timeout: Optional[float] = None
    ) -> str:
        """Encode the reference clip into a reusable .pt file. Returns ref_text.

        Without ref_text, Core transcribes the clip *after* its own
        preprocessing (silence removal, trimming clips over 20 s), so the
        transcript matches the audio stored in the prompt.
        """
        ref_audio, out_path = Path(ref_audio), Path(out_path)
        ref_text = (ref_text or "").strip() or None
        check_reference_file(ref_audio)
        self._require_ready()
        with _Acquired(self._lock, timeout):
            if self.mock:
                ref_text = ref_text or "ข้อความในคลิปเสียงตัวอย่าง (mock)"
                _atomic_write(out_path, lambda tmp: tmp.write_text(ref_text, encoding="utf-8"))
                return ref_text
            if ref_text is None:
                self._ensure_asr()
            prompt = self._model.create_voice_clone_prompt(ref_audio=str(ref_audio), ref_text=ref_text)
            used_text = (getattr(prompt, "ref_text", None) or "").strip()
            if ref_text is None and not used_text.strip(" .。!?"):
                raise ValueError("ถอดเสียงจากคลิปไม่ได้ข้อความ กรุณาพิมพ์ข้อความที่พูดในคลิปเอง")
            _atomic_write(out_path, lambda tmp: prompt.save(str(tmp)))
            self._prompt_cache.pop(str(out_path), None)
            return ref_text if ref_text is not None else used_text

    def _load_prompt(self, path: Path):
        from omnivoice import VoiceClonePrompt

        key = str(path)
        mtime = path.stat().st_mtime
        cached = self._prompt_cache.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
        prompt = VoiceClonePrompt.load(key)
        self._prompt_cache[key] = (mtime, prompt)
        return prompt

    # ------------------------------------------------------------ synthesis
    def synthesize(
        self, text: str, prompt_path: Path, speed: float = 1.0, num_step: int = 32, timeout: Optional[float] = None
    ) -> np.ndarray:
        self._require_ready()
        if prompt_path is None or not Path(prompt_path).is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์เสียงต้นแบบ (prompt.pt) ของเสียงนี้: {prompt_path}")
        with _Acquired(self._lock, timeout):
            if self.mock:
                return _mock_audio(text, speed)
            prompt = self._load_prompt(Path(prompt_path))
            audio = self._model.generate(
                text=text,
                language="th",
                voice_clone_prompt=prompt,
                speed=speed,
                num_step=int(num_step),
                class_temperature=0.0,  # deterministic: same text -> same voice
            )
            return np.asarray(audio[0], dtype=np.float32)


def _atomic_write(path: Path, writer) -> None:
    """Write via a temp file so a crash never leaves a half-written prompt."""
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _mock_audio(text: str, speed: float) -> np.ndarray:
    import time

    seconds = max(0.6, len(text) / 13.0 / max(speed, 0.1))
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    freq = 180 + (abs(hash(text)) % 120)
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)
    time.sleep(0.15)
    return (0.2 * env * np.sin(2 * np.pi * freq * t)).astype(np.float32)


engine = Engine()
