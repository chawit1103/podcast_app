"""Wrapper around OmniVoice: loads the model once, keeps one generation at a time.

Set PODCAST_TTS_MOCK=1 to run the whole app without the model (for UI testing).

Environment:
  OMNIVOICE_MODEL       model name or path (default k2-fsa/OmniVoice)
  OMNIVOICE_DEVICE      force a device (cuda:0 / mps / cpu)
  OMNIVOICE_DTYPE       set to float32 to disable float16 on GPU / MPS
  OMNIVOICE_ASR_MODEL   Whisper model for auto-transcription (default: Core's)
  OMNIVOICE_ASR_DEVICE  device for Whisper, e.g. cpu to keep GPU / MPS memory free
  PODCAST_MAX_REF_MB    largest reference clip accepted (default 50)
  OMNIVOICE_BACKEND     torch (default), mlx or voxcpm2; the app also remembers the choice
  OMNIVOICE_MLX_MODEL   MLX weights (default mlx-community/OmniVoice-bf16)
  OMNIVOICE_VOXCPM_MODEL VoxCPM2 MLX weights (default mlx-community/VoxCPM2-8bit)
  OMNIVOICE_VOXCPM_PT_MODEL  original VoxCPM2 weights (default openbmb/VoxCPM2)
  PODCAST_VOX_PYTHON    Python of the original-VoxCPM2 environment (default podcast_app/.vox-venv);
                        when it exists the voxcpm2 backend runs the original instead of the MLX port
  PODCAST_VOXCPM_IMPL   mlx | pytorch: force one of the two
  PODCAST_VOXCPM_DTYPE  float16 (default, ~5x faster on MPS) | float32
  PODCAST_VOXCPM_CFG    VoxCPM2 guidance strength (default 2.0, minimum 2.0)
  PODCAST_MLX_PYTHON    Python of the MLX environment (default podcast_app/.mlx-venv)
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

import gc
import logging
import os
import threading
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger("engine")

SAMPLE_RATE = 24000
_MISSING = object()
BACKENDS = ("torch", "mlx", "voxcpm2")
MLX_BACKENDS = ("mlx", "voxcpm2")  # both run in the MLX worker process
APP_DIR = Path(__file__).resolve().parents[1]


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


# Alternative takes for "best of N" (verify.py picks the one Whisper hears best).
# 1: 4 % slower, still deterministic (a different length changes the whole
#    decoding path, without the risk of sampling); 2+: light sampling with a
#    fixed seed, so a take can be reproduced.
TAKE_TEMPERATURE = float(os.environ.get("PODCAST_TAKE_TEMPERATURE", "0.3"))


def take_params(variant: int, speed: float):
    """-> (speed, class_temperature, seed) for take number `variant`."""
    variant = int(variant or 0)
    if variant <= 0:
        return speed, 0.0, None
    if variant == 1:
        return round(speed * 0.96, 3), 0.0, None
    return speed, TAKE_TEMPERATURE, 1000 + variant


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
        backend = (os.environ.get("OMNIVOICE_BACKEND") or "torch").strip().lower()
        self.backend = backend if backend in BACKENDS else "torch"
        self.mlx_model = os.environ.get("OMNIVOICE_MLX_MODEL") or "mlx-community/OmniVoice-bf16"
        self.voxcpm_model = os.environ.get("OMNIVOICE_VOXCPM_MODEL") or "mlx-community/VoxCPM2-8bit"
        self.voxcpm_pt_model = os.environ.get("OMNIVOICE_VOXCPM_PT_MODEL") or "openbmb/VoxCPM2"
        self._vox_impl: Optional[str] = None  # "mlx" | "pytorch" once a VoxCPM2 worker is loaded
        data_dir = Path(os.environ.get("PODCAST_DATA_DIR") or APP_DIR / "data")
        self.work_dir = data_dir / "cache" / "mlx"
        self.mlx_log = data_dir / "logs" / "mlx_worker.log"
        self._mlx = None  # MlxWorker when backend == "mlx"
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

    def _build_torch_model(self):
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
        return OmniVoice.from_pretrained(self.model_name, device_map=device, dtype=dtype, **kwargs), device

    def _load(self) -> None:
        if self.mock:
            with self._state_lock:
                self.state = "ready"
            return
        if self.backend in MLX_BACKENDS:
            self._load_mlx()
            return
        try:
            model, device = self._build_torch_model()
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

    def _load_mlx(self) -> None:
        import mlx_backend

        try:
            import omnivoice  # noqa: F401  Core helpers (length, post-processing) are needed too

            worker = mlx_backend.MlxWorker(self.mlx_log)
            impl = mlx_backend.voxcpm_impl() if self.backend == "voxcpm2" else None
            if impl == "pytorch":  # the original VoxCPM2 in its own environment, same line protocol
                py = mlx_backend.vox_pt_python()
                if py is None:
                    raise RuntimeError(mlx_backend.voxcpm_availability()[1])
                info = worker.start(self.voxcpm_pt_model, python=py, script=mlx_backend.vox_pt_worker_script(),
                                    extra_env={"VOXCPM_MPS_DTYPE": mlx_backend.voxcpm_pt_dtype()})
            else:
                info = worker.start(self.voxcpm_model if self.backend == "voxcpm2" else self.mlx_model)
        except Exception as e:
            log.exception("MLX backend failed to start")
            with self._state_lock:
                self.state = "error"
                self.error = f"{type(e).__name__}: {e}"
            return
        with self._lock, self._state_lock:
            if self._mlx is not None:
                self._mlx.stop()
            self._mlx = worker
            self._vox_impl = impl
            self.device = info.get("device") or "pytorch" if impl == "pytorch" else "mlx"
            self._prompt_cache.clear()
            self.state = "ready"
        log.info("%s model ready (%ss)", "VoxCPM2 (PyTorch)" if impl == "pytorch" else "MLX", info.get("seconds"))

    # --------------------------------------------------------------- backend
    def backends(self) -> dict:
        import mlx_backend

        ok, why = mlx_backend.availability()
        vok, vwhy = mlx_backend.voxcpm_availability()
        return {"torch": True, "mlx": ok, "mlx_hint": why, "voxcpm2": vok, "voxcpm2_hint": vwhy,
                "voxcpm2_impl": mlx_backend.voxcpm_impl()}

    @property
    def vox_impl(self) -> str:
        """The VoxCPM2 in use (or the one that would load): "pytorch" (original) or "mlx" (port)."""
        if self._vox_impl:
            return self._vox_impl
        import mlx_backend

        return mlx_backend.voxcpm_impl()

    def set_backend(self, name: str) -> bool:
        """Switch between PyTorch and MLX; reloads in the background. True if it changed."""
        name = (name or "").strip().lower()
        if name not in BACKENDS:
            raise ValueError(f"ไม่รู้จักตัวประมวลผล {name!r}")
        if name in MLX_BACKENDS:
            import mlx_backend

            ok, why = mlx_backend.availability() if name == "mlx" else mlx_backend.voxcpm_availability()
            if not ok:
                raise ValueError(why)
        with self._lock, self._state_lock:
            if self.state == "loading":
                raise RuntimeError("กำลังโหลดโมเดลอยู่ ลองใหม่อีกครั้ง")
            if name == self.backend and self.state == "ready":
                return False
            self._release_all()
            self.backend = name
            self.state = "idle"
            self.error = None
        self.start_loading()
        return True

    def shutdown(self) -> None:
        with self._state_lock:
            if self._mlx is not None:
                self._mlx.stop()
                self._mlx = None

    def _release_all(self) -> None:
        if self._mlx is not None:
            self._mlx.stop()
            self._mlx = None
        self._vox_impl = None
        self._release_torch()
        self._prompt_cache.clear()

    def _release_torch(self) -> None:
        if self._model is None:
            return
        self._model = None
        self._asr_loaded = False
        gc.collect()
        try:
            import torch

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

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
            temporary = False
            if self._model is None:  # MLX backend: PyTorch encodes voices, then is released
                try:
                    self._model, _ = self._build_torch_model()
                except Exception as e:
                    raise RuntimeError(f"โหลดโมเดลสำหรับสร้างเสียงใหม่ไม่สำเร็จ ({type(e).__name__}: {e})") from e
                temporary = True
            try:
                if ref_text is None:
                    self._ensure_asr()
                prompt = self._model.create_voice_clone_prompt(ref_audio=str(ref_audio), ref_text=ref_text)
                used_text = (getattr(prompt, "ref_text", None) or "").strip()
                if ref_text is None and not used_text.strip(" .。!?"):
                    raise ValueError("ถอดเสียงจากคลิปไม่ได้ข้อความ กรุณาพิมพ์ข้อความที่พูดในคลิปเอง")
                _atomic_write(out_path, lambda tmp: prompt.save(str(tmp)))
                self._prompt_cache.pop(str(out_path), None)
                return ref_text if ref_text is not None else used_text
            finally:
                if temporary:
                    self._release_torch()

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
        self, text: str, prompt_path: Path, speed: float = 1.0, num_step: int = 32, timeout: Optional[float] = None,
        variant: int = 0,
    ) -> np.ndarray:
        """variant 0 = the normal, deterministic take. Other variants give a
        different take of the same text for "best of N" (see take_params)."""
        speed, temperature, seed = take_params(variant, speed)
        self._require_ready()
        if prompt_path is None or not Path(prompt_path).is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์เสียงต้นแบบ (prompt.pt) ของเสียงนี้: {prompt_path}")
        with _Acquired(self._lock, timeout):
            if self.mock:
                return _mock_audio(text, speed)
            if self.backend == "voxcpm2":
                return self._synthesize_vox(text, Path(prompt_path), speed, num_step, variant)
            if self.backend == "mlx":
                return self._synthesize_mlx(text, Path(prompt_path), speed, num_step, temperature, seed)
            prompt = self._load_prompt(Path(prompt_path))
            if seed is not None:
                import torch

                torch.manual_seed(seed)
            audio = self._model.generate(
                text=text,
                language="th",
                voice_clone_prompt=prompt,
                speed=speed,
                num_step=int(num_step),
                class_temperature=temperature,  # 0.0 = deterministic: same text -> same voice
            )
            return np.asarray(audio[0], dtype=np.float32)


    def _synthesize_mlx(self, text: str, prompt_path: Path, speed: float, num_step: int,
                        temperature: float = 0.0, seed: Optional[int] = None) -> np.ndarray:
        """Caller holds self._lock."""
        import mlx_backend as mb

        if self._mlx is None or not self._mlx.alive():
            with self._state_lock:
                self.state = "error"
                self.error = "MLX หยุดทำงาน — กดโหลดโมเดลใหม่ หรือเปลี่ยนไปใช้ PyTorch"
            raise RuntimeError(self.error)
        prompt = self._load_prompt(prompt_path)
        tokens = mb.ref_tokens_array(prompt)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        ref_file, out_file = self.work_dir / "ref_tokens.npy", self.work_dir / "out.npy"
        np.save(ref_file, tokens)
        duration = mb.estimate_duration_s(text, prompt.ref_text, int(tokens.shape[0]), speed)
        try:
            self._mlx.request(
                {"cmd": "synth", "text": text, "ref_tokens": str(ref_file), "ref_text": prompt.ref_text,
                 "duration_s": duration, "num_steps": int(num_step), "language": "th",
                 "class_temperature": float(temperature), "seed": seed, "out": str(out_file)},
                timeout=max(120.0, 30.0 * duration),
            )
        except mb.WorkerError as e:
            with self._state_lock:
                self.state = "error"
                self.error = str(e)
            raise
        raw = np.load(out_file)
        return mb.post_process(raw, getattr(prompt, "ref_rms", None))


    def _synthesize_vox(self, text: str, prompt_path: Path, speed: float, num_step: int,
                        variant: int = 0) -> np.ndarray:
        """VoxCPM2 through the MLX worker. Caller holds self._lock.

        The voice is the clip's original audio plus what is said in it (VoxCPM2
        encodes audio itself; the OmniVoice prompt.pt is only used for its loudness). VoxCPM2 always samples,
        so every take has a fixed seed: the same sentence gives the same audio.
        It has no speed control, and stretching afterwards spoils it: `speed` is ignored.
        """
        import audio_utils
        import mlx_backend as mb

        if self._mlx is None or not self._mlx.alive():
            with self._state_lock:
                self.state = "error"
                self.error = "MLX หยุดทำงาน — กดโหลดโมเดลใหม่ หรือเปลี่ยนตัวประมวลผล"
            raise RuntimeError(self.error)
        ref_wav = mb.voice_wav(prompt_path)
        ref_text = mb.voice_ref_text(prompt_path)
        text = vox_text(text)
        if not text:  # only an OmniVoice sound such as [laughter]: VoxCPM2 cannot make it
            return np.zeros(int(0.3 * SAMPLE_RATE), dtype=np.float32)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        out_file = self.work_dir / "out_vox.npy"
        try:
            cfg = max(2.0, float(os.environ.get("PODCAST_VOXCPM_CFG", "2.0")))
        except ValueError:
            cfg = 2.0
        variant = int(variant or 0)
        try:
            msg = self._mlx.request(
                {"cmd": "synth_vox", "text": text, "ref_audio": str(ref_wav),
                 # clip + its transcript ("ultimate cloning"): steadier, closer to the voice
                 "prompt_audio": str(ref_wav) if ref_text else None, "prompt_text": ref_text or None,
                 "inference_timesteps": mb.voxcpm_steps(num_step), "cfg_value": cfg,
                 "seed": 1000 + variant if variant else 0, "out": str(out_file)},
                # the original on MPS: about 2x real time in float16, up to 27x in float32
                timeout=max(180.0, 3.0 * len(text)) * (4 if self._vox_impl == "pytorch" else 1),
            )
        except mb.WorkerError as e:
            with self._state_lock:
                self.state = "error"
                self.error = str(e)
            raise
        raw = np.asarray(np.load(out_file), dtype=np.float32).reshape(-1)
        audio = audio_utils.resample(raw, int(msg.get("sample_rate") or 48000), SAMPLE_RATE)
        # No time-stretch: WSOLA made VoxCPM2 speech wavy (2026-11-15: the app's sentence at
        # speed 0.792 matched "test file + WSOLA 0.792" exactly; pitch jumps 0.015 -> 0.026).
        # VoxCPM2 has no speed control, so the speed setting does not apply to it.
        try:
            rms = getattr(self._load_prompt(prompt_path), "ref_rms", None)
        except Exception:  # loudness is cosmetic: never fail a sentence for it
            rms = None
        return mb.post_process(audio, rms)


_NATIVE_TAG = None


def vox_text(text: str) -> str:
    """Text for VoxCPM2: drop OmniVoice's own sound tags ([question-en], [laughter], ...),
    which it would otherwise try to read or turn into odd sounds."""
    global _NATIVE_TAG
    import re

    if _NATIVE_TAG is None:
        _NATIVE_TAG = re.compile(r"\[[^\[\]]{1,40}\]")
    return re.sub(r"\s{2,}", " ", _NATIVE_TAG.sub(" ", text)).strip()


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
