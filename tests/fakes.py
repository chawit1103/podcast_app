"""Light stand-ins for `torch` and `omnivoice` so engine tests run without a
model download, without a GPU and without torch installed.

The fake model records every call and flags any overlap between model calls,
so tests can check the Engine's locking and the ASR lifecycle.
"""

from __future__ import annotations

import threading
import time
import types
from pathlib import Path

import numpy as np


class FakePrompt:
    def __init__(self, ref_text: str) -> None:
        self.ref_text = ref_text
        # like Core's VoiceClonePrompt: audio tokens [8 codebooks, T frames] + loudness
        self.ref_audio_tokens = np.arange(8 * 50, dtype=np.int32).reshape(8, 50) % 1024
        self.ref_rms = 0.05

    def save(self, path: str) -> None:
        if FakeModel.fail_save:
            # simulate a crash half way through writing the file
            Path(path).write_text("PARTIAL", encoding="utf-8")
            raise OSError("disk full")
        Path(path).write_text(self.ref_text, encoding="utf-8")

    @classmethod
    def load(cls, path: str, map_location: str = "cpu") -> "FakePrompt":
        FakeModel.prompt_loads += 1
        return cls(Path(path).read_text(encoding="utf-8"))


class FakeModel:
    # class-level knobs, reset by reset()
    fail_save = False
    prompt_loads = 0

    def __init__(self, asr_model_name=None, asr_device=None) -> None:
        self._asr_pipe = None
        self._asr_model_name = asr_model_name or "openai/whisper-large-v3-turbo"
        self._asr_device = asr_device
        self.calls: list = []
        self.asr_loads = 0
        self.fail_asr_times = 0
        self.asr_text = "ข้อความที่ถอดจากคลิปที่ตัดแล้ว"
        self.overlap = False
        self._active = 0
        self._guard = threading.Lock()
        self.delay = 0.02

    # -- helpers to detect two model calls running at the same time
    def _enter(self, name: str) -> None:
        with self._guard:
            self._active += 1
            if self._active > 1:
                self.overlap = True
            self.calls.append(name)
        time.sleep(self.delay)

    def _exit(self) -> None:
        with self._guard:
            self._active -= 1

    # -- the public OmniVoice API used by podcast_app
    def load_asr_model(self, model_name=None, device=None) -> None:
        self._enter("load_asr_model")
        try:
            if self.fail_asr_times > 0:
                self.fail_asr_times -= 1
                raise OSError("cannot reach huggingface.co")
            self.asr_loads += 1
            self._asr_pipe = object()
        finally:
            self._exit()

    def transcribe(self, audio) -> str:
        self._enter("transcribe")
        try:
            if self._asr_pipe is None:
                raise RuntimeError("ASR model is not loaded. Call model.load_asr_model() first.")
            # the raw, untrimmed file: what the old Engine used to send
            return "ข้อความจากไฟล์ดิบทั้งไฟล์"
        finally:
            self._exit()

    def create_voice_clone_prompt(self, ref_audio, ref_text=None, preprocess_prompt=True):
        self._enter("create_voice_clone_prompt")
        try:
            self.last_prompt_args = {"ref_audio": ref_audio, "ref_text": ref_text}
            if ref_text is None:
                # Core trims long clips first, then transcribes the trimmed audio
                if self._asr_pipe is None:
                    self.load_asr_model_inner()
                text = self.asr_text
            else:
                text = ref_text
            return FakePrompt(text + ("" if not text or text.endswith(".") else "."))
        finally:
            self._exit()

    def load_asr_model_inner(self) -> None:  # Core's own lazy load, inside the call
        self.asr_loads += 1
        self._asr_pipe = object()

    def generate(self, text, language=None, voice_clone_prompt=None, speed=1.0, num_step=32, **kw):
        self._enter("generate")
        try:
            return [np.zeros(int(0.1 * 24000), dtype=np.float32)]
        finally:
            self._exit()


class FakeOmniVoice:
    loads = 0
    fail_next = 0
    load_delay = 0.05
    last_kwargs: dict = {}
    instances: list = []

    @classmethod
    def from_pretrained(cls, name, **kwargs):
        cls.loads += 1
        cls.last_kwargs = dict(kwargs)
        time.sleep(cls.load_delay)
        if cls.fail_next > 0:
            cls.fail_next -= 1
            raise OSError("model download failed")
        m = FakeModel(kwargs.get("asr_model_name"), kwargs.get("asr_device"))
        cls.instances.append(m)
        return m


def reset() -> None:
    FakeModel.fail_save = False
    FakeModel.prompt_loads = 0
    FakeOmniVoice.loads = 0
    FakeOmniVoice.fail_next = 0
    FakeOmniVoice.load_delay = 0.05
    FakeOmniVoice.last_kwargs = {}
    FakeOmniVoice.instances = []


def fake_modules() -> dict:
    torch = types.ModuleType("torch")
    torch.float32, torch.float16 = "float32", "float16"
    omnivoice = types.ModuleType("omnivoice")
    omnivoice.OmniVoice = FakeOmniVoice
    omnivoice.VoiceClonePrompt = FakePrompt
    return {"torch": torch, "omnivoice": omnivoice}
