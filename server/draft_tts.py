"""Quick draft read-through with PyThaiTTS (MakHamTTS "makham_paradee").

Why: OmniVoice at 32 steps is slow, so listening to a whole episode before
rendering it costs many minutes. makham_paradee is an 8 MB ONNX model bundled
inside the pythaitts package (no download, CPU only, ~45x real time), so the
whole script can be heard in seconds to check flow, pauses and obvious
misreadings before the real render.

The draft is NOT the episode voice: it is one fixed female voice, no cloning,
no mood clips and no inline sounds. It reads the same text OmniVoice gets
(``tts_text``: numbers spelled out, user dictionary applied), with tags removed,
and keeps the project's pauses, speed and sound effects so the timing is close.

pythaitts is optional: when it is missing, ``availability()`` says how to
install it and the rest of the app works as before.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import List, Optional, Tuple

import numpy as np

log = logging.getLogger("draft")

MODEL_NAME = "makham_paradee"
SAMPLE_RATE = 24000  # makham_paradee output rate (same as OmniVoice)
from platform_util import setup_hint  # noqa: E402

INSTALL_HINT = "ยังไม่ได้ติดตั้ง PyThaiTTS — " + setup_hint("draft")

_TAG = re.compile(r"\[[^\[\]\n]{1,80}\]")
# a hyphen between Thai letters = syllable marks from a PyThaiTTS-style reading
_THAI_HYPHEN = re.compile(r"(?<=[ก-๎])-(?=[ก-๎])")


def availability() -> Tuple[bool, str]:
    try:
        import pythaitts  # noqa: F401
        import onnxruntime  # noqa: F401
    except Exception:
        return False, INSTALL_HINT
    return True, ""


def version() -> Optional[str]:
    try:
        from importlib.metadata import version as _v

        return _v("pythaitts")
    except Exception:
        return None


def draft_text(tts_text: str) -> str:
    """The model text without tags (the draft voice can't do moods or sounds)."""
    s = _TAG.sub(" ", tts_text or "")
    s = _THAI_HYPHEN.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


class DraftEngine:
    """Loads makham_paradee on first use; one request at a time."""

    def __init__(self) -> None:
        self._tts = None
        self._lock = threading.Lock()
        self.load_seconds: Optional[float] = None

    def loaded(self) -> bool:
        return self._tts is not None

    def _ensure(self):
        if self._tts is None:
            ok, why = availability()
            if not ok:
                raise RuntimeError(why)
            from pythaitts import TTS

            t0 = time.time()
            self._tts = TTS(pretrained=MODEL_NAME)
            self.load_seconds = round(time.time() - t0, 2)
            log.info("draft model %s loaded in %.2fs", MODEL_NAME, self.load_seconds)
        return self._tts

    def speak(self, text: str, speed: float = 1.0) -> np.ndarray:
        """Text (already normalised by the app) -> float32 mono at 24 kHz."""
        text = draft_text(text)
        if not text:
            return np.zeros(0, dtype=np.float32)
        with self._lock:
            tts = self._ensure()
            # preprocess=False: the app already spelled out numbers, ๆ and the
            # dictionary; stream() cuts long text below the model's phoneme limit
            chunks: List[np.ndarray] = [
                np.asarray(c, dtype=np.float32).reshape(-1)
                for c in tts.stream(text, preprocess=False, speed=float(speed or 1.0))
            ]
        chunks = [c for c in chunks if c.size]
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        gap = np.zeros(int(0.08 * SAMPLE_RATE), dtype=np.float32)
        out: List[np.ndarray] = []
        for i, c in enumerate(chunks):
            if i:
                out.append(gap)
            out.append(c)
        return np.clip(np.concatenate(out), -1.0, 1.0).astype(np.float32)


draft_engine = DraftEngine()
