"""Listen back to every generated sentence with Whisper and flag misreadings.

OmniVoice sometimes repeats words, skips a phrase, or misreads a rare word.
Instead of the user listening to a whole 20-30 minute episode to find them,
each sentence is transcribed and compared with the text the model was given:

  * CER (character error rate) on Thai text with spaces/punctuation removed,
    numbers in the transcript spelled out the same way the app spells them;
  * length ratio heard/expected (repeats -> > 1, skipped words -> < 1);
  * a word-level diff so the UI can show *which* words differ.

Whisper itself is not perfect on Thai (on correct sentences it measured
0-9 % CER in a check with real recordings, 2026-11-01), so the thresholds leave
room for that and the verdict is a hint to listen, not proof of an error.

The model (openai/whisper-large-v3-turbo by default, same one the voice
library uses) runs through transformers on MPS/CPU, independent of the TTS
backend, so it also works with MLX. It is loaded on first use.

PODCAST_TTS_MOCK=1: no model; transcribe() returns the expected text (tests
can set ``verifier.fake_hear`` to simulate mistakes).
"""

from __future__ import annotations

import difflib
from functools import lru_cache
import logging
import os
import re
import threading
import time
from typing import Callable, Dict, List, Optional

import numpy as np

log = logging.getLogger("verify")

ASR_MODEL = os.environ.get("PODCAST_ASR_MODEL", "openai/whisper-large-v3-turbo")
ASR_RATE = 16000

# Verdict thresholds, on a PHONETIC CER: both texts romanised (royin, r = l,
# tones dropped), so Whisper's usual Thai homophone spellings (นาย/ใน,
# ข้า/ค่า, มอม/หม่อม, ลูบ/รูป, ญาติ/ยาด) don't count. Calibrated on the user's
# 96 checked sentences of ชีวิตของมอม (2026-11-13): correct ones scored
# 0.00-0.11, clear misreadings 0.25+.
OK_CER = 0.12
WARN_CER = 0.22
SHORT_CHARS = 20  # one misheard word in a short sentence is a big share: be lenient
SHORT_WARN_CER = 0.40
RATIO_LOW, RATIO_HIGH = 0.80, 1.22
MIN_CHARS = 6  # shorter references (a lone drawn-out word) are not judged

_TAG = re.compile(r"\[[^\[\]\n]{1,80}\]")
_JUNK = re.compile(r"[\s.,!?\"'“”‘’…ๆฯ\-–—:;()\[\]{}<>/\\|*_#~`]+")


def _thai_words(text: str) -> List[str]:
    try:
        from pythainlp.tokenize import word_tokenize

        words = (_JUNK.sub("", w) for w in word_tokenize(text, engine="newmm"))
        return [w for w in words if w]
    except Exception:  # pragma: no cover
        return [w for w in text.split() if w]


_MARKER = re.compile(r"\[ลาก:([^:\]\s]+):")


def reference_text(tts_text: str) -> str:
    """What the listener should hear: tags and drawn-out words removed."""
    return re.sub(r"\s+", " ", _TAG.sub(" ", tts_text or "")).strip()


def held_words(tts_text: str) -> List[str]:
    """Drawn-out sound words ([ลาก:หวอ:3:rise] -> หวอ): Whisper may or may not write them."""
    return _MARKER.findall(tts_text or "")


def _similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def significant(issue: dict, allow_extra: bool = False) -> bool:
    """An issue worth a listen (not Whisper writing a sound-alike word)."""
    exp, heard = issue["expected"], issue["heard"]
    if (exp, heard) in ACCEPTED:
        return False
    if issue["type"] == "extra":
        return not allow_extra and len(phonetic(heard)) >= 3
    if issue["type"] == "missing":
        return len(phonetic(exp)) >= 3
    pe, ph = phonetic(exp), phonetic(heard)
    if pe == ph:
        return False
    # words added or dropped inside the block (ตัวจริง -> ตัวจริงตัวจริง) stay visible
    return abs(len(ph) - len(pe)) >= 3 or _similar(pe, ph) < 0.6


def spoken_form(heard: str) -> str:
    """Whisper writes numbers as digits (8, 1975, 20%): spell them like the app does."""
    from thai_text import normalize_for_tts

    return reference_text(normalize_for_tts(heard or "", {}))


# (expected, heard) word pairs the user confirmed as "Whisper's mistake, the
# audio is right" (approve button). main.py loads/saves them.
ACCEPTED: set = set()


def set_accepted(pairs) -> None:
    ACCEPTED.clear()
    ACCEPTED.update((str(a), str(b)) for a, b in pairs)


@lru_cache(maxsize=20000)
def _roman(word: str) -> str:
    if not re.search(r"[\u0E01-\u0E4E]", word):
        return word.lower()
    try:
        from pythainlp.transliterate import romanize

        return romanize(word, engine="royin")
    except Exception:  # pragma: no cover
        return word


def phonetic(text: str) -> str:
    """Sound-alike form for comparing: royin romanisation, r/l merged."""
    return "".join(_roman(w) for w in _thai_words(text)).lower().replace("r", "l")


def squash(text: str) -> str:
    return _JUNK.sub("", (text or "").lower())


def cer(hyp: str, ref: str) -> float:
    h, r = squash(hyp), squash(ref)
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(r) + 1))
    for i, ch in enumerate(h, 1):
        p, d[0] = d[0], i
        for j, cr in enumerate(r, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ch != cr))
    return d[-1] / len(r)


def word_diff(ref: str, heard: str) -> Dict[str, list]:
    """Token lists for both texts, each token marked when it is not matched."""
    a, b = _thai_words(ref), _thai_words(heard)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    ref_out, heard_out, issues = [], [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        bad = op != "equal" and "".join(a[i1:i2]) != "".join(b[j1:j2])
        ref_out += [[w, bad] for w in a[i1:i2]]
        heard_out += [[w, bad] for w in b[j1:j2]]
        if op == "replace" and "".join(a[i1:i2]) == "".join(b[j1:j2]):
            continue  # same text, only cut into words differently
        if op == "replace":
            issues.append({"type": "changed", "expected": "".join(a[i1:i2]), "heard": "".join(b[j1:j2])})
        elif op == "delete":
            issues.append({"type": "missing", "expected": "".join(a[i1:i2]), "heard": ""})
        elif op == "insert":
            issues.append({"type": "extra", "expected": "", "heard": "".join(b[j1:j2])})
    return {"ref": ref_out, "heard": heard_out, "issues": issues}


def _aligned(ref: str, heard: str):
    """(ref words, heard words) per diff block, with pure insertions dropped from heard."""
    a, b = _thai_words(ref), _thai_words(heard)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        yield "".join(a[i1:i2]), ("" if op == "insert" else "".join(b[j1:j2]))


def judge(tts_text: str, heard_raw: str) -> dict:
    """Compare a transcript with the sentence's model text -> check record."""
    ref = reference_text(tts_text)
    heard = spoken_form(heard_raw)
    for w in held_words(tts_text):  # a drawn-out word is not part of the reference
        base = w.rstrip("อ") or w  # Whisper writes a long เฮ้อ as เฮ้เฮ้เฮ้ / เฮ้ออออ
        heard = re.sub("(?:" + re.escape(base) + "อ*)+", " ", heard)
    n_ref = len(squash(ref))
    out = {"heard": (heard_raw or "").strip(), "checked_at": round(time.time())}
    if n_ref < MIN_CHARS:
        out.update(verdict="skip", cer=None, ratio=None, note="ประโยคสั้นมาก (เช่น คำลากเสียงคำเดียว) ไม่ได้ตรวจ")
        return out
    d = word_diff(ref, heard)
    # inline sounds ([laughter] ...) may be written out by Whisper ("ฮ่าฮ่า"):
    # words heard *in addition* to the script are not counted then
    sounds = bool(re.search(r"\[(?!ลาก:)[^\]]+\]", tts_text or ""))
    if sounds:
        heard_for_score = "".join(h for _, h in _aligned(ref, heard))
    else:
        heard_for_score = heard
    c = cer(phonetic(heard_for_score), phonetic(ref))
    ratio = len(squash(heard_for_score)) / n_ref
    notes = []
    if ratio > RATIO_HIGH:
        notes.append("ได้ยินยาวกว่าบท อาจอ่านซ้ำหรือมีคำเกิน")
    elif ratio < RATIO_LOW:
        notes.append("ได้ยินสั้นกว่าบท อาจอ่านข้ามหรืออ่านไม่จบ")
    marked = [i for i in d["issues"] if significant(i, allow_extra=sounds)]
    for i in d["issues"]:
        i["significant"] = i in marked
    bad_cer = SHORT_WARN_CER if n_ref < SHORT_CHARS else WARN_CER
    if c > bad_cer or not (RATIO_LOW - 0.05 <= ratio <= RATIO_HIGH + 0.05):
        verdict = "bad"
    elif (c > OK_CER and n_ref >= SHORT_CHARS) or c > WARN_CER or not (RATIO_LOW <= ratio <= RATIO_HIGH) or marked:
        verdict = "warn"
    else:
        verdict = "ok"
    out.update(verdict=verdict, cer=round(c, 3), ratio=round(ratio, 2), note=" · ".join(notes),
               ref_words=d["ref"], heard_words=d["heard"], issues=d["issues"][:12])
    return out


def rejudge(check: dict, tts_text: str) -> dict:
    """Re-score a saved check with the current rules (no new transcription)."""
    if not check or check.get("verdict") in (None, "error") or "heard" not in check:
        return check
    keep = {k: check[k] for k in ("audio_key", "take", "approved", "chosen_by_user", "asr_seconds", "word_times")
            if k in check}
    new = judge(tts_text, check.get("heard", ""))
    new["checked_at"] = check.get("checked_at", new["checked_at"])
    return {**new, **keep}


def score(check: Optional[dict]) -> float:
    """Lower is better (for picking the best take)."""
    if not check or check.get("cer") is None:
        return 0.5
    return float(check["cer"]) + 0.5 * abs(1.0 - float(check.get("ratio") or 1.0))


def _even_times(text: str, dur: float) -> list:
    """Mock word times: the text cut into words spread evenly over the audio."""
    words = _thai_words(text)
    total = sum(len(w) for w in words) or 1
    out, t = [], 0.0
    for w in words:
        d = dur * len(w) / total
        out.append([w, round(t, 2), round(t + d, 2)])
        t += d
    return out


def locate(word: str, tts_text: str, shown_text: str, check: Optional[dict], quick: Optional[dict],
           duration: float) -> Optional[dict]:
    """Where a word is heard in the sentence audio -> {"start", "end", "approx"}.

    With Whisper word times the script is aligned character by character to
    what Whisper heard, so the time is right even when the words differ a
    little. Without them the position in the text is spread over the voiced
    part of the audio (quick_check onset/offset): "approx", a wider clip.
    """
    w = squash(word)
    ref = squash(reference_text(tts_text))
    pos = ref.find(w) if w else -1
    base = ref
    if pos < 0:  # the word was replaced by its dictionary reading: use the shown text
        base = squash(reference_text(shown_text))
        pos = base.find(w)
        if pos < 0 or not base:
            return None
        frac0, frac1 = pos / len(base), (pos + len(w)) / len(base)
    else:
        frac0, frac1 = pos / max(1, len(ref)), (pos + len(w)) / max(1, len(ref))
    times = (check or {}).get("word_times") or []
    if times and base is ref:
        chars, starts, ends = [], [], []
        for piece, s, e in times:
            p = squash(piece)
            for k, ch in enumerate(p):
                chars.append(ch)
                starts.append(s + (e - s) * k / max(1, len(p)))
                ends.append(s + (e - s) * (k + 1) / max(1, len(p)))
        heard = "".join(chars)
        if heard:
            mapped = []
            for blk in difflib.SequenceMatcher(None, ref, heard, autojunk=False).get_matching_blocks():
                for k in range(blk.size):
                    if pos <= blk.a + k < pos + len(w):
                        mapped.append(blk.b + k)
            if mapped:
                s, e = starts[min(mapped)], ends[max(mapped)]
                return {"start": round(max(0.0, s - 0.15), 2), "end": round(min(duration, e + 0.2), 2), "approx": False}
    on = float((quick or {}).get("onset") or 0.0)
    off = float((quick or {}).get("offset") or duration or 0.0)
    span = max(0.1, off - on)
    s, e = on + span * frac0, on + span * frac1
    return {"start": round(max(0.0, s - 0.6), 2), "end": round(min(duration, e + 0.6), 2), "approx": True}


class Verifier:
    def __init__(self) -> None:
        self.mock = os.environ.get("PODCAST_TTS_MOCK") == "1"
        self._pipe = None
        self._lock = threading.Lock()
        self.error: Optional[str] = None
        self.device: Optional[str] = None
        self.fake_hear: Optional[Callable[[str], str]] = None  # tests: expected text -> "heard" text
        self.word_times = os.environ.get("PODCAST_ASR_WORD_TIMES", "1") != "0"

    def loaded(self) -> bool:
        return self.mock or self._pipe is not None

    def status(self) -> dict:
        return {"model": "mock" if self.mock else ASR_MODEL, "loaded": self.loaded(), "device": self.device,
                "error": self.error}

    def _load(self):
        import torch
        from transformers import pipeline

        dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        t0 = time.time()
        try:
            pipe = pipeline("automatic-speech-recognition", model=ASR_MODEL, device=dev, dtype=torch.float32)
        except TypeError:  # older transformers
            pipe = pipeline("automatic-speech-recognition", model=ASR_MODEL, device=dev, torch_dtype=torch.float32)
        self.device = dev
        log.info("Whisper %s loaded on %s in %.1fs", ASR_MODEL, dev, time.time() - t0)
        return pipe

    def unload(self) -> None:
        with self._lock:
            self._pipe = None
        try:
            import gc

            import torch

            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass

    def transcribe(self, audio: np.ndarray, sr: int, expected: str = "") -> str:
        return self.transcribe_words(audio, sr, expected)[0]

    def transcribe_words(self, audio: np.ndarray, sr: int, expected: str = ""):
        """-> (text, [[piece, start, end], ...]). Word times let the app play
        just one word of a sentence (risk-word review); [] when unavailable."""
        if self.mock:
            ref = reference_text(expected)
            text = self.fake_hear(ref) if self.fake_hear else ref
            dur = len(np.asarray(audio).reshape(-1)) / float(sr or 1)
            return text, _even_times(text, dur)
        from audio_utils import resample

        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if sr != ASR_RATE:
            x = resample(x, sr, ASR_RATE)
        with self._lock:
            if self._pipe is None:
                try:
                    self._pipe = self._load()
                    self.error = None
                except Exception as e:
                    self.error = f"โหลด Whisper ไม่สำเร็จ ({type(e).__name__}: {e})"
                    raise RuntimeError(self.error) from e
            # language forced: Whisper sometimes translates Thai into English.
            # No prompt / previous text is given: Whisper would "hear" the script.
            gk = {"language": "th", "task": "transcribe"}
            inp = {"array": x, "sampling_rate": ASR_RATE}
            r = None
            if self.word_times:
                try:
                    r = self._pipe(dict(inp), return_timestamps="word", generate_kwargs=gk)
                except Exception as e:  # some transformers/MPS builds can't: plain text then
                    log.warning("Whisper word timestamps unavailable (%s); using text only", e)
                    self.word_times = False
            if r is None:
                r = self._pipe(dict(inp), generate_kwargs=gk)
        text = r.get("text") if isinstance(r, dict) else str(r)
        times = []
        for c in (r.get("chunks") or []) if isinstance(r, dict) else []:
            ts = c.get("timestamp") or (None, None)
            if ts[0] is not None:
                times.append([c.get("text") or "", round(float(ts[0]), 2),
                              round(float(ts[1] if ts[1] is not None else ts[0]), 2)])
        return (text or "").strip(), times

    def check(self, audio: np.ndarray, sr: int, tts_text: str) -> dict:
        t0 = time.time()
        heard, times = self.transcribe_words(audio, sr, tts_text)
        out = judge(tts_text, heard)
        out["asr_seconds"] = round(time.time() - t0, 2)
        if times:
            out["word_times"] = times
        return out


verifier = Verifier()
