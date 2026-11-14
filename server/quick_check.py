"""Fast checks on a generated sentence that need no speech model (ข้อ 3).

They run on every sentence right after it is made (a few milliseconds) and
catch the worst failures OmniVoice produces, which are also the ones a
listener notices first:

  * speaking rate far from the rest of the episode -> repeated words, babble,
    or a long drawn vowel (too slow) / skipped words, cut sentence (too fast);
  * a long silence inside the sentence;
  * a sentence that stops while the voice is still loud (cut off);
  * near-silent or clipped audio.

The rate is judged *relative* to the other sentences of the same episode
(``judge``), because every cloned voice speaks at its own pace. Calibrated on
533 tag-free sentences of the user's episodes (2026-11-14): 99 % of them lie
between 0.59 and 1.49 of the episode's median rate.

These are hints to listen, never proof: the verdict is at most "warn".
"""

from __future__ import annotations

import re
import statistics
from typing import Dict, Iterable, List, Optional

import numpy as np

FRAME = 0.02  # seconds
_TAG = re.compile(r"\[[^\[\]\n]{1,80}\]")
_JUNK = re.compile(r"[\s.,!?\"'“”‘’…ๆฯ\-–—:;()]+")

RATE_SLOW, RATE_FAST = 0.55, 1.75  # x episode median (chars per voiced second)
MIN_RATE_CHARS = 20  # shorter sentences vary too much to judge the rate
MIN_REFERENCE = 8  # sentences needed before the episode median is trusted
FALLBACK_CPS = (6.0, 30.0)  # absolute limits while the episode is still short
LONG_GAP = 1.6  # seconds of silence inside a sentence ("..." gives up to ~1 s)
CUT_DB = -12.0  # last frames this close to the peak = still speaking
SILENT_DB = -45.0
CLIP_SHARE = 0.002

MESSAGES = {
    "slow": "พูดช้ากว่าประโยคอื่นในตอนมาก อาจอ่านซ้ำ ลากเสียง หรือมีเสียงแปลก",
    "fast": "พูดเร็วกว่าประโยคอื่นในตอนมาก อาจข้ามคำหรืออ่านไม่จบ",
    "gap": "มีช่วงเงียบยาวกลางประโยค",
    "cut": "เสียงจบห้วน อาจถูกตัดท้าย",
    "silent": "แทบไม่มีเสียง",
    "clip": "เสียงแตก (ดังเกิน)",
}


def plain_chars(tts_text: str) -> int:
    return len(_JUNK.sub("", _TAG.sub("", tts_text or "")))


def analyze(audio: np.ndarray, sr: int, tts_text: str) -> dict:
    """Measurements of one sentence; flags that do not depend on other sentences."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    f = max(1, int(sr * FRAME))
    n = len(x) // f
    out: Dict = {"chars": plain_chars(tts_text), "tagged": bool(_TAG.search(tts_text or "")), "flags": []}
    if n < 3:
        out.update(voiced=0.0, cps=None, onset=0.0, offset=0.0, gap=0.0)
        out["flags"].append("silent")
        return out
    db = 20 * np.log10(np.sqrt((x[: n * f].reshape(n, f) ** 2).mean(1)) + 1e-9)
    peak = float(db.max())
    v = db > max(peak - 40.0, -60.0)
    idx = np.flatnonzero(v)
    if peak < SILENT_DB or not len(idx):
        out.update(voiced=0.0, cps=None, onset=0.0, offset=round(n * FRAME, 2), gap=0.0, peak_db=round(peak, 1))
        out["flags"].append("silent")
        return out
    onset, offset = idx[0] * FRAME, (idx[-1] + 1) * FRAME
    inner = v[idx[0]: idx[-1] + 1]
    longest = cur = 0
    for b in inner:
        cur = 0 if b else cur + 1
        longest = max(longest, cur)
    voiced = float(v.sum() * FRAME)
    out.update(voiced=round(voiced, 2), onset=round(onset, 2), offset=round(offset, 2),
               gap=round(longest * FRAME, 2), peak_db=round(peak, 1),
               cps=round(out["chars"] / voiced, 2) if voiced > 0 and out["chars"] else None)
    if longest * FRAME >= LONG_GAP:
        out["flags"].append("gap")
    if float(db[-3:].max()) - peak > CUT_DB:
        out["flags"].append("cut")
    if float(np.mean(np.abs(x) >= 0.999)) > CLIP_SHARE:
        out["flags"].append("clip")
    return out


def reference_rate(records: Iterable[Optional[dict]]) -> Optional[float]:
    """Median speaking rate of the episode's tag-free sentences."""
    rates = [r["cps"] for r in records
             if r and r.get("cps") and not r.get("tagged") and r.get("chars", 0) >= MIN_RATE_CHARS]
    return statistics.median(rates) if len(rates) >= MIN_REFERENCE else None


def judge(rec: Optional[dict], ref_cps: Optional[float], speed: float = 1.0) -> Optional[dict]:
    """-> {"verdict": "ok"|"warn", "flags": [...], "notes": [...]} or None (not analysed)."""
    if not rec:
        return None
    flags = list(rec.get("flags") or [])
    cps = rec.get("cps")
    if cps and not rec.get("tagged") and rec.get("chars", 0) >= MIN_RATE_CHARS:
        rate = cps / max(0.5, float(speed or 1.0))
        if ref_cps:
            rel = rate / ref_cps
            slow, fast = rel < RATE_SLOW, rel > RATE_FAST
        else:
            slow, fast = rate < FALLBACK_CPS[0], rate > FALLBACK_CPS[1]
        if slow:
            flags.append("slow")
        elif fast:
            flags.append("fast")
    return {"verdict": "warn" if flags else "ok", "flags": flags, "notes": [MESSAGES[f] for f in flags]}


def judge_all(records: List[Optional[dict]], speeds: List[float]) -> List[Optional[dict]]:
    ref = reference_rate(records)
    return [judge(r, ref, s) for r, s in zip(records, speeds)]
