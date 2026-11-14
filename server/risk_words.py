"""Words worth a listen after rendering, and what the user taught the app (ข้อ 2, 5, 6).

A sentence is "risky" when its model text holds a word a Thai TTS often gets
wrong:

  * a word outside the Thai lexicons (word_check: names, loanwords, typos);
  * an uncommon word with ฤ / ฦ (read ริ, รึ or เรอ depending on the word;
    common ones such as อังกฤษ, ฤดู are skipped);
  * a word the user marked as misread (✗) before, in any episode, even after
    giving it a reading, until the new reading has been confirmed.

A word stops being flagged once the user confirmed it (✓) in CONFIRM_EPISODES
different episodes, so the list gets shorter the more the app is used.

The review store (data/word_review.json):
    {"word": {"ok": [project ids], "bad": count, "updated": time}}
"""

from __future__ import annotations

import re
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Set

CONFIRM_EPISODES = 2
_TAG = re.compile(r"\[[^\[\]\n]{1,80}\]")
_RU = re.compile(r"[ก-๎]*[ฤฦ][ก-๎]*")

_lock = threading.RLock()
_file: Optional[Path] = None
_store: Dict[str, dict] = {}
_known: Optional[Set[str]] = None


def init(data_dir: Path) -> None:
    global _file
    _file = Path(data_dir) / "word_review.json"
    _load()
    risky_words.cache_clear()


def _load() -> None:
    import json

    global _store
    with _lock:
        try:
            _store = json.loads(_file.read_text(encoding="utf-8")) if _file and _file.exists() else {}
        except Exception:
            _store = {}


def _save() -> None:
    import json

    if not _file:
        return
    tmp = _file.with_suffix(".tmp")
    tmp.write_text(json.dumps(_store, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(_file)


def store() -> Dict[str, dict]:
    with _lock:
        return {k: dict(v) for k, v in _store.items()}


def _lexicon() -> Set[str]:
    global _known
    if _known is None:
        try:
            import word_check

            ok, _ = word_check.availability()
            _known = word_check._known() if ok else None
        except Exception:
            _known = None
        if _known is None:  # pythaitts missing: PyThaiNLP's word list alone
            from pythainlp.corpus import thai_words

            _known = set(thai_words())
    return _known


def _unknown_words(text: str) -> List[str]:
    try:
        import word_check

        return [_trim(w) for w, _ in word_check.find_runs(text, _lexicon())]
    except Exception:
        return []


# word_check glues short known neighbours (2 letters or less) to an unknown
# name: ตวลสเลง + ก็, ตวลสเลง + พบ. A particle on a word would make an odd
# dictionary key, so known short pieces at either edge are cut off again.
def _trim(word: str) -> str:
    from pythainlp.tokenize import word_tokenize

    known = _lexicon()
    toks = [t for t in word_tokenize(word, engine="newmm") if t.strip()]
    while len(toks) > 1 and toks[-1] in _PARTICLES and len("".join(toks[:-1])) >= 3:
        toks.pop()
    word = "".join(toks) or word
    # newmm may keep the unknown part and the next word as one token (ตวลสเลงพบ)
    for n in (4, 3, 2):
        tail, rest = word[-n:], word[:-n]
        if (len(rest) >= 3 and tail in known and _freq(tail) >= COMMON_TAIL
                and tail[0] not in _NOT_FIRST and rest[-1] not in _NOT_LAST):
            return rest
    return word


_PARTICLES = {"ก็", "จะ", "ได้", "ที่", "นะ", "ไป", "มา", "ว่า", "แล้ว", "และ", "กับ", "ของ", "ให้", "ครับ", "ค่ะ",
              "คะ", "จ้ะ", "เลย", "ด้วย", "อีก", "ยัง", "คือ", "เป็น", "อยู่"}
COMMON_TAIL = 5000  # TNC count of a word that is surely not the end of a name
_NOT_FIRST = set("ะัาำิีึืุู็่้๊๋์ๆ")  # can't start a word
_NOT_LAST = set("เแโใไ")  # can't end a word


RU_COMMON = 200  # TNC count: อังกฤษ 9048, ฤดู 2560 are read right; ฤๅษี 69, อมฤต 35 are not safe
_freqs: Optional[Dict[str, int]] = None


def _freq(word: str) -> int:
    global _freqs
    if _freqs is None:
        try:
            from pythainlp.corpus import tnc

            _freqs = dict(tnc.word_freqs())
        except Exception:
            _freqs = {}
    return int(_freqs.get(word) or 0)


_ru_common: List[str] = []


def _common_ru(word: str) -> bool:
    """A common ฤ word, or one built on it (ฤดู -> ฤดูหนาว, อังกฤษ -> ภาษาอังกฤษ)."""
    if not _ru_common:
        _freq("")
        _ru_common.extend(sorted((w for w, c in (_freqs or {}).items() if ("ฤ" in w or "ฦ" in w) and c >= RU_COMMON),
                                 key=len, reverse=True) or [""])
    if _freq(word) >= RU_COMMON:
        return True
    rest = word
    for c in _ru_common:
        if c and c in rest:
            rest = rest.replace(c, " ")
    return "ฤ" not in rest and "ฦ" not in rest


def confirmed(word: str) -> bool:
    with _lock:
        r = _store.get(word)
        return bool(r) and len(r.get("ok") or []) >= CONFIRM_EPISODES


@lru_cache(maxsize=20000)
def risky_words(tts_text: str, text: str = "", _version: int = 0, readings: frozenset = frozenset()) -> tuple:
    """((word, reason), ...) for one sentence. reason: unknown | ru | learned.
    readings: the dictionary's readings, which are not flagged themselves."""
    model = _TAG.sub(" ", tts_text or "")
    seen, out = set(), []

    def add(w, why):
        if why != "learned" and any(w in r for r in readings):
            return
        if w and w not in seen and not confirmed(w):
            seen.add(w)
            out.append((w, why))

    for w in _unknown_words(model):
        add(w, "unknown")
    if _RU.search(model):
        from pythainlp.tokenize import word_tokenize

        for w in word_tokenize(model, engine="newmm"):
            w = w.strip()
            if ("ฤ" in w or "ฦ" in w) and not _common_ru(w):
                add(w, "ru")
    with _lock:
        learned = [w for w, r in _store.items() if r.get("bad")]
    shown = _TAG.sub(" ", text or "")
    for w in learned:
        if w in shown or w in model:
            add(w, "learned")
    return tuple(out)


_version = [0]


_readings: List = [None, frozenset()]  # (dictionary file mtime, readings)


def _dictionary_readings() -> frozenset:
    import json

    f = _file.parent / "dictionary.json" if _file else None
    try:
        m = f.stat().st_mtime if f and f.exists() else None
    except OSError:
        m = None
    if m != _readings[0]:
        try:
            d = json.loads(f.read_text(encoding="utf-8")) if m is not None else {}
        except Exception:
            d = {}
        _readings[:] = [m, frozenset(re.sub(r"[\s\-·.]", "", str(v)) for v in d.values() if v)]
    return _readings[1]


def sentence_risks(seg: dict) -> List[dict]:
    return [{"word": w, "reason": r} for w, r in
            risky_words(seg.get("tts_text") or "", seg.get("text") or "", _version[0], _dictionary_readings())]


def mark(word: str, project_id: str, ok: bool) -> dict:
    word = word.strip()
    with _lock:
        r = _store.setdefault(word, {"ok": [], "bad": 0})
        if ok:
            if project_id not in r["ok"]:
                r["ok"].append(project_id)
        else:
            r["bad"] = int(r.get("bad") or 0) + 1
            r["ok"] = []  # a confirmation before the misreading no longer counts
        r["updated"] = round(time.time())
        _save()
        _version[0] += 1
        return dict(r)


def ok_here(word: str, project_id: str) -> bool:
    with _lock:
        return project_id in ((_store.get(word) or {}).get("ok") or [])


def forget(word: str) -> None:
    with _lock:
        if _store.pop(word, None) is not None:
            _save()
            _version[0] += 1


REASON_LABEL = {"unknown": "ไม่มีในคลังคำ", "ru": "มี ฤ", "learned": "เคยอ่านผิด"}
