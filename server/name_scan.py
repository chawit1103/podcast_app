"""Find proper names in a script with OpenThai 2.0 NLP Core Lite (NER).

word_check reports Thai letter runs outside the lexicons, so a foreign name
comes out as the fragment the tokenizer could not place (พโล for
ถนนพโลรังฤทธิ์, ตี้ for ด่านบ้องตี้), and a name built from ordinary words
(ทะเลชุบศร, พระที่นั่งสุทธาสวรรย์) is not reported at all. The NER model
reads the sentence and returns the whole name with its type, so the word
check can show the full name and the names it used to miss.

Optional: needs iapp-ai[nlp] (setup_names.command; ONNX Runtime on CPU, the
31 MB model ships inside the pip package, no download at run time). Without
it the word check works as before.

The model is CC BY-SA 4.0 (OpenThai / iApp); credit is in README.md.

Measured on real episodes (2026-12-03): about 0.6 s per 100 sentences.
Known limit: a name's edge can be one word too long
(สมเด็จพระนารายณ์มหาราชประชวร), so the name is editable in the page before
it goes to the dictionary.
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Set

LABELS = {"PERSON": "บุคคล", "LOCATION": "สถานที่", "ORGANIZATION": "องค์กร", "FACILITY": "สิ่งก่อสร้าง"}
INSTALL_HINT = ("ยังไม่ได้ติดตั้งตัวสแกนชื่อเฉพาะ (OpenThai NLP Core) "
                "ดับเบิลคลิก setup_names.command ในโฟลเดอร์ podcast_app แล้วเปิดแอปใหม่")
MIN_LEN = 3
CONTEXT = 18  # characters shown on each side (same as word_check)
PLAIN_MAX_WORDS = 2  # a name of this many ordinary words or fewer is not listed (รัฐบาลไทย, สนามบินอุบล)

_TAG = re.compile(r"\[[^\[\]\n]{1,80}\]")
_THAI = re.compile(r"[ก-๎]")
_EDGE = " \t\r\n\"'“”‘’()«».,!?…"
_lock = threading.Lock()
_lexicon: Optional[Set[str]] = None


def availability():
    try:
        from iapp_ai.nlp import core  # noqa: F401
    except Exception:
        return False, INSTALL_HINT
    return True, ""


def _known() -> Set[str]:
    """Words a Thai reader/model has probably seen (word_check's lexicon when
    pythaitts is installed, PyThaiNLP's word list otherwise)."""
    global _lexicon
    if _lexicon is None:
        try:
            import word_check

            if word_check.availability()[0]:
                _lexicon = word_check._known()
        except Exception:
            _lexicon = None
        if _lexicon is None:
            from pythainlp.corpus import thai_words

            _lexicon = set(thai_words())
    return _lexicon


def entities(text: str) -> List[tuple]:
    """(name, label, start) for each person / place / organisation / facility."""
    from iapp_ai.nlp import core

    with _lock:  # one ONNX session; requests arrive on several threads
        found = core.ner(text)
    out = []
    for e in found:
        if e.label not in LABELS:
            continue
        raw = e.text
        name = raw.strip(_EDGE)
        if len(name) < MIN_LEN or not _THAI.search(name):
            continue
        out.append((name, e.label, e.start + raw.index(name)))
    return out


def _words(name: str) -> List[str]:
    from pythainlp.tokenize import word_tokenize

    return [w for w in word_tokenize(name, engine="newmm") if w.strip()]


def unknown_parts(name: str, known: Set[str]) -> List[str]:
    """The pieces of the name that are outside the lexicons."""
    try:
        import word_check

        return [w for w, _ in word_check.find_runs(name, known)]
    except Exception:
        return [w for w in _words(name) if _THAI.search(w) and w not in known]


def key_span(name: str, parts: List[str]) -> tuple:
    """(start, end) of the piece of a spaced name to use as the dictionary key:
    the space-separated words that hold the unknown pieces (กง บุนเธือน ->
    บุนเธือน, คุณยายไหล ศิริโสตร์ -> ศิริโสตร์). A reading for the surname
    then also covers the places where it stands alone."""
    pieces = [(m.start(), m.end()) for m in re.finditer(r"\S+", name)]
    hit = [(a, b) for a, b in pieces if any(p in name[a:b] for p in parts)]
    if len(pieces) < 2 or not hit:
        return 0, len(name)
    return hit[0][0], hit[-1][1]


def scan(segments: Iterable[dict], dictionary: Optional[Dict[str, str]] = None, limit: int = 200) -> List[dict]:
    """segments: dicts with "id" and "text". Returns names worth a look, in
    the same shape as word_check.check() plus kind="name", label, label_th,
    name (the whole name when "word" is only a piece of it), unknown (holds a
    piece outside the lexicons) and parts (those pieces).

    Left out: names that are a dictionary key or part of one, names that are
    one lexicon word (ญี่ปุ่น, กาญจนบุรี), and short names made only of
    ordinary words.
    """
    known = _known()
    covered = [w for kv in (dictionary or {}).items() for w in kv if w]
    found: "OrderedDict[str, dict]" = OrderedDict()
    seen: Dict[str, Optional[tuple]] = {}  # name -> (key start, key end, parts), None = not listed
    for n, seg in enumerate(segments, start=1):
        text = _TAG.sub(" ", seg.get("text") or "")
        if not _THAI.search(text):
            continue
        for name, label, start in entities(text):
            if name not in seen:
                parts = [] if name in known else unknown_parts(name, known)
                a, b = key_span(name, parts)
                word = name[a:b]
                listed = not (len(word) < MIN_LEN or word in known or any(word in c for c in covered)
                              or (not parts and len(_words(word)) <= PLAIN_MAX_WORDS))
                seen[name] = (a, b, parts) if listed else None
            if seen[name] is None:
                continue
            a, b, parts = seen[name]
            word, start = name[a:b], start + a
            item = found.get(word)
            if item is None:
                lo, hi = max(0, start - CONTEXT), start + len(word) + CONTEXT
                item = found[word] = {
                    "word": word, "kind": "name", "label": label, "label_th": LABELS[label],
                    "name": name, "unknown": bool(parts), "parts": [p for p in parts if p in word],
                    "count": 0, "first": n, "segment_id": seg.get("id"),
                    "before": ("…" if lo else "") + text[lo:start],
                    "after": text[start + len(word):hi] + ("…" if hi < len(text) else ""),
                    "segments": [], "syllables": "", "roman": "",
                }
            item["count"] += 1
            if n not in item["segments"]:
                item["segments"].append(n)
    # names with a piece outside the lexicons first: those are the likely misreadings
    return sorted(found.values(), key=lambda x: (not x["unknown"], -x["count"], x["first"]))[:limit]


def merge(words: List[dict], names: List[dict]) -> List[dict]:
    """One list for the page: names holding an unknown piece, then the unknown
    words that are not part of a listed name, then the other names."""
    in_names = [n["word"] for n in names]
    rest = [w for w in words if not any(w["word"] in name for name in in_names)]
    for w in rest:
        w.setdefault("kind", "word")
    return [n for n in names if n["unknown"]] + rest + [n for n in names if not n["unknown"]]
