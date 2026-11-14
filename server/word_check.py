"""Find words in a script that a Thai TTS is likely to misread.

Uses PyThaiTTS's FastThaiG2P lexicon (Thai word -> IPA) together with
PyThaiNLP's word list as "words a Thai reader/model has probably seen". A run
of Thai letters that is in neither is reported, because the reading then has
to be guessed from spelling rules: foreign names (ตวลสเลง, บุนเธือน), rare
loanwords, and misspellings (ปาฏิหารย์ for ปาฏิหาริย์). These are exactly the
places where OmniVoice tends to stumble, so they are worth listening to (or
adding to the pronunciation dictionary) before rendering.

For each word the rule-based reader (tltk, bundled in pythaitts) shows how it
would split the syllables and a romanisation, so a wrong guess such as
มอนแทกิว -> มอ|นแท|กิว is visible at a glance.

This is a heuristic: it flags words to check, it does not know what OmniVoice
will actually say.
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Set

_THAI_WORD = re.compile(r"^[ก-ฺเ-๎]+$")  # Thai letters, no digits/ๆ/ฯ
_TAG = re.compile(r"\[[^\[\]\n]{1,80}\]")
MIN_LEN = 2
CONTEXT = 18  # characters shown on each side

_lock = threading.Lock()
_lexicon: Optional[Set[str]] = None


def availability():
    try:
        from pythaitts.pretrained.fastthaig2p import _th2ipa  # noqa: F401
        from pythaitts.pretrained.fastthaig2p.g2p import G2P  # noqa: F401
    except Exception:
        from draft_tts import INSTALL_HINT

        return False, INSTALL_HINT
    return True, ""


def _known() -> Set[str]:
    global _lexicon
    with _lock:
        if _lexicon is None:
            import json

            from pythainlp.corpus import thai_words
            from pythaitts.pretrained.fastthaig2p.g2p import DEFAULT_IPA_PATH

            ipa = json.loads(DEFAULT_IPA_PATH.read_text(encoding="utf-8"))
            _lexicon = set(ipa) | set(thai_words())
        return _lexicon


def _tokens(text: str) -> List[str]:
    from pythainlp.tokenize import word_tokenize

    return word_tokenize(text, engine="newmm", keep_whitespace=True)


def find_runs(text: str, known: Set[str]) -> List[tuple]:
    """(word, start) for each unknown Thai word, merged with stray short pieces
    around it (newmm cuts unknown names into fragments: บุ + นเธือน)."""
    toks = _tokens(text)
    starts, pos = [], 0
    for t in toks:
        starts.append(pos)
        pos += len(t)

    def thai(i):
        return 0 <= i < len(toks) and bool(_THAI_WORD.match(toks[i]))

    def loose(i):  # part of the same unknown word?
        return thai(i) and (toks[i] not in known or len(toks[i]) <= 2)

    out, i = [], 0
    while i < len(toks):
        if thai(i) and toks[i] not in known:
            j, k = i, i + 1
            while loose(j - 1):
                j -= 1
            while loose(k):
                k += 1
            word = "".join(toks[j:k])
            if len(word) >= MIN_LEN and word not in known:
                out.append((word, starts[j]))
            i = k
        else:
            i += 1
    return out


def guess_reading(word: str) -> Dict[str, str]:
    """How the spelling rules would read the word: syllables + romanisation."""
    from pythaitts.pretrained.fastthaig2p import _th2ipa

    syllables, roman = "", ""
    try:
        raw = _th2ipa.g2p(word)
        syllables = " · ".join(p for p in raw.split("<tr/>")[0].split("|") if p)
    except Exception:
        pass
    try:
        roman = _th2ipa.th2roman(word).replace("<s/>", "").strip()
    except Exception:
        pass
    return {"syllables": syllables, "roman": roman}


def check(segments: Iterable[dict], dictionary: Optional[Dict[str, str]] = None, limit: int = 200) -> List[dict]:
    """segments: dicts with "id", "text" and "tts_text" (the text the model reads).

    Returns the unknown words, most frequent first, each with how often it
    appears, where it first appears, and the rule-based reading guess.
    """
    known = _known()
    # words the user already gave a reading for (the model text holds the
    # reading, so skip anything that is part of a key or a reading)
    covered = [w for kv in (dictionary or {}).items() for w in kv if w]
    found: "OrderedDict[str, dict]" = OrderedDict()
    for n, seg in enumerate(segments, start=1):
        text = _TAG.sub(" ", seg.get("tts_text") or seg.get("text") or "")
        for word, start in find_runs(text, known):
            if any(word in c for c in covered):
                continue
            item = found.get(word)
            if item is None:
                a, b = max(0, start - CONTEXT), start + len(word) + CONTEXT
                item = found[word] = {
                    "word": word, "count": 0, "first": n, "segment_id": seg.get("id"),
                    "before": ("…" if a else "") + text[a:start],
                    "after": text[start + len(word):b] + ("…" if b < len(text) else ""),
                    "segments": [],
                }
            item["count"] += 1
            if n not in item["segments"]:
                item["segments"].append(n)
    items = sorted(found.values(), key=lambda x: (-x["count"], x["first"]))[:limit]
    for it in items:
        it.update(guess_reading(it["word"]))
    return items
