"""Thai text utilities for long-form TTS.

- split_script(): turn a long script into short segments (~10-15 s of speech)
  that never cut through a Thai word.
- normalize_for_tts(): turn numbers, abbreviations, ๆ etc. into words the model
  can read, and apply the user's pronunciation dictionary.

The display text a user edits is kept separate from the text sent to the model,
so the user always sees their own wording.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

try:  # pythainlp gives proper word boundaries; fall back to characters
    from pythainlp.tokenize import word_tokenize as _thai_word_tokenize
    from pythainlp.util import num_to_thaiword as _num_to_thaiword
except Exception:  # pragma: no cover
    _thai_word_tokenize = None
    _num_to_thaiword = None


THAI_CHAR = re.compile(r"[฀-๿]")
THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
SENTENCE_END = set(".!?…")
# Short Thai abbreviation shaped like ดร. / น. / ม.ค. / พ.ศ.
THAI_ABBREV = re.compile(r"^(?:[ก-ฮ]{1,3}\.|(?:[ก-ฮ][ิ-ู]?\.){2,})$")

# Average Thai speaking rate used only for rough duration estimates in the UI.
CHARS_PER_SECOND = 13.0

DEFAULT_DICTIONARY: Dict[str, str] = {
    "ฯลฯ": "และอื่นๆ",
    "ฯพณฯ": "พะนะท่าน",
    "กรุงเทพฯ": "กรุงเทพ",
    "พ.ศ.": "พุทธศักราช",
    "ค.ศ.": "คริสต์ศักราช",
    "ดร.": "ดอกเตอร์",
    "ศ.": "ศาสตราจารย์",
    "รศ.": "รองศาสตราจารย์",
    "ผศ.": "ผู้ช่วยศาสตราจารย์",
    "นพ.": "นายแพทย์",
    "พญ.": "แพทย์หญิง",
    "กทม.": "กรุงเทพมหานคร",
    "ม.ค.": "มกราคม",
    "ก.พ.": "กุมภาพันธ์",
    "มี.ค.": "มีนาคม",
    "เม.ย.": "เมษายน",
    "พ.ค.": "พฤษภาคม",
    "มิ.ย.": "มิถุนายน",
    "ก.ค.": "กรกฎาคม",
    "ส.ค.": "สิงหาคม",
    "ก.ย.": "กันยายน",
    "ต.ค.": "ตุลาคม",
    "พ.ย.": "พฤศจิกายน",
    "ธ.ค.": "ธันวาคม",
    "%": " เปอร์เซ็นต์",
    "฿": " บาท",
    "&": " และ ",
}


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def _num_words(digits: str) -> str:
    digits = digits.lstrip("0") or "0"
    if _num_to_thaiword is None:
        return digits
    try:
        return _num_to_thaiword(int(digits))
    except Exception:
        return digits


_DIGIT_NAMES = "ศูนย์ หนึ่ง สอง สาม สี่ ห้า หก เจ็ด แปด เก้า".split()


def _read_digits(digits: str) -> str:
    return "".join(_DIGIT_NAMES[int(d)] for d in digits)


def _number_to_words(match: re.Match) -> str:
    raw = match.group(0).replace(",", "")
    if "." in raw:
        whole, frac = raw.split(".", 1)
        return _num_words(whole) + "จุด" + _read_digits(frac)
    # Phone numbers / codes with a leading zero are read digit by digit.
    if len(raw) >= 3 and raw.startswith("0"):
        return _read_digits(raw)
    return _num_words(raw)


_TIME_RE = re.compile(r"(\d{1,2})[.:](\d{2})\s*(น\.|นาฬิกา)")
_RANGE_RE = re.compile(r"(\d[\d,]*)\s*-\s*(\d[\d,]*)")
_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


_YAMOK_SPLIT = re.compile(r"(\s*ๆ)")
_LAST_RUN = re.compile(r"[^\sๆ]+$")
_YAMOK_MAX_WORD = 8  # longer "words" before ๆ are compounds: repeat only their last part


def _split_without(word: str) -> List[str]:
    """Cut a long dictionary compound (e.g. คนเก่าคนแก่) into smaller words."""
    try:
        from pythainlp.corpus import thai_words
        from pythainlp.util import Trie
    except ImportError:  # pragma: no cover
        return [word]
    trie = _TRIE_CACHE.get(("yamok", word))
    if trie is None:
        trie = _TRIE_CACHE[("yamok", word)] = Trie([w for w in thai_words() if w != word])
    return [w for w in _thai_word_tokenize(word, engine="newmm", custom_dict=trie) if w.strip()] or [word]


def _word_before_yamok(run: str) -> str:
    if _thai_word_tokenize is None:
        return run
    words = [w for w in _thai_word_tokenize(run, engine="newmm") if w.strip()]
    word = words[-1] if words else run
    for _ in range(3):
        if len(word) <= _YAMOK_MAX_WORD:
            break
        parts = _split_without(word)
        if len(parts) < 2:
            break
        word = parts[-1]
    return word


def _expand_mai_yamok(text: str) -> str:
    """ดีๆ -> ดีดี: repeat only the word right before each ๆ.

    The text before ๆ is cut into words without the ๆ, so dictionary
    phrases that contain ๆ ("ไปๆ มาๆ", "นานๆ ครั้ง", "กลางวันแสกๆ") are never
    repeated as a whole: ไปๆ มาๆ -> ไปไป มามา, นานๆ ครั้ง -> นานนาน ครั้ง.
    """
    if "ๆ" not in text:
        return text
    out, boundary = "", 0  # boundary: end of the last expansion (never re-cut it)
    for piece in _YAMOK_SPLIT.split(text):
        if piece.strip() != "ๆ":
            out += piece
            continue
        m = _LAST_RUN.search(out[boundary:])
        if m:  # ๆ with nothing before it is dropped
            out += _word_before_yamok(m.group(0))
        boundary = len(out)
    return out


# ---------------------------------------------------------------------------
# Tags
# ---------------------------------------------------------------------------
#
#   inline sound   [หัวเราะ] [ถอนหายใจ] ... or OmniVoice's own [laughter] ...
#                  -> passed to the model inside the sentence
#   mood           [ตื่นเต้น] [จริงจัง] ... -> switch reference clip until the
#                  end of the paragraph (or the next mood tag / [ปกติ])
#   speed          [ช้า] [เร็ว] ...      -> speed for the rest of the paragraph
#   pause          [หยุด] [หยุด 2]       -> extra silence at that point
#   reset          [ปกติ]                -> back to the default mood and speed
#   voice          [เสียง V05]           -> read with another voice from the
#                  library until the end of the paragraph (or the next voice
#                  tag); the mood goes back to that voice's main clip
#                  [เสียงหลัก]           -> back to the episode's voice

NONVERBAL_TAGS = {
    "laughter", "sigh", "confirmation-en", "question-en", "question-ah", "question-oh",
    "question-ei", "question-yi", "surprise-ah", "surprise-oh", "surprise-wa",
    "surprise-yo", "dissatisfaction-hnn",
}
# Thai names for OmniVoice's sounds. Edit freely after testing which sound good.
NONVERBAL_ALIASES: Dict[str, str] = {
    "หัวเราะ": "laughter",
    "ถอนหายใจ": "sigh",
    "อืม": "confirmation-en",
    "อ๋อ": "confirmation-en",
    "หืม": "question-en",
    "เอ๊ะ": "question-ei",
    "สงสัย": "question-ei",
    "อ๊ะ": "surprise-ah",
    "ตกใจ": "surprise-oh",
    "โอ้": "surprise-oh",
    "ว้าว": "surprise-wa",
    "ไม่พอใจ": "dissatisfaction-hnn",
    "ฮึ่ม": "dissatisfaction-hnn",
}
SPEED_TAGS: Dict[str, float] = {"ช้ามาก": 0.78, "ช้า": 0.88, "เร็ว": 1.12, "เร็วมาก": 1.25}
RESET_TAGS = {"ปกติ"}
VOICE_RESET_TAGS = {"เสียงหลัก", "เสียง หลัก", "เสียงผู้เล่า", "เสียง ผู้เล่า"}
_VOICE_TAG = re.compile(r"^เสียง\s*[:：]?\s+(\S.*)$|^เสียง\s*[:：]\s*(\S.*)$")
SUGGESTED_MOODS = ["ผ่อนคลาย", "ตื่นเต้น", "จริงจัง", "อบอุ่น", "กระซิบ", "เศร้า", "ลึกลับ", "สนุก"]

TAG_RE = re.compile(r"\[([^\[\]\n]{1,40})\]")
_PAUSE_TAG = re.compile(r"^(?:หยุด|เว้นจังหวะ|เว้น|เงียบ|pause)\s*([\d.]+)?\s*(?:วินาที|วิ|s)?$")
_MOOD_NAME = re.compile(r"^[\u0E00-\u0E7Fa-zA-Z]+(?: [\u0E00-\u0E7Fa-zA-Z]+)?$")  # one or two words
_CMU = re.compile(r"^[A-Z][A-Z0-9 ]*$")  # English pronunciation, e.g. [B EY1 S]


def classify_tag(content: str):
    """Return (kind, value) for the text inside [ ]."""
    c = content.strip()
    low = c.lower()
    if low in NONVERBAL_TAGS:
        return "sound", low
    if c in NONVERBAL_ALIASES:
        return "sound", NONVERBAL_ALIASES[c]
    if c in SPEED_TAGS:
        return "speed", SPEED_TAGS[c]
    if c in RESET_TAGS:
        return "reset", None
    if c in VOICE_RESET_TAGS:
        return "voice", ""
    v = _VOICE_TAG.match(c)
    if v and not any(w in c for w in ("เงียบ", "เว้น", "หยุด")):
        return "voice", (v.group(1) or v.group(2)).strip()
    m = _PAUSE_TAG.match(c)
    if m:
        try:
            return "pause", min(float(m.group(1) or 1.0), 10.0)
        except ValueError:
            return "pause", 1.0
    if _CMU.match(c):
        return "raw", c  # passed to the model as is
    silence = any(w in c for w in ("เงียบ", "เว้น", "หยุด"))
    if _MOOD_NAME.match(c) and len(c) <= 20 and not silence:
        return "mood", c
    # A stage direction the app can't act on, e.g. [เสียงเงียบ ลมหายใจ แล้วพูดช้าๆ].
    # Never sent to the model (it would be read aloud). One that asks for
    # silence becomes a pause.
    if silence:
        return "pause", 1.0
    return "ignore", c


def _protect_tags(text: str):
    """Split into [(is_tag, piece)], converting Thai sound names to model tags.

    Mood/speed/pause tags left inside a sentence are dropped here (they are
    handled by the splitter).
    """
    out = []
    last = 0
    for m in TAG_RE.finditer(text):
        if m.start() > last:
            out.append((False, text[last:m.start()]))
        kind, val = classify_tag(m.group(1))
        if kind == "sound":
            out.append((True, f"[{val}]"))
        elif kind == "raw":
            out.append((True, m.group(0)))
        last = m.end()
    if last < len(text):
        out.append((False, text[last:]))
    return out


def ignored_tags(text: str) -> List[str]:
    """Tags in a sentence that the app skips (shown as a warning)."""
    return [m.group(0) for m in TAG_RE.finditer(text) if classify_tag(m.group(1))[0] == "ignore"]


def normalize_for_tts(text: str, dictionary: Optional[Dict[str, str]] = None) -> str:
    """Return the text the model should read (tags kept, everything else spelled out)."""
    pieces = []
    for is_tag, piece in _protect_tags(text):
        pieces.append(f" {piece} " if is_tag else _normalize_plain(piece, dictionary))
    return re.sub(r"\s+", " ", "".join(pieces)).strip()


# Thai consonants, vowels and tone marks only (no ฯ, ๆ, digits, dots)
_WORD_KEY = re.compile(r"[\u0E01-\u0E2E\u0E30-\u0E3A\u0E40-\u0E45\u0E47-\u0E4E]+")
_TRIE_CACHE: dict = {}


def _replace_words(s: str, word_keys: Dict[str, str]) -> str:
    if _thai_word_tokenize is None:  # no tokenizer: fall back to plain replace
        for k in sorted(word_keys, key=len, reverse=True):
            s = s.replace(k, word_keys[k])
        return s
    cache_key = frozenset(word_keys)
    trie = _TRIE_CACHE.get(cache_key)
    if trie is None:
        from pythainlp.corpus import thai_words
        from pythainlp.util import dict_trie

        trie = dict_trie(set(thai_words()) | set(word_keys))
        _TRIE_CACHE.clear()
        _TRIE_CACHE[cache_key] = trie
    tokens = _thai_word_tokenize(s, custom_dict=trie, engine="newmm", keep_whitespace=True)
    return "".join(word_keys.get(t, t) for t in tokens)


def _normalize_plain(text: str, dictionary: Optional[Dict[str, str]] = None) -> str:
    entries = dict(DEFAULT_DICTIONARY)
    if dictionary:
        entries.update({k: v for k, v in dictionary.items() if k})
    s = text.translate(THAI_DIGITS)

    # 1. user + default dictionary.
    #    Plain Thai words are replaced only as whole words ("เขา" but not the
    #    "เขา" inside "ภูเขา"); keys with dots/symbols (พ.ศ. ฯลฯ %) anywhere.
    word_keys = {k: v for k, v in entries.items() if _WORD_KEY.fullmatch(k)}
    for key in sorted((k for k in entries if k not in word_keys), key=len, reverse=True):
        if key in s:
            s = s.replace(key, entries[key])
    if word_keys and any(k in s for k in word_keys):
        s = _replace_words(s, word_keys)

    # 2. times, ranges, numbers
    s = _TIME_RE.sub(
        lambda m: f"{_num_words(m.group(1))}นาฬิกา"
        + ("" if int(m.group(2)) == 0 else f"{_num_words(m.group(2))}นาที"),
        s,
    )
    s = _RANGE_RE.sub(lambda m: f"{m.group(1)} ถึง {m.group(2)}", s)
    s = _NUMBER_RE.sub(_number_to_words, s)

    # 3. ไม้ยมก and leftover symbols
    s = _expand_mai_yamok(s)
    s = s.replace("ฯ", "")
    s = re.sub(r"[*_#`~|<>\[\]{}\"“”]", " ", s)
    lead = " " if text[:1].isspace() else ""
    trail = " " if text[-1:].isspace() else ""
    return lead + re.sub(r"\s+", " ", s).strip() + trail


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------


@dataclass
class Segment:
    text: str
    pause: str  # "clause" | "sentence" | "paragraph" | "section"
    section: int
    paragraph: int
    mood: Optional[str] = None  # None = the project's default mood
    speed: float = 1.0  # multiplier on top of the project speed
    extra_pause: float = 0.0  # seconds added after this segment ([หยุด])
    section_title: str = ""  # from a "# heading" line
    voice: Optional[str] = None  # voice name from a [เสียง ...] tag; None = the project's voice


# Boundary strength after a unit: where is it natural to stop and breathe?
END_OF_SENTENCE = 3  # line break, . ! ?
PAUSE_POINT = 2      # "...", before a conjunction, after a closing particle
PHRASE = 1           # any other Thai space
NONE = 0             # inside a word (forced split of a very long run)

CONJUNCTIONS = (
    "แต่", "และ", "ซึ่ง", "เพราะ", "จึง", "ดังนั้น", "ทำให้", "หรือ", "ส่วน", "โดย", "ก่อนที่", "หลังจาก",
    "เมื่อ", "ถ้า", "หาก", "ทั้งที่", "นอกจาก", "ขณะที่", "จนกระทั่ง", "แล้วก็", "แม้ว่า", "เพื่อ", "ทว่า",
)
PARTICLES = ("ครับ", "ค่ะ", "คะ", "นะ", "จ้ะ", "จ้า", "เลย", "แล้ว", "ด้วย", "กัน", "ล่ะ", "หรอก", "เถอะ")
ELLIPSIS = ("...", "…")


@dataclass
class _Unit:
    text: str
    strength: int  # boundary strength after this unit


_DOTTED_KEYS = sorted((k for k in DEFAULT_DICTIONARY if k.endswith(".")), key=len, reverse=True)


def _is_abbrev_end(chunk: str) -> bool:
    if any(chunk.endswith(k) for k in _DOTTED_KEYS):
        return True
    last = chunk.split()[-1] if chunk.split() else chunk
    return bool(THAI_ABBREV.match(last))


def _split_sentences(paragraph: str) -> List[_Unit]:
    """Split at line breaks and at . ! ? followed by whitespace.

    "..." / "…" is a dramatic pause inside a sentence, not an end.
    Thai abbreviations (พ.ศ. ดร.) never end a sentence.
    """
    units: List[_Unit] = []
    for line in paragraph.split("\n"):
        line = line.strip()
        if not line:
            continue
        buf = ""
        i, n = 0, len(line)
        while i < n:
            ch = line[i]
            buf += ch
            if ch in SENTENCE_END:
                run_start = len(buf) - 1
                while i + 1 < n and (line[i + 1] in SENTENCE_END or line[i + 1] in "\"'”’)"):
                    i += 1
                    buf += line[i]
                marks = buf[run_start:]
                at_end = i + 1 >= n or line[i + 1].isspace()
                if at_end and not any(e in marks for e in ELLIPSIS) and not (ch == "." and _is_abbrev_end(buf.strip())):
                    units.append(_Unit(buf.strip(), END_OF_SENTENCE))
                    buf = ""
            i += 1
        if buf.strip():
            units.append(_Unit(buf.strip(), END_OF_SENTENCE))  # end of line
    return units


def _phrase_strength(before: str, after: str) -> int:
    if before.rstrip().endswith(ELLIPSIS):
        return PAUSE_POINT
    if after.startswith(CONJUNCTIONS) or before.endswith(PARTICLES):
        return PAUSE_POINT
    return PHRASE


def _split_on_thai_spaces(sentence: _Unit) -> List[_Unit]:
    """Thai uses a space between phrases; split there but not inside English."""
    parts = re.split(r"(\s+)", sentence.text)
    pieces: List[str] = []
    cur = ""
    for idx, part in enumerate(parts):
        if idx % 2 == 1:  # whitespace
            before = parts[idx - 1][-1:] if parts[idx - 1] else ""
            after = parts[idx + 1][:1] if idx + 1 < len(parts) and parts[idx + 1] else ""
            if THAI_CHAR.match(before or "") or THAI_CHAR.match(after or "") or cur.rstrip().endswith(ELLIPSIS):
                if cur.strip():
                    pieces.append(cur.strip())
                cur = ""
            else:
                cur += " "
        else:
            cur += part
    if cur.strip():
        pieces.append(cur.strip())
    out = []
    for k, piece in enumerate(pieces):
        nxt = pieces[k + 1] if k + 1 < len(pieces) else ""
        out.append(_Unit(piece, _phrase_strength(piece, nxt) if nxt else sentence.strength))
    return out


def _hard_split(unit: _Unit, max_chars: int) -> List[_Unit]:
    """A phrase longer than max_chars with no spaces: split between words."""
    if len(unit.text) <= max_chars:
        return [unit]
    if _thai_word_tokenize is not None:
        words = _thai_word_tokenize(unit.text, engine="newmm", keep_whitespace=True)
    else:
        words = list(unit.text)
    out: List[_Unit] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) > max_chars and cur:
            out.append(_Unit(cur.strip(), NONE))
            cur = ""
        cur += w
    if cur.strip():
        out.append(_Unit(cur.strip(), unit.strength))
    return out


def _join(a: str, b: str) -> str:
    return f"{a} {b}" if a else b


_CRF_STATE = {"ok": None}


def _crf_sentences(unit: "_Unit") -> List["_Unit"]:
    """Split one long line into sentences with PyThaiNLP's CRFCut model
    (trained to find Thai sentence ends that have no punctuation).
    Needs python-crfsuite; without it the line is returned unchanged."""
    if _CRF_STATE["ok"] is False:
        return [unit]
    try:
        from pythainlp.tokenize import sent_tokenize

        parts = [s.strip() for s in sent_tokenize(unit.text, engine="crfcut") if s.strip()]
        _CRF_STATE["ok"] = True
    except Exception:
        _CRF_STATE["ok"] = False
        return [unit]
    if len(parts) <= 1 or "".join(parts).replace(" ", "") != unit.text.replace(" ", ""):
        return [unit]
    out = []
    for k, s in enumerate(parts):
        if k == len(parts) - 1:
            strength = unit.strength
        elif s.endswith(ELLIPSIS):
            strength = PAUSE_POINT  # a dramatic pause, not the end of the sentence
        else:
            strength = END_OF_SENTENCE
        out.append(_Unit(s, strength))
    return out


def crf_available() -> bool:
    _crf_sentences(_Unit("ทดสอบ ทดสอบ", END_OF_SENTENCE))
    return bool(_CRF_STATE["ok"])


def split_paragraph(paragraph: str, target_chars: int = 150, max_chars: int = 220, min_chars: int = 40) -> List[tuple]:
    """Return [(text, ends_sentence), ...] for one paragraph.

    Each chunk ends at the strongest boundary available between min_chars and
    max_chars (sentence end > pause point > phrase), and among equally strong
    boundaries the one closest to target_chars. So a cut lands mid-sentence
    only when a sentence is too long to fit.
    """
    units: List[_Unit] = []
    for sent in _split_sentences(paragraph):
        if len(sent.text) <= target_chars:
            units.append(sent)
            continue
        # a long line: first find where its sentences end (CRFCut), then
        # fall back to phrase boundaries (spaces) and finally word boundaries
        for sub in _crf_sentences(sent):
            if len(sub.text) <= target_chars or " " not in sub.text:
                units.extend(_hard_split(sub, max_chars))
            else:
                for u in _split_on_thai_spaces(sub):
                    units.extend(_hard_split(u, max_chars))

    chunks: List[tuple] = []
    i = 0
    while i < len(units):
        total, best, j = 0, None, i
        rest = sum(len(u.text) + 1 for u in units[i:]) - 1
        if rest <= target_chars * 1.15:
            j_end = len(units) - 1
        else:
            for j in range(i, len(units)):
                total += len(units[j].text) + (1 if j > i else 0)
                if total > max_chars and j > i:
                    break
                if total >= min_chars or j == i:
                    score = units[j].strength * 1000 - abs(total - target_chars)
                    if total < min_chars:
                        score -= 5000  # only if nothing else fits
                    if best is None or score > best[0]:
                        best = (score, j)
            j_end = best[1] if best else i
        text = " ".join(u.text for u in units[i:j_end + 1])
        chunks.append((text, units[j_end].strength == END_OF_SENTENCE))
        i = j_end + 1

    # Fold a very short tail into the chunk before it.
    if len(chunks) >= 2 and len(chunks[-1][0]) < min_chars:
        merged = _join(chunks[-2][0], chunks[-1][0])
        if len(merged) <= max_chars:
            chunks[-2] = (merged, chunks[-1][1])
            chunks.pop()
    return chunks


_SECTION_LINE = re.compile(r"^\s*(#+.*|-{3,}|\*{3,})\s*$")


def split_script(script: str, target_chars: int = 150, max_chars: int = 220, min_chars: int = 40) -> List[Segment]:
    """Split a whole script.

    Blank line = new paragraph. A line with ``---`` or starting with ``#`` marks
    a new section (a longer pause); ``#`` lines are labels and are not spoken.
    """
    segments: List[Segment] = []
    section, para_idx = 0, 0
    title = ""
    para_lines: List[str] = []

    def flush():
        nonlocal para_idx
        text = "\n".join(l.strip() for l in para_lines if l.strip())
        para_lines.clear()
        if not text:
            return
        before = len(segments)
        mood, speed, voice, buf = None, 1.0, None, ""

        def emit(mid_line: bool = False):
            nonlocal buf
            if TAG_RE.sub("", buf).strip():
                for t, strong in split_paragraph(buf.strip(), target_chars, max_chars, min_chars):
                    segments.append(Segment(t.strip(), "sentence" if strong else "clause", section, para_idx, mood, speed,
                                            section_title=title, voice=voice))
                # cut by a tag in the middle of a line: only a short breath
                if mid_line and segments[-1].text.rstrip()[-1:] not in SENTENCE_END:
                    segments[-1].pause = "clause"
            elif buf.strip() and len(segments) > before:  # only sound tags left: keep with previous
                segments[-1].text += " " + buf.strip()
            buf = ""

        last = 0
        for m in TAG_RE.finditer(text):
            kind, val = classify_tag(m.group(1))
            if kind in ("sound", "raw", "ignore"):
                continue  # stays inside the sentence
            buf += text[last:m.start()]
            last = m.end()
            rest_of_line = TAG_RE.sub("", text[m.end():].split("\n", 1)[0])
            emit(mid_line=bool(rest_of_line.strip()))
            if kind == "mood":
                mood = val
            elif kind == "speed":
                speed = val
            elif kind == "reset":
                mood, speed = None, 1.0
            elif kind == "voice":
                voice, mood = (val or None), None
            elif kind == "pause" and segments:
                segments[-1].extra_pause = round(segments[-1].extra_pause + val, 2)
        buf += text[last:]
        emit()
        if len(segments) > before:
            segments[-1].pause = "paragraph"
            para_idx += 1

    for line in script.replace("\r\n", "\n").split("\n"):
        if _SECTION_LINE.match(line):
            flush()
            if segments and segments[-1].section == section:
                segments[-1].pause = "section"
                section += 1
                title = ""
            if line.strip().startswith("#"):
                title = line.strip().lstrip("#").strip()
            continue
        if not line.strip():
            flush()
            continue
        para_lines.append(line)
    flush()
    return segments


def estimate_seconds(text: str) -> float:
    return round(len(text) / CHARS_PER_SECOND, 1)
