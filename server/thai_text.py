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
    # OmniVoice already reads จู่ as the doubled word จู่ๆ; spelling it out as
    # จู่จู่ makes it say "จู่จู่ จู่จู่" (checked with ASR, 8 of 8 takes)
    "จู่ๆ": "จู่",
    "จู่ ๆ": "จู่",
    "จู่จู่": "จู่",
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
# Short compounds whose last word is an intensifier that Thai doubles on its
# own: ตัวจริงๆ -> ตัวจริงจริง (not ตัวจริงตัวจริง), อยู่ดีๆ -> อยู่ดีดี,
# เด็กเล็กๆ -> เด็กเล็กเล็ก, รุ่นใหม่ๆ -> รุ่นใหม่ใหม่. ใหญ่/ก่อน are left out on
# purpose (ผู้ใหญ่ๆ, ปีก่อนๆ repeat as a whole).
_YAMOK_INTENSIFIERS = frozenset(
    "จริง ดี เล็ก ใหม่ น้อย สนิท เร็ว ช้า ง่าย สวย แรง เบา ใกล้ ไกล สด ร้อน เย็น หน่อย นิด เก่ง หนัก ยาว สั้น แปลก "
    # adjectives after a noun: บ้านเก่าๆ -> บ้านเก่าเก่า (found by the Whisper check, 2026-11-13)
    "เก่า สูง ต่ำ กว้าง แคบ หนา บาง อ้วน ผอม ดำ ขาว แดง เขียว เหลือง สะอาด เงียบ ดัง หวาน เปรี้ยว เค็ม เผ็ด ใส มืด สว่าง "
    "อุ่น ชัด เต็ม โล่ง แน่น หลวม ตรง เบี้ยว".split())
_YAMOK_WHOLE = frozenset({"พอดี"})  # พอดีๆ -> พอดีพอดี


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
    if word not in _YAMOK_WHOLE and word not in _YAMOK_INTENSIFIERS and any(
            word.endswith(w) for w in _YAMOK_INTENSIFIERS):
        parts = _split_without(word)
        if len(parts) >= 2 and parts[-1] in _YAMOK_INTENSIFIERS:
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
# Tags follow ElevenLabs Eleven v4 names where OmniVoice can do the same thing
# (see tag_catalog.py, which also feeds the tag buttons and the guide tab).
# The older Thai tags still work as aliases.
#
#   inline sound   [laughs] [sighs] [gasps] ... ([หัวเราะ] ...) or OmniVoice's
#                  own [laughter] ... -> passed to the model inside the sentence
#   mood           [excited] [sad] [whispers] ... ([ดีใจ] ...) -> switch
#                  reference clip until the end of the paragraph (or the next
#                  mood tag / [normal]); [happy] uses a clip named "happy" or
#                  "ดีใจ", whichever the voice has
#   speed          [slowly] [rushed] ... ([ช้า] [เร็ว]) -> rest of the paragraph
#   pause          [pause] [long pause] [pause 3] ([หยุด 2]) -> extra silence
#   reset          [normal] ([ปกติ])      -> back to the default mood and speed
#   voice          [voice V05] ([เสียง V05]) -> read with another voice from the
#                  library until the end of the paragraph (or the next voice
#                  tag); the mood goes back to that voice's main clip
#                  [narrator] ([เสียงหลัก]) -> back to the episode's voice
#   stretch        [drawn out บรื้น 2 shaky] ([ลาก บรื้น 2 สั่น]) or
#                  [drawn out] บรื้น -> a drawn-out sound word (see stretch.py)
#   sound effect   [door creaking] [thunder] ... a name from the sound-effect
#                  library (sfx.py) -> the clip is inserted at that point
#   combined       [sad, slowly] [voice V05, angry] -> each part as above
#   v4-only        [footsteps] [British accent] ... -> skipped with a warning
#                  (unless the sound-effect library has a clip by that name)

from tag_catalog import (  # noqa: E402  (server/ is on sys.path)
    MOOD_TAGS,
    PAUSE_NAMES,
    RESET_NAMES,
    SOUND_EFFECT_WORDS,
    SOUND_TAGS,
    SPEED_NAMES,
    VOICE_RESET_NAMES,
    _norm,
)

NONVERBAL_TAGS = {
    "laughter", "sigh", "confirmation-en", "question-en", "question-ah", "question-oh",
    "question-ei", "question-yi", "surprise-ah", "surprise-oh", "surprise-wa",
    "surprise-yo", "dissatisfaction-hnn",
}
# Every name (English and Thai) for OmniVoice's sounds
NONVERBAL_ALIASES: Dict[str, str] = dict(SOUND_TAGS)
SPEED_TAGS: Dict[str, float] = dict(SPEED_NAMES)
RESET_TAGS = set(RESET_NAMES)
VOICE_RESET_TAGS = set(VOICE_RESET_NAMES)
_VOICE_TAG = re.compile(r"^(?:เสียง|voice)\s*[:：]?\s+(\S.*)$|^(?:เสียง|voice)\s*[:：]\s*(\S.*)$", re.IGNORECASE)
SUGGESTED_MOODS = ["ผ่อนคลาย", "ตื่นเต้น", "จริงจัง", "อบอุ่น", "กระซิบ", "เศร้า", "ลึกลับ", "สนุก"]

TAG_RE = re.compile(r"\[([^\[\]\n]{1,80})\]")

import stretch as _stretch_mod  # noqa: E402  (server/ is on sys.path)
_PAUSE_TAG = re.compile(
    r"^(?:หยุด|เว้นจังหวะ|เว้น|เงียบ|pause|long pause|short pause)\s*([\d.]+)?\s*"
    r"(?:วินาที|วิ|s|sec|secs|seconds?)?$", re.IGNORECASE)
_MOOD_NAME = re.compile(r"^[฀-๿a-zA-Z]+(?: [฀-๿a-zA-Z]+)?$")  # one or two words
_CMU = re.compile(r"^[A-Z][A-Z0-9 ]*$")  # English pronunciation, e.g. [B EY1 S]
_SILENCE_WORDS = ("เงียบ", "เว้น", "หยุด")
INLINE_KINDS = ("sound", "raw", "ignore", "stretch", "stretch_next")

# Sound-effect library names -> clip id, kept up to date by main.py (set_sfx_names)
SFX_NAMES: Dict[str, str] = {}


def set_sfx_names(mapping: Dict[str, str]) -> None:
    SFX_NAMES.clear()
    SFX_NAMES.update({_norm(k): v for k, v in mapping.items()})


def sfx_name_problem(name: str) -> Optional[str]:
    """Why a sound-effect name can't be used (it is another tag), else None."""
    n = _norm(name)
    if not n or "," in n or "[" in n or "]" in n:
        return "ชื่อต้องไม่ว่าง และห้ามมี , [ ]"
    kind, _ = _classify_one(n, use_sfx=False)
    if kind == "ignore" or (kind == "mood" and n not in MOOD_TAGS) or _sound_value(n):
        return None  # a reaction name ([sighs], [หัวเราะ] ...) = use this clip for that sound
    return f"“{name}” ซ้ำกับแท็กที่แอปใช้อยู่แล้ว ({kind}) ลองตั้งชื่ออื่น เช่น เติมคำว่า sound หรือ effect"


# OmniVoice's own [sigh] token is mostly ignored by the model (reported for
# Thai voices), so a sigh is read as a drawn-out falling "เฮ้อ" in the
# narrator's own voice instead.
SIGH_WORD = ("เฮ้อ", 1.0, "fall")


def _sound_value(low: str) -> Optional[str]:
    if low in NONVERBAL_TAGS:
        return low
    return SOUND_TAGS.get(low)


def _sfx_for_sound(value: str) -> Optional[str]:
    """A sound-effect clip named after a reaction tag ([sighs], [ถอนหายใจ], ...)
    replaces the model's version of that sound."""
    for name, sid in SFX_NAMES.items():
        if _sound_value(name) == value:
            return sid
    return None


def _classify_one(content: str, use_sfx: bool = True):
    c = " ".join(content.strip().split())
    low = _norm(c)
    sound = _sound_value(low)
    if sound:
        sid = _sfx_for_sound(sound) if use_sfx else None
        if sid:
            return "sfx", sid
        if sound == "sigh":
            return "stretch", SIGH_WORD
        return "sound", sound
    if low in SPEED_NAMES:
        return "speed", SPEED_NAMES[low]
    if low in RESET_NAMES:
        return "reset", None
    if low in VOICE_RESET_NAMES:
        return "voice", ""
    v = _VOICE_TAG.match(c)
    if v and not any(w in c for w in _SILENCE_WORDS):
        return "voice", (v.group(1) or v.group(2)).strip()
    if low in PAUSE_NAMES:
        return "pause", PAUSE_NAMES[low]
    m = _PAUSE_TAG.match(c)
    if m:
        try:
            named = PAUSE_NAMES.get(re.sub(r"\s*[\d.].*$", "", low), 1.0)
            return "pause", min(float(m.group(1)) if m.group(1) else named, 10.0)
        except ValueError:
            return "pause", 1.0
    if _CMU.match(c):
        return "raw", c  # passed to the model as is
    st = _stretch_mod.parse_tag(c)
    if st:
        return "stretch", st
    bare = _stretch_mod.parse_bare(c)
    if bare:
        return "stretch_next", bare
    if use_sfx and low in SFX_NAMES:
        return "sfx", SFX_NAMES[low]
    if low in MOOD_TAGS:
        return "mood", low
    # Eleven v4 tags OmniVoice can't perform (sound effects, accents, characters)
    if c.isascii() and ("accent" in low or low.endswith(" voice") or set(low.split()) & SOUND_EFFECT_WORDS):
        return "ignore", c
    silence = any(w in c for w in _SILENCE_WORDS)
    if _MOOD_NAME.match(c) and len(c) <= 20 and not silence:
        return "mood", low if c.isascii() else c
    # A stage direction the app can't act on, e.g. [เสียงเงียบ ลมหายใจ แล้วพูดช้าๆ].
    # Never sent to the model (it would be read aloud). One that asks for
    # silence becomes a pause.
    if silence:
        return "pause", 1.0
    return "ignore", c


def classify_parts(content: str):
    """[sad, slowly] -> [("mood", "sad"), ("speed", 0.88)]. One part for a plain tag."""
    if "," in content or "，" in content:
        parts = [_classify_one(p) for p in re.split(r"[,，]", content) if p.strip()]
        if not parts or all(k == "ignore" for k, _ in parts):
            return [("ignore", content.strip())]
        return parts
    return [_classify_one(content)]


def classify_tag(content: str):
    """Return (kind, value) for the text inside [ ]; ("multi", parts) for [a, b]."""
    parts = classify_parts(content)
    return parts[0] if len(parts) == 1 else ("multi", parts)


_STYLE_NAME = {"vib": "shaky", "rise": "rising", "fall": "falling", "": ""}
_NEXT_WORD = re.compile(r"\s*([฀-๿a-zA-Z]+)")


def _attach_drawn_out(text: str) -> str:
    """[drawn out 2] บรื้น -> [drawn out บรื้น 2] (the Eleven v4 way of writing it)."""
    if "[" not in text:
        return text
    out, last = "", 0
    for m in TAG_RE.finditer(text):
        if m.start() < last:
            continue
        kind, val = _classify_one(m.group(1))
        if kind != "stretch_next":
            continue
        w = _NEXT_WORD.match(text, m.end())
        out += text[last:m.start()]
        if w:
            secs, style = val
            out += f"[drawn out {w.group(1)} {secs:g} {_STYLE_NAME.get(style, '')}]".replace(" ]", "]")
            last = w.end()
        else:
            last = m.end()  # nothing to hold: drop the tag
    return out + text[last:]


def _protect_tags(text: str):
    """Split into [(is_tag, piece)], converting sound names to model tags.

    Mood/speed/pause tags left inside a sentence are dropped here (they are
    handled by the splitter).
    """
    text = _attach_drawn_out(text)
    out = []
    last = 0
    for m in TAG_RE.finditer(text):
        if m.start() > last:
            out.append((False, text[last:m.start()]))
        for kind, val in classify_parts(m.group(1)):
            if kind == "sound":
                out.append((True, f"[{val}]"))
            elif kind == "raw":
                out.append((True, f"[{val}]"))
            elif kind == "stretch":
                out.append((True, _stretch_mod.marker(*val)))
        last = m.end()
    if last < len(text):
        out.append((False, text[last:]))
    return out


def ignored_tags(text: str) -> List[str]:
    """Tags in a sentence that the app skips (shown as a warning)."""
    out = []
    for m in TAG_RE.finditer(text):
        parts = classify_parts(m.group(1))
        bad = [str(v) for k, v in parts if k == "ignore"]
        if bad:
            out.append(m.group(0) if len(parts) == 1 else "[" + ", ".join(bad) + "]")
    return out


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


# PyThaiTTS-style readings: "เพ็ด-ชะ-บุ-รี" (hyphens mark syllables) or IPA
# ("/pʰet̚˨˩.../"). OmniVoice reads Thai text, so hyphens between Thai letters
# are dropped and IPA readings are left out (the word is read as written).
_READING_HYPHEN = re.compile(r"(?<=[\u0E01-\u0E4E])\s*-\s*(?=[\u0E01-\u0E4E])")
_IPA_MARKS = re.compile("[\u02E5-\u02E9\u0250-\u02AF\u02B0-\u02B8\u031A\u0361\u02D0]")


def is_ipa_reading(value: str) -> bool:
    v = (value or "").strip()
    return (v.startswith("/") and v.endswith("/") and len(v) > 2) or bool(_IPA_MARKS.search(v))


def reading_for_tts(value: str) -> Optional[str]:
    """A dictionary reading as OmniVoice should get it; None = not usable (IPA)."""
    if is_ipa_reading(value):
        return None
    return _READING_HYPHEN.sub("", value)


def _normalize_plain(text: str, dictionary: Optional[Dict[str, str]] = None) -> str:
    entries = dict(DEFAULT_DICTIONARY)
    if dictionary:
        for k, v in dictionary.items():
            r = reading_for_tts(v) if k else None
            if r is not None:
                entries[k] = r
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
    sfx_before: List[str] = field(default_factory=list)  # sound-effect clip ids played before the sentence
    sfx_after: List[str] = field(default_factory=list)  # ... and after it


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
    pending_sfx: List[str] = []  # effects waiting for the next sentence (tag at a paragraph start)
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
                    if pending_sfx:
                        segments[-1].sfx_before, pending_sfx[:] = list(pending_sfx), []
                # cut by a tag in the middle of a line: only a short breath
                if mid_line and segments[-1].text.rstrip()[-1:] not in SENTENCE_END:
                    segments[-1].pause = "clause"
            elif buf.strip():  # only inline tags left ([ลาก หวอ 3], [laughs] ...)
                spoken = any(k in ("sound", "raw", "stretch", "stretch_next")
                             for m in TAG_RE.finditer(buf) for k, _ in classify_parts(m.group(1)))
                if len(segments) > before and (not spoken or not segments[-1].sfx_after):
                    segments[-1].text += " " + buf.strip()  # keep with the previous sentence
                elif not spoken:
                    pass  # only tags the app skips, nothing before them: drop (as before)
                else:
                    if len(segments) > before:  # sentence -> effect -> these tags: no long gap
                        segments[-1].pause = "clause"
                    # a sound effect sits between the previous sentence and these
                    # tags (or nothing came before them in this paragraph): give
                    # them their own segment so the order stays as written:
                    # speech -> [explosion] -> drawn-out หวอ
                    segments.append(Segment(buf.strip(), "clause", section, para_idx, mood, speed,
                                            section_title=title, voice=voice))
                    if pending_sfx:
                        segments[-1].sfx_before, pending_sfx[:] = list(pending_sfx), []
            buf = ""

        last = 0
        for m in TAG_RE.finditer(text):
            parts = classify_parts(m.group(1))
            if all(k in INLINE_KINDS for k, _ in parts):
                continue  # stays inside the sentence
            buf += text[last:m.start()]
            last = m.end()
            rest_of_line = TAG_RE.sub("", text[m.end():].split("\n", 1)[0])
            emit(mid_line=bool(rest_of_line.strip()))
            inline = [p.strip() for p, (k, _) in zip(re.split(r"[,，]", m.group(1)), parts) if k in ("sound", "raw", "stretch")]
            if inline and len(parts) > 1:  # [sighs, sad]: the sound stays where the tag was
                buf += "[" + ", ".join(inline) + "]"
            # a voice tag resets the mood, so read it before a mood in the same tag
            for kind, val in sorted(parts, key=lambda kv: kv[0] != "voice"):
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
                elif kind == "sfx":
                    if len(segments) > before:  # after speech in this paragraph
                        segments[-1].sfx_after.append(val)
                    else:  # at the start of a paragraph: before its first sentence
                        pending_sfx.append(val)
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
    if pending_sfx and segments:  # effects after the last sentence of the script
        segments[-1].sfx_after.extend(pending_sfx)
    return segments


def estimate_seconds(text: str) -> float:
    return round(len(text) / CHARS_PER_SECOND, 1)
