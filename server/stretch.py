"""Long, drawn-out sound words: [ลาก บรื้น 2] -> "บรื้นนนนน" for ~2 seconds.

OmniVoice can't hold a vowel ("บรื้นนนนน" comes out short or garbled), so a
sentence with a [ลาก ...] tag is generated in pieces: the text around the tag
as usual, the word on its own (short), then only the steady vowel of that
word is stretched. The consonants before the vowel stay untouched so the word
keeps its attack.

Tag:  [ลาก คำ]                  default length (1.8 s)
      [ลาก คำ 2.5]              2.5 seconds (also "2.5 วิ" / "2.5วินาที")
      [ลาก คำ 2 สั่น]            style: สั่น (engine wobble), ขึ้น (rising,
                                 like a door hinge), ลง (falling)
Inside tts_text the tag is kept as [ลาก:คำ:วินาที:สไตล์] and split out here
before anything reaches the model.

Stretching uses TD-PSOLA (numpy only): grains of the model's own vowel are
laid out again at a steady pitch, so the voice keeps its texture. Set
PODCAST_STRETCH_METHOD=world to use the WORLD vocoder instead (needs pyworld).
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional, Tuple

import numpy as np

DEFAULT_SECONDS = 1.8
MIN_SECONDS, MAX_SECONDS = 0.6, 6.0
STYLES = {"สั่น": "vib", "ขึ้น": "rise", "ลง": "fall",
          # English names (ElevenLabs-style tags): [drawn out บรื้น 2 shaky]
          "shaky": "vib", "rising": "rise", "falling": "fall"}
# Common typing slips (สระ / วรรณยุกต์ ผิดตำแหน่ง) read as the style they were meant to be
STYLE_ALIASES = {
    "ขี้น": "rise", "ขื้น": "rise", "ขิ้น": "rise", "ขึน": "rise", "ขึ่น": "rise", "ขึ้นๆ": "rise",
    "สัน": "vib", "สั้น": "vib", "สั่นๆ": "vib", "สัณ": "vib",
    "ลงๆ": "fall", "ล่ง": "fall",
    "vibrato": "vib", "shake": "vib", "trembling": "vib", "rise": "rise", "up": "rise",
    "fall": "fall", "down": "fall",
}
GAP_SECONDS = 0.10  # breath between the sentence and the sound word

# What the writer types inside [ ]: drawn out <word> [<seconds>] [<style>]
# (the older Thai form ลาก <word> ... still works)
TAG_PREFIX = r"(?:ลาก|drawn[ -]?out|stretch)"
TAG_CONTENT = re.compile(
    r"^" + TAG_PREFIX + r"(?:\s*[:：]\s*|\s+)([\u0E00-\u0E7Fa-zA-Z]+)"
    r"(?:\s+(\d+(?:\.\d+)?)\s*(?:วินาที|วิ|s)?)?"
    r"(?:\s+([\u0E00-\u0E7Fa-zA-Z]+))?\s*$",
    re.IGNORECASE,
)
# A bare [drawn out] / [drawn out 2 shaky] holds the word written right after it
BARE_TAG = re.compile(
    r"^(?:ลาก|drawn[ -]?out|stretch)(?:\s+(\d+(?:\.\d+)?)\s*(?:วินาที|วิ|s)?)?(?:\s+([\u0E00-\u0E7Fa-zA-Z]+))?\s*$",
    re.IGNORECASE,
)
# What survives into tts_text
MARKER = re.compile(r"\[ลาก:([^:\]\s]+):([\d.]+):(\w*)\]")


def _style(raw: str) -> Tuple[str, bool]:
    """-> (style code, known). An unknown word gives no style (plain hold)."""
    raw = (raw or "").strip()
    if raw.isascii():
        raw = raw.lower()
    if not raw:
        return "", True
    if raw in STYLES:
        return STYLES[raw], True
    if raw in STYLE_ALIASES:
        return STYLE_ALIASES[raw], True
    return "", False


def parse_tag(content: str) -> Optional[Tuple[str, float, str]]:
    """'ลาก บรื้นนนน 2 สั่น' -> ('บรื้น', 2.0, 'vib'); None if not a stretch tag.

    A misspelt style (ขี้น) is read as the style it was meant to be; an
    unknown one is dropped (see unknown_style) but the word is still held.
    """
    m = TAG_CONTENT.match(content.strip())
    if not m or _style(m.group(1))[0]:  # [drawn out shaky] is a bare tag, not the word "shaky"
        return None
    word = collapse_repeats(m.group(1))
    secs = float(m.group(2)) if m.group(2) else DEFAULT_SECONDS
    return word, min(max(secs, MIN_SECONDS), MAX_SECONDS), _style(m.group(3))[0]


def parse_bare(content: str) -> Optional[Tuple[float, str]]:
    """'drawn out' / 'drawn out 2.5 shaky' -> (seconds, style); the word comes after the tag."""
    c = content.strip()
    if parse_tag(c):
        return None
    m = BARE_TAG.match(c)
    if not m:
        return None
    if m.group(2) and not _style(m.group(2))[0]:
        return None
    secs = float(m.group(1)) if m.group(1) else DEFAULT_SECONDS
    return min(max(secs, MIN_SECONDS), MAX_SECONDS), _style(m.group(2))[0]


def unknown_style(content: str) -> Optional[str]:
    """The style word of a stretch tag the app doesn't know, else None."""
    m = TAG_CONTENT.match(content.strip())
    if m and m.group(3) and not _style(m.group(3))[1]:
        return m.group(3)
    return None


def collapse_repeats(word: str) -> str:
    """บรื้นนนนน -> บรื้น, เอี๊ยดดดด -> เอี๊ยด (a writer's way of showing length)."""
    return re.sub(r"(.)\1+", r"\1", word)


def marker(word: str, secs: float, style: str) -> str:
    return f"[ลาก:{word}:{secs:g}:{style}]"


def split_pieces(tts_text: str) -> List[tuple]:
    """-> [("text", str) | ("stretch", word, secs, style)], empty texts dropped."""
    out, last = [], 0
    for m in MARKER.finditer(tts_text):
        if tts_text[last:m.start()].strip():
            out.append(("text", tts_text[last:m.start()].strip()))
        out.append(("stretch", m.group(1), float(m.group(2)), m.group(3)))
        last = m.end()
    if tts_text[last:].strip():
        out.append(("text", tts_text[last:].strip()))
    return out


def has_stretch(tts_text: str) -> bool:
    return bool(MARKER.search(tts_text or ""))


def strip_markers(tts_text: str) -> str:
    """Text with each tag replaced by its word (for length estimates)."""
    return MARKER.sub(lambda m: m.group(1), tts_text or "")


def vowel_part(word: str) -> str:
    """Diphthongs เอีย / เอือ / อัว are held on their first vowel (อี๊ยยยด)."""
    if re.search(r"เ.[่-๋]?ี[่-๋]?ย|เ.[่-๋]?ื[่-๋]?อ|.ั[่-๋]?ว", word):
        return "first"
    return "auto"


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------


def synthesize(tts_text: str, synth: Callable[[str], np.ndarray], sr: int, method: Optional[str] = None) -> np.ndarray:
    """Generate a sentence that may contain [ลาก:...] markers.

    synth(text) -> float32 audio from the model. Without markers this is a
    single call, exactly as before.
    """
    pieces = split_pieces(tts_text)
    if not any(p[0] == "stretch" for p in pieces):
        return synth(tts_text)
    parts: List[np.ndarray] = []
    for p in pieces:
        if p[0] == "text":
            parts.append(np.asarray(synth(p[1]), dtype=np.float32))
        else:
            _, word, secs, style = p
            raw = _main_sound(np.asarray(synth(word), dtype=np.float32), sr)
            parts.append(stretch_word(raw, sr, secs, style=style, part=vowel_part(word), method=method))
    gap = np.zeros(int(sr * GAP_SECONDS), dtype=np.float32)
    out: List[np.ndarray] = []
    for i, a in enumerate(parts):
        if i:
            out.append(gap)
        out.append(_trim(a, sr))
    return np.concatenate(out).astype(np.float32)


def _trim(y: np.ndarray, sr: int, db: float = -40.0) -> np.ndarray:
    """Drop leading/trailing near-silence so the pieces join tightly."""
    if len(y) == 0:
        return y
    hop = int(sr * 0.01)
    frames = len(y) // hop
    if frames < 3:
        return y
    e = np.sqrt(np.mean(y[: frames * hop].reshape(frames, hop) ** 2, axis=1) + 1e-12)
    loud = np.nonzero(20 * np.log10(e / (e.max() + 1e-12)) > db)[0]
    if len(loud) == 0:
        return y
    a = max(0, (loud[0] - 1) * hop)
    b = min(len(y), (loud[-1] + 2) * hop)
    return y[a:b]


def _main_sound(y: np.ndarray, sr: int, db: float = -35.0, max_gap: float = 0.08) -> np.ndarray:
    """A single generated word: keep only its main stretch of sound.

    The model sometimes adds a short click or breath before the word with
    silence in between; that would end up in front of the held word.
    """
    if len(y) == 0:
        return y
    hop = int(sr * 0.01)
    frames = len(y) // hop
    if frames < 3:
        return y
    e = np.sqrt(np.mean(y[: frames * hop].reshape(frames, hop) ** 2, axis=1) + 1e-12)
    loud = 20 * np.log10(e / (e.max() + 1e-12)) > db
    runs, i, gap = [], 0, int(max_gap / 0.01)
    while i < frames:  # loud runs, bridging gaps shorter than max_gap
        if loud[i]:
            j = i
            while j < frames and (loud[j] or (j + 1 < frames and loud[j + 1:j + 1 + gap].any())):
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    if not runs:
        return y
    a, b = max(runs, key=lambda r: e[r[0]:r[1]].sum())
    return y[max(0, (a - 1) * hop):min(len(y), (b + 2) * hop)]


# ---------------------------------------------------------------------------
# Finding the vowel
# ---------------------------------------------------------------------------


def _frames(y: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    pad = np.pad(y, (n_fft // 2, n_fft // 2), mode="reflect")
    n = 1 + (len(pad) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    return pad[idx]


def _mel_bank(sr: int, n_fft: int, n_mels: int = 40) -> np.ndarray:
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    pts = mel2hz(np.linspace(hz2mel(50), hz2mel(sr / 2 * 0.9), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    bank = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(n_mels):
        lo, c, hi = bins[i], bins[i + 1], bins[i + 2]
        if c > lo:
            bank[i, lo:c] = (np.arange(lo, c) - lo) / (c - lo)
        if hi > c:
            bank[i, c:hi] = (hi - np.arange(c, hi)) / (hi - c)
    return bank


def _features(y: np.ndarray, sr: int, hop: int):
    """-> (rms, mfcc_change, voiced) per frame."""
    from scipy.fft import dct
    from scipy.ndimage import uniform_filter1d

    n_fft = 1024
    fr = _frames(y, n_fft, hop)
    rms = np.sqrt(np.mean(fr ** 2, axis=1))
    spec = np.abs(np.fft.rfft(fr * np.hanning(n_fft), axis=1)) ** 2
    mel = np.log(spec @ _mel_bank(sr, n_fft).T + 1e-10)
    mfcc = dct(mel, type=2, axis=1, norm="ortho")[:, 1:13]
    change = np.r_[0, np.linalg.norm(np.diff(mfcc, axis=0), axis=1)]
    change = uniform_filter1d(change, 5)
    # voiced: low zero-crossing rate (vowels/nasals) — pyworld refines this when present
    zcr = np.mean(np.abs(np.diff(np.sign(fr), axis=1)) > 0, axis=1)
    voiced = zcr < 0.15
    return rms, change, voiced


def find_vowel(y: np.ndarray, sr: int, part: str = "auto", hop_s: float = 0.005) -> Tuple[float, float]:
    """(start_s, end_s) of the steady vowel: voiced, loud, formants not moving."""
    hop = int(sr * hop_s)
    rms, change, voiced = _features(y, sr, hop)
    try:
        pw = _import_pyworld()
        f0, _ = pw.harvest(y.astype(np.float64), sr, frame_period=hop_s * 1000)
        n = min(len(f0), len(voiced))
        voiced = voiced[:n] & (f0[:n] > 0)
    except Exception:  # pyworld missing or broken: keep the simple voicing test
        pass
    n = min(len(rms), len(change), len(voiced))
    loud = rms[:n] > 0.45 * rms[:n].max()
    # threshold relative to this clip: the steadiest third of the loud voiced frames
    cand = change[:n][voiced[:n] & loud]
    thr = max(np.percentile(cand, 40) * 1.3, 1e-6) if len(cand) else np.inf
    ok = voiced[:n] & loud & (change[:n] <= thr)
    runs, i = [], 0
    while i < n:
        if ok[i]:
            j = i
            while j < n and ok[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    min_frames = int(0.04 / hop_s)
    long_runs = [r for r in runs if r[1] - r[0] >= min_frames]
    if long_runs:
        runs = long_runs
    if not runs:  # nothing steady: use the loudest 30% around the energy peak
        c = int(np.argmax(rms[:n]))
        w = max(4, int(n * 0.15))
        runs = [(max(0, c - w), min(n, c + w))]
    if part == "first":
        a, b = runs[0]
    elif part == "last":
        a, b = runs[-1]
    else:
        a, b = max(runs, key=lambda r: r[1] - r[0])
    return a * hop_s, b * hop_s


# ---------------------------------------------------------------------------
# Stretching
# ---------------------------------------------------------------------------


METHODS = ("psola", "world")


def _import_pyworld():
    """Import pyworld. pyworld 0.3.5 (the last one on PyPI that builds on a Mac)
    still does `import pkg_resources`, which new setuptools no longer ships;
    give it a tiny stand-in so it loads anyway."""
    import sys

    if "pkg_resources" not in sys.modules:
        try:
            import pkg_resources  # noqa: F401
        except ImportError:
            import types
            from importlib import metadata

            stub = types.ModuleType("pkg_resources")

            class _Dist:
                def __init__(self, name):
                    try:
                        self.version = metadata.version(name)
                    except metadata.PackageNotFoundError:
                        self.version = "0"

            stub.get_distribution = _Dist
            sys.modules["pkg_resources"] = stub
    import pyworld

    return pyworld


def world_available() -> bool:
    try:
        _import_pyworld()
        return True
    except Exception:
        return False


def stretch_word(y: np.ndarray, sr: int, target_s: float, style: str = "", part: str = "auto",
                 method: Optional[str] = None) -> np.ndarray:
    """Make a short word last target_s seconds by holding its vowel.

    method: "psola" (default, numpy only), "world" (needs pyworld) or "grains".
    PODCAST_STRETCH_METHOD overrides the default.
    """
    import os

    y = np.asarray(y, dtype=np.float32)
    if len(y) == 0 or target_s <= len(y) / sr + 0.05:
        return y
    method = method or os.environ.get("PODCAST_STRETCH_METHOD") or "psola"
    if method == "world":
        if world_available():
            return _stretch_world(y, sr, target_s, style, part)
        method = "psola"
    if method == "psola":
        try:
            return _stretch_psola(y, sr, target_s, style, part)
        except ValueError:  # no clear pitch (e.g. a whispered word)
            pass
    return _stretch_wsola(y, sr, target_s, part)


def _pitch_contour(n: int, sr: int, style: str) -> np.ndarray:
    """Semitone offset for each output sample of the held vowel."""
    x = np.linspace(0, 1, n)
    t = np.arange(n) / sr
    semis = 0.15 * np.sin(2 * np.pi * 0.7 * t)  # gentle drift so a held note isn't robotic
    if style == "rise":
        semis += 4.0 * np.clip(x / 0.9, 0, 1) ** 1.5
    elif style == "fall":
        semis -= 4.0 * np.clip(x / 0.9, 0, 1) ** 1.2
    elif style == "vib":
        semis += 0.6 * np.sin(2 * np.pi * 6.0 * t) * np.clip(x * 4, 0, 1)
    return semis


def _period(seg: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 450.0, thr: float = 0.15) -> int:
    """Pitch period (samples) of a steady voiced segment, by YIN.

    Plain autocorrelation can lock onto a vowel formant (e.g. 320 Hz for a
    124 Hz voice); YIN's normalised difference picks the true period.
    """
    x = np.asarray(seg, dtype=np.float64)
    x = x - x.mean()
    lo, hi = int(sr / fmax), int(sr / fmin)
    w = len(x) - hi
    if w < hi:  # short vowel: shrink the search so at least one period fits twice
        hi = len(x) // 2
        w = len(x) - hi
    if hi <= lo + 2 or w < 32:
        raise ValueError("segment too short")
    d = np.array([np.sum((x[:w] - x[tau:tau + w]) ** 2) for tau in range(hi + 1)])
    cmnd = np.ones_like(d)
    cs = np.cumsum(d[1:])
    cmnd[1:] = d[1:] * np.arange(1, hi + 1) / np.maximum(cs, 1e-12)
    below = np.nonzero(cmnd[lo:hi + 1] < thr)[0]
    if len(below):
        tau = lo + int(below[0])
        while tau + 1 <= hi and cmnd[tau + 1] < cmnd[tau]:  # walk to the bottom of that dip
            tau += 1
    else:
        tau = lo + int(np.argmin(cmnd[lo:hi + 1]))
        if cmnd[tau] > 0.5:
            raise ValueError("no clear pitch")
    return tau


def _period_track(seg: np.ndarray, sr: int, hop_s: float = 0.005) -> np.ndarray:
    """Local pitch period (samples) for every sample of a voiced segment.

    Measured on short frames because Thai tones glide even inside a "steady"
    vowel; frames without a clear pitch are filled from their neighbours.
    """
    fmin, fmax = 60.0, 450.0
    flen = int(sr / fmin) * 2 + int(sr * 0.01)
    hop = int(sr * hop_s)
    centers, periods = [], []
    for start in range(0, max(1, len(seg) - flen + 1), hop):
        try:
            periods.append(_period(seg[start:start + flen], sr, fmin, fmax))
            centers.append(start + flen // 2)
        except ValueError:
            pass
    if len(periods) < 2:  # vowel shorter than one analysis frame: one value for all
        p = _period(seg, sr, fmin, fmax)
        return np.full(len(seg), float(p))
    periods = np.array(periods, dtype=float)
    # drop octave jumps against the median before interpolating
    med = np.median(periods)
    ok = np.abs(np.log2(periods / med)) < 0.4
    if ok.sum() >= 2:
        centers, periods = np.array(centers)[ok], periods[ok]
    return np.interp(np.arange(len(seg)), centers, periods)


def _pitch_marks(seg: np.ndarray, ptrack: np.ndarray) -> np.ndarray:
    """One mark per pitch period, on the waveform peak, following the local period."""
    p0 = int(ptrack[0])
    marks = [int(np.argmax(np.abs(seg[:p0])))]
    while True:
        p = int(ptrack[min(marks[-1], len(seg) - 1)])
        w = max(2, p // 4)
        c = marks[-1] + p
        if c + w >= len(seg):
            break
        marks.append(c - w + int(np.argmax(np.abs(seg[c - w:c + w]))))
    return np.array(marks)


def _stretch_psola(y: np.ndarray, sr: int, target_s: float, style: str, part: str) -> np.ndarray:
    """TD-PSOLA on the vowel: two-period grains of the model's own voice are laid
    out again at a steady pitch (the vowel's median, then the style's contour),
    walking back and forth through the vowel so it doesn't sound looped."""
    vs, ve = find_vowel(y, sr, part=part)
    a, b = int(vs * sr), int(ve * sr)
    mid = y[a:b].astype(np.float64)
    ptrack = _period_track(mid, sr)
    marks = _pitch_marks(mid, ptrack)
    if len(marks) < 3:
        raise ValueError("vowel too short")
    base = float(np.median(ptrack[marks]))
    n_out = len(mid) + int((target_s - len(y) / sr) * sr)
    semis = _pitch_contour(n_out, sr, style)
    pmax = int(ptrack.max()) + 1
    out = np.zeros(n_out + 2 * pmax + 2)
    wsum = np.zeros_like(out)
    inner = list(range(1, len(marks) - 1))  # skip edge marks (no full grain)
    order = inner + inner[-2:0:-1] if len(inner) > 2 else inner  # ping-pong
    t, k = 0.0, 0
    while t < n_out:
        m = marks[order[k % len(order)]]
        k += 1
        p = int(ptrack[m])
        if m - p < 0 or m + p + 1 > len(mid):
            continue
        win = np.hanning(2 * p + 1)
        c = int(t) + pmax - p  # grain centre lands on t (offset by pmax)
        out[c:c + len(win)] += mid[m - p:m + p + 1] * win
        wsum[c:c + len(win)] += win
        t += base * 2 ** (-semis[min(int(t), n_out - 1)] / 12)
    held = out[pmax:pmax + n_out]
    norm = wsum[pmax:pmax + n_out]
    held = held / np.maximum(norm, 0.5)  # keep loudness steady when pitch moves
    rms_src = np.sqrt(np.mean(mid ** 2))
    rms_out = np.sqrt(np.mean(held ** 2)) + 1e-9
    held = (held * min(rms_src / rms_out, 4.0)).astype(np.float32)
    xf = int(sr * 0.015)
    out = _xfade(_xfade(y[: a + xf], held, xf), y[b:], xf)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _xfade(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    n = min(n, len(a), len(b))
    if n <= 0:
        return np.concatenate([a, b])
    r = np.linspace(0, 1, n, dtype=np.float32)
    return np.concatenate([a[:-n], a[-n:] * (1 - r) + b[:n] * r, b[n:]])


def _stretch_world(y: np.ndarray, sr: int, target_s: float, style: str, part: str) -> np.ndarray:
    pw = _import_pyworld()

    fp = 5.0
    y64 = y.astype(np.float64)
    f0, t = pw.harvest(y64, sr, frame_period=fp)
    sp = pw.cheaptrick(y64, f0, t, sr)
    ap = pw.d4c(y64, f0, t, sr)
    vs, ve = find_vowel(y, sr, part=part, hop_s=fp / 1000)
    a, b = int(vs * 1000 / fp), min(int(ve * 1000 / fp), len(f0))
    if b - a < 2:
        return _stretch_wsola(y, sr, target_s, part)
    n_new = (b - a) + int((target_s - len(y) / sr) * 1000 / fp)
    idx = np.linspace(a, b - 1, n_new)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, b - 1)
    w = (idx - lo)[:, None]
    sp_mid = sp[lo] * (1 - w) + sp[hi] * w
    ap_mid = ap[lo] * (1 - w) + ap[hi] * w
    seg = f0[a:b]
    base = float(np.median(seg[seg > 0])) if np.any(seg > 0) else 120.0
    x = np.linspace(0, 1, n_new)
    semis = np.zeros(n_new)
    if style == "rise":
        semis += 4.0 * x ** 1.5
    elif style == "fall":
        semis -= 4.0 * x ** 1.2
    elif style == "vib":
        tt = np.arange(n_new) * fp / 1000
        semis += 0.6 * np.sin(2 * np.pi * 6.0 * tt) * np.clip(x * 4, 0, 1)
    # gentle natural drift so a held note isn't robotic
    semis += 0.15 * np.sin(2 * np.pi * 0.7 * np.arange(n_new) * fp / 1000)
    f0_mid = base * 2 ** (semis / 12)
    end_ratio = f0_mid[-1] / base
    f0_new = np.concatenate([f0[:a], f0_mid, f0[b:] * end_ratio])
    sp_new = np.ascontiguousarray(np.vstack([sp[:a], sp_mid, sp[b:]]))
    ap_new = np.ascontiguousarray(np.vstack([ap[:a], ap_mid, ap[b:]]))
    synth = pw.synthesize(np.ascontiguousarray(f0_new), sp_new, ap_new, sr, fp).astype(np.float32)
    # match the held vowel's loudness to the model's own vowel (WORLD can drift)
    vowel = y[int(a * fp / 1000 * sr):int(b * fp / 1000 * sr)]
    held = synth[int(a * fp / 1000 * sr):int((a + n_new) * fp / 1000 * sr)]
    if len(vowel) and len(held):
        gain = np.sqrt(np.mean(vowel ** 2)) / max(float(np.sqrt(np.mean(held ** 2))), 1e-6)
        synth = synth * np.float32(min(gain, 4.0))
    # Keep the model's own consonants: original audio before the vowel,
    # and after it too when the pitch was not moved.
    xf = int(sr * 0.015)
    head_end = int(a * fp / 1000 * sr)
    mid_end = int((a + n_new) * fp / 1000 * sr)
    out = _xfade(y[: head_end + xf], synth[head_end:mid_end + xf], xf)
    if style in ("rise", "fall"):
        out = _xfade(out, synth[mid_end:], xf)
    else:
        out = _xfade(out, y[int(b * fp / 1000 * sr):], xf)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _stretch_wsola(y: np.ndarray, sr: int, target_s: float, part: str) -> np.ndarray:
    """Fallback without pyworld: hold the vowel by overlapping short grains of it
    (no pitch styles). Works even when the vowel is only ~0.1 s long."""
    vs, ve = find_vowel(y, sr, part=part)
    a, b = int(vs * sr), int(ve * sr)
    mid = y[a:b]
    want = len(mid) + int((target_s - len(y) / sr) * sr)
    grain = max(int(sr * 0.04), min(len(mid), int(sr * 0.08)))
    hop = grain // 2
    win = np.hanning(grain).astype(np.float32)
    out = np.zeros(want + grain, dtype=np.float32)
    norm = np.zeros_like(out)
    rng = np.random.default_rng(0)
    span = max(1, len(mid) - grain)
    for k, pos in enumerate(range(0, want, hop)):
        src = int(pos / max(want, 1) * span) if k % 2 == 0 else int(rng.integers(0, span))
        g = mid[src:src + grain]
        if len(g) < grain:
            g = np.pad(g, (0, grain - len(g)))
        out[pos:pos + grain] += g * win
        norm[pos:pos + grain] += win
    held = out[:want] / np.maximum(norm[:want], 1e-3)
    xf = int(sr * 0.015)
    return _xfade(_xfade(y[: a + xf], held, xf), y[b:], xf).astype(np.float32)
