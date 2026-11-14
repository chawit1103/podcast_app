"""[ลาก ...] tag: drawn-out sound words (server/stretch.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

import stretch  # noqa: E402
from thai_text import classify_tag, ignored_tags, normalize_for_tts, split_script  # noqa: E402

SR = 24000


def _word_audio(seconds=0.5, f0=140.0):
    """A fake spoken word: noisy consonant, steady harmonic vowel, quiet nasal tail."""
    t = np.arange(int(SR * seconds)) / SR
    y = np.zeros_like(t)
    c = int(SR * 0.08)
    y[:c] = np.random.default_rng(1).normal(0, 0.15, c)  # consonant burst
    v = slice(c, int(SR * (seconds - 0.1)))
    for k, a in ((1, 0.5), (2, 0.3), (3, 0.15), (5, 0.08)):
        y[v] += a * np.sin(2 * np.pi * f0 * k * t[v])
    y[int(SR * (seconds - 0.1)):] = 0.08 * np.sin(2 * np.pi * f0 * t[int(SR * (seconds - 0.1)):])
    return y.astype(np.float32)


@pytest.mark.parametrize(
    "content, expected",
    [
        ("ลาก บรื้น", ("บรื้น", stretch.DEFAULT_SECONDS, "")),
        ("ลาก บรื้นนนนน 2.5", ("บรื้น", 2.5, "")),
        ("ลาก เอี๊ยดดด 3 วิ ขึ้น", ("เอี๊ยด", 3.0, "rise")),
        ("ลาก:ตูม 2 สั่น", ("ตูม", 2.0, "vib")),
        ("ลาก หวีด 99", ("หวีด", stretch.MAX_SECONDS, "")),
    ],
)
def test_parse_tag(content, expected):
    assert classify_tag(content) == ("stretch", expected)


def test_misspelt_style_is_understood():
    assert classify_tag("ลาก เอี๊ยด 1 ขี้น") == ("stretch", ("เอี๊ยด", 1.0, "rise"))
    assert classify_tag("ลาก บรื้น 2 สั้น") == ("stretch", ("บรื้น", 2.0, "vib"))
    assert stretch.unknown_style("ลาก เอี๊ยด 1 ขี้น") is None


def test_unknown_style_still_holds_the_word():
    assert classify_tag("ลาก บรื้น 2 ยาวๆ") == ("stretch", ("บรื้น", 2.0, ""))
    assert stretch.unknown_style("ลาก บรื้น 2 ยาวๆ") == "ยาวๆ"


def test_tag_alone_in_a_sentence_is_spoken():
    calls = []
    out = stretch.synthesize("[ลาก:เอี๊ยด:1:rise]", lambda t: calls.append(t) or _word_audio(0.4), SR)
    assert calls == ["เอี๊ยด"] and 0.9 < len(out) / SR < 1.1


@pytest.mark.parametrize("content", ["ลากยาว", "ลาก", "ลาก เสียง ยาว ยาว"])
def test_not_a_stretch_tag(content):
    assert classify_tag(content)[0] != "stretch"


def test_tag_stays_inside_sentence_and_becomes_marker():
    segs = split_script("รถคันนั้นวิ่งผ่านหน้าบ้านไปอย่างเร็ว [ลาก บรื้นนน 2 สั่น] แล้วก็หายไปในความมืด")
    assert len(segs) == 1
    tts = normalize_for_tts(segs[0].text)
    assert "[ลาก:บรื้น:2:vib]" in tts
    assert ignored_tags(segs[0].text) == []
    assert stretch.split_pieces(tts) == [
        ("text", "รถคันนั้นวิ่งผ่านหน้าบ้านไปอย่างเร็ว"),
        ("stretch", "บรื้น", 2.0, "vib"),
        ("text", "แล้วก็หายไปในความมืด"),
    ]


def test_vowel_part_for_diphthongs():
    assert stretch.vowel_part("เอี๊ยด") == "first"
    assert stretch.vowel_part("เฮือก") == "first"
    assert stretch.vowel_part("ตัว") == "first"
    assert stretch.vowel_part("บรื้น") == "auto"


def test_synthesize_without_tag_is_one_call():
    calls = []
    out = stretch.synthesize("สวัสดีครับ", lambda t: calls.append(t) or np.ones(10, np.float32), SR)
    assert calls == ["สวัสดีครับ"] and len(out) == 10


def test_synthesize_with_tag_generates_word_alone_and_holds_it():
    calls = []

    def synth(text):
        calls.append(text)
        return _word_audio(0.5)

    out = stretch.synthesize("ประตูเปิดออก [ลาก:เอี๊ยด:2:rise]", synth, SR)
    assert calls == ["ประตูเปิดออก", "เอี๊ยด"]
    # sentence (~0.5 s) + gap + held word (~2 s)
    assert 2.3 < len(out) / SR < 2.8
    assert np.isfinite(out).all() and np.abs(out).max() <= 1.0


@pytest.mark.parametrize("method", ["psola", "world", "grains"])
@pytest.mark.parametrize("style", ["", "vib", "rise", "fall"])
def test_stretch_word_reaches_target_length(style, method):
    if method == "world":
        pytest.importorskip("pyworld")
    y = _word_audio(0.5)
    out = stretch.stretch_word(y, SR, 2.0, style=style, method=method)
    assert abs(len(out) / SR - 2.0) < 0.1
    assert np.isfinite(out).all()
    # the consonant at the start is the model's own audio, untouched
    assert np.allclose(out[: int(SR * 0.05)], y[: int(SR * 0.05)])


def test_fallback_without_pyworld_reaches_target_length():
    y = _word_audio(0.5)
    out = stretch._stretch_wsola(y, SR, 2.0, "auto")
    assert abs(len(out) / SR - 2.0) < 0.1 and np.isfinite(out).all()


@pytest.mark.parametrize("f0", [95.0, 124.0, 210.0])
def test_period_ignores_vowel_formant(f0):
    # strong 3rd harmonic (a formant near 3*f0) fooled plain autocorrelation
    t = np.arange(int(SR * 0.2)) / SR
    y = 0.3 * np.sin(2 * np.pi * f0 * t) + 0.8 * np.sin(2 * np.pi * 3 * f0 * t) + 0.2 * np.sin(2 * np.pi * 5 * f0 * t)
    assert abs(SR / stretch._period(y, SR) - f0) / f0 < 0.03


def test_psola_rise_raises_pitch():
    y = _word_audio(0.5, f0=120.0)
    out = stretch.stretch_word(y, SR, 2.0, style="rise", method="psola")
    end = out[int(SR * 1.6):int(SR * 1.8)]
    f_end = SR / stretch._period(end, SR)
    assert f_end > 120.0 * 2 ** (2.5 / 12)


def test_main_sound_drops_click_before_word():
    click = np.zeros(int(SR * 0.4), np.float32)
    click[:int(SR * 0.05)] = 0.3
    y = np.concatenate([click, _word_audio(0.5)])
    assert len(stretch._main_sound(y, SR)) / SR < 0.6


def test_vowel_found_in_steady_part():
    a, b = stretch.find_vowel(_word_audio(0.6), SR)
    assert 0.07 <= a and b <= 0.52 and b - a >= 0.1


def test_short_target_leaves_word_alone():
    y = _word_audio(0.5)
    assert stretch.stretch_word(y, SR, 0.3) is not None
    assert len(stretch.stretch_word(y, SR, 0.3)) == len(y)
