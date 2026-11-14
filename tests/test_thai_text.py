import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

from thai_text import normalize_for_tts, split_script, split_paragraph  # noqa: E402

LONG = (
    "สวัสดีครับท่านผู้ฟังทุกท่าน วันนี้เราจะมาคุยกันเรื่องดวงชะตาประจำเดือนพฤศจิกายน "
    "ซึ่งเป็นเดือนที่มีดาวพฤหัสโคจรเข้าสู่ราศีใหม่ ทำให้หลายราศีได้รับผลกระทบ "
) * 20


def test_long_thai_without_punctuation_is_split():
    segs = split_script(LONG)
    assert len(segs) > 10
    assert all(len(s.text) <= 220 for s in segs)
    # nothing lost
    joined = "".join(s.text.replace(" ", "") for s in segs)
    assert joined == LONG.replace(" ", "")


def test_no_word_cut_in_spaceless_text():
    text = "ดวงชะตาของท่านในเดือนนี้" * 20  # no spaces at all
    parts = split_paragraph(text, target_chars=60, max_chars=80)
    assert len(parts) > 1
    for t, _ in parts:
        assert len(t) <= 80
    from pythainlp.tokenize import word_tokenize
    bounds, pos = set(), 0
    for w in word_tokenize(text, engine="newmm"):
        pos += len(w)
        bounds.add(pos)
    pos = 0
    for t, _ in parts:  # every cut point is a word boundary
        pos += len(t)
        assert pos in bounds


def test_abbreviation_not_split():
    from thai_text import _split_sentences
    units = _split_sentences("ในปี พ.ศ. 2569 ดร. สมชาย บอกว่าดี. แล้วเราก็ไปต่อครับ.")
    assert [u.text for u in units] == ["ในปี พ.ศ. 2569 ดร. สมชาย บอกว่าดี.", "แล้วเราก็ไปต่อครับ."]


def test_english_phrase_kept_together():
    segs = split_paragraph(("ทดสอบ Tarot AI Podcast ตอนแรก " * 12).strip(), 60, 90)
    assert all("Tarot AI Podcast" in t or "Tarot" not in t for t, _ in segs)


def test_paragraph_and_section_pauses():
    segs = split_script("ย่อหน้าแรกนะครับ\n\nย่อหน้าที่สองนะครับ\n---\n# ช่วงสอง\nช่วงที่สองครับ")
    assert [s.pause for s in segs] == ["paragraph", "section", "paragraph"]
    assert segs[2].section == 1
    assert "ช่วงสอง" not in " ".join(s.text for s in segs)


def test_normalize_numbers_and_abbrev():
    assert normalize_for_tts("พ.ศ. 2569") == "พุทธศักราช สองพันห้าร้อยหกสิบเก้า"
    assert normalize_for_tts("ลด 15%") == "ลด สิบห้า เปอร์เซ็นต์"
    assert normalize_for_tts("ราคา 1,500 บาท") == "ราคา หนึ่งพันห้าร้อย บาท"
    assert normalize_for_tts("3.5 เท่า") == "สามจุดห้า เท่า"
    assert normalize_for_tts("เวลา 10.30 น.") == "เวลา สิบนาฬิกาสามสิบนาที"
    assert normalize_for_tts("โทร 0812345678") == "โทร ศูนย์แปดหนึ่งสองสามสี่ห้าหกเจ็ดแปด"
    assert normalize_for_tts("๒๕๖๙") == "สองพันห้าร้อยหกสิบเก้า"
    assert normalize_for_tts("วันที่ 1-3") == "วันที่ หนึ่ง ถึง สาม"


def test_mai_yamok_and_dictionary():
    assert normalize_for_tts("ดีๆ นะ") == "ดีดี นะ"
    assert normalize_for_tts("ไปกรุงเทพฯ ฯลฯ") == "ไปกรุงเทพ และอื่นอื่น"
    assert normalize_for_tts("ราศีตุลย์", {"ตุลย์": "ตุน"}) == "ราศีตุน"


# ---------------------------------------------------------------- tags
def test_sound_tags_survive_normalization():
    assert normalize_for_tts("[laughter] ตลกมาก") == "[laughter] ตลกมาก"
    assert normalize_for_tts("จริงเหรอ [เอ๊ะ] ไม่เคยรู้") == "จริงเหรอ [question-ei] ไม่เคยรู้"
    assert normalize_for_tts("ราคา 20% [หัวเราะ]") == "ราคา ยี่สิบ เปอร์เซ็นต์ [laughter]"
    assert normalize_for_tts("[B EY1 S] guitar") == "[B EY1 S] guitar"
    # control tags left in an edited sentence are dropped, not read aloud
    assert normalize_for_tts("[ตื่นเต้น]ไปกันเลย") == "ไปกันเลย"


def test_mood_speed_pause_tags():
    script = (
        "ในปี พ.ศ. 2310 กรุงศรีอยุธยาถูกล้อม [จริงจัง] และแล้วคืนนั้นก็มาถึง [หยุด 2] "
        "[กระซิบ][ช้า] ไม่มีใครรู้เลย [ปกติ] แต่เรื่องยังไม่จบ [หัวเราะ]\n\n"
        "ย่อหน้าใหม่กลับมาเป็นปกติ"
    )
    segs = split_script(script)
    got = [(s.text, s.mood, s.speed, s.extra_pause, s.pause) for s in segs]
    assert got == [
        ("ในปี พ.ศ. 2310 กรุงศรีอยุธยาถูกล้อม", None, 1.0, 0.0, "clause"),
        ("และแล้วคืนนั้นก็มาถึง", "จริงจัง", 1.0, 2.0, "clause"),
        ("ไม่มีใครรู้เลย", "กระซิบ", 0.88, 0.0, "clause"),
        ("แต่เรื่องยังไม่จบ [หัวเราะ]", None, 1.0, 0.0, "paragraph"),
        ("ย่อหน้าใหม่กลับมาเป็นปกติ", None, 1.0, 0.0, "paragraph"),
    ]


def test_mood_resets_each_paragraph_and_tag_only_paragraph():
    segs = split_script("[ตื่นเต้น] สนุกมากครับ\n\nต่อไปปกติ\n\n[หยุด 3]\n\nจบ")
    assert [s.mood for s in segs] == ["ตื่นเต้น", None, None]
    assert segs[1].extra_pause == 3.0


def test_section_titles():
    segs = split_script("# เปิดเรื่อง\nสวัสดีครับ\n---\nช่วงไม่มีชื่อ\n\n# ช่วงสาม\nจบ")
    assert [(s.section, s.section_title) for s in segs] == [(0, "เปิดเรื่อง"), (1, ""), (2, "ช่วงสาม")]


def test_cuts_prefer_line_ends_over_mid_sentence():
    # one sentence per line, no blank lines (how most AI-written scripts look)
    lines = [
        "ตอนที่ซุนฟื้นตัว เขาได้ข่าวว่า ปูยี จักรพรรดิองค์สุดท้ายของราชวงศ์ชิง ที่เขาหวังจะไปรับใช้ ได้สละบัลลังก์ไปแล้วหลายสัปดาห์",
        "ราชวงศ์ล่ม สาธารณรัฐเกิด ส่วนเด็กคนนี้ ... โดนตัดอวัยวะเรียบร้อย แต่ไม่มีนายให้รับใช้แล้ว",
        "นักเขียนที่บันทึกชีวิตเขา เล่าว่าซุนรู้สึกเหมือนชีวิตเล่นตลกกับเขา ผมว่าประโยคนี้สรุปเรื่องนี้ได้ทั้งเรื่องเลยครับ",
        "แต่ประวัติศาสตร์มันซับซ้อนกว่านั้นนิดนึง เพราะปูยีไม่ได้ถูกไล่ออกจากวังทันที",
    ]
    segs = split_script("\n".join(lines))
    for s in segs:  # every chunk ends exactly where a line ends
        assert any(s.text.endswith(l) for l in lines), s.text
    assert all(s.pause in ("sentence", "paragraph") for s in segs)


def test_ellipsis_is_not_a_sentence_end():
    from thai_text import _split_sentences
    units = _split_sentences("ซุนเล่าว่าบางวันปูยีอารมณ์ดี แต่บางวัน ... ทำอะไรก็ผิดไปหมด")
    assert len(units) == 1


def test_tag_only_line_is_not_mid_sentence():
    segs = split_script("ผลคือล้มหน้าคะมำลงบนพื้นอิฐ [หัวเราะ]\n[หยุด 1] [ช้า]\nนี่คือเรื่องขำในมุมคนสั่ง")
    assert segs[0].pause == "sentence" and segs[0].extra_pause == 1.0
    assert segs[1].speed == 0.88


def test_dictionary_replaces_whole_words_only():
    d = {"เขา": "เค้า"}
    assert normalize_for_tts("หลังสละบัลลังก์ เขายังอยู่ในวัง", d) == "หลังสละบัลลังก์ เค้ายังอยู่ในวัง"
    assert normalize_for_tts("เขาไปเที่ยวภูเขา เขาวงกต", d) == "เค้าไปเที่ยวภูเขา เขาวงกต"
    # keys with dots still work anywhere
    assert normalize_for_tts("ปี พ.ศ.2569") == "ปี พุทธศักราชสองพันห้าร้อยหกสิบเก้า"


def test_stage_directions_are_never_read_aloud():
    from thai_text import classify_tag, ignored_tags
    assert classify_tag("เว้น 2 วินาที") == ("pause", 2.0)
    assert classify_tag("เว้นจังหวะ") == ("pause", 1.0)
    assert classify_tag("เสียงเงียบ ลมหายใจ แล้วพูดช้าๆ") == ("pause", 1.0)
    assert classify_tag("ยิ้มมุมปากแล้วเล่าต่ออย่างมีลับลมคมใน")[0] == "ignore"
    assert classify_tag("B EY1 S") == ("raw", "B EY1 S")
    assert classify_tag("ลดเสียง") == ("mood", "ลดเสียง")
    assert normalize_for_tts("[ยิ้มมุมปากแล้วเล่าต่ออย่างมีลับลมคมใน] แล้วเขาก็หายไป") == "แล้วเขาก็หายไป"
    assert ignored_tags("[ยิ้มมุมปากแล้วเล่าต่ออย่างมีลับลมคมใน] แล้วเขาก็หายไป") == ["[ยิ้มมุมปากแล้วเล่าต่ออย่างมีลับลมคมใน]"]
    segs = split_script("[เสียงเงียบ ลมหายใจ แล้วพูดช้าๆ]\nลองนึกภาพนะครับ\n[เว้น 2 วินาที] และพ่อทำแบบนั้น")
    assert [s.text for s in segs] == ["ลองนึกภาพนะครับ", "และพ่อทำแบบนั้น"]
    assert segs[0].extra_pause == 2.0


def test_crfcut_splits_long_lines_at_sentence_ends():
    import pytest
    from thai_text import crf_available

    if not crf_available():
        pytest.skip("python-crfsuite not installed")
    line = ("ปูยีไปอยู่เทียนจิน ต่อมาไปอยู่แมนจูกัว รัฐหุ่นเชิดภายใต้ญี่ปุ่น ส่วนซุนนั้น มีแหล่งข้อมูลที่เล่าไม่ตรงกัน "
            "ฉบับแรกบอกว่าเขาตามไปรับใช้ที่แมนจูกัว แล้วเจอช่วงชีวิตที่ไม่มีความสุขนัก อีกฉบับบอกว่า หลังไฟไหม้ปี 1923 อาชีพเขาก็จบ")
    segs = split_script(line)
    assert len(segs) >= 2
    assert segs[0].text.endswith(("ญี่ปุ่น", "ไม่ตรงกัน", "ความสุขนัก"))


def test_voice_tags_pick_a_voice_per_paragraph():
    from thai_text import classify_tag
    assert classify_tag("เสียง V05") == ("voice", "V05")
    assert classify_tag("เสียง: Aroon2") == ("voice", "Aroon2")
    assert classify_tag("เสียงหลัก") == ("voice", "")
    assert classify_tag("เสียงเงียบ ลมหายใจ") == ("pause", 1.0)  # stage direction, not a voice or mood
    assert classify_tag("เสียง เงียบ") == ("pause", 1.0)
    assert classify_tag("เสียงแหบ") == ("mood", "เสียงแหบ")  # no space after เสียง: still a mood name
    script = (
        "[ลึกลับ] ผู้เล่าเปิดเรื่อง\n\n"
        "ยายพูดว่า [เสียง V05][เศร้า] หลานเอ๊ย [ช้า] ยายเหนื่อยแล้ว [ปกติ] กลับบ้านเถอะ [เสียงหลัก] ผู้เล่าเล่าต่อ\n\n"
        "[เสียง V10] ตาพูดบ้าง\n\n"
        "ย่อหน้าใหม่"
    )
    got = [(s.text, s.voice, s.mood, s.speed) for s in split_script(script)]
    assert got == [
        ("ผู้เล่าเปิดเรื่อง", None, "ลึกลับ", 1.0),
        ("ยายพูดว่า", None, None, 1.0),
        ("หลานเอ๊ย", "V05", "เศร้า", 1.0),
        ("ยายเหนื่อยแล้ว", "V05", "เศร้า", 0.88),
        ("กลับบ้านเถอะ", "V05", None, 1.0),  # [ปกติ] resets mood and speed, not the voice
        ("ผู้เล่าเล่าต่อ", None, None, 1.0),
        ("ตาพูดบ้าง", "V10", None, 1.0),
        ("ย่อหน้าใหม่", None, None, 1.0),  # a new paragraph goes back to the episode's voice
    ]


def test_mai_yamok_repeats_only_the_word_before_it():
    import pytest

    pytest.importorskip("pythainlp")
    cases = {
        "ค่อยๆ พูด": "ค่อยค่อย พูด",
        "ค่อย ๆ พูด": "ค่อยค่อย พูด",
        # dictionary phrases that contain ๆ used to be repeated as a whole
        "ไปๆ มาๆ ก็เลยเลิกกัน": "ไปไป มามา ก็เลยเลิกกัน",
        "ไปๆมาๆก็เลิกกัน": "ไปไปมามาก็เลิกกัน",
        "นานๆ ครั้ง": "นานนาน ครั้ง",
        "กลางวันแสกๆ": "กลางวันแสกแสก",
        "กล่าวลอยๆ": "กล่าวลอยลอย",
        "ก้มๆเงยๆ": "ก้มก้มเงยเงย",
        # a long compound before ๆ: only its last part
        "คนเก่าคนแก่ๆ": "คนเก่าคนแก่คนแก่",
        # short dictionary words stay whole
        "เขานั่งรอทุกวันๆ": "เขานั่งรอทุกวันทุกวัน",
        "ผู้ใหญ่ๆ": "ผู้ใหญ่ผู้ใหญ่",
        # short compound ending in an intensifier: double only the intensifier
        "เจอมากับตัวจริงๆ ฟังจบแล้ว": "เจอมากับตัวจริงจริง ฟังจบแล้ว",
        "อยู่ดีๆ ก็หายไป": "อยู่ดีดี ก็หายไป",
        "เด็กเล็กๆ": "เด็กเล็กเล็ก",
        "ของจริงๆ": "ของจริงจริง",
        "พอดีๆ": "พอดีพอดี",
        "ปีก่อนๆ": "ปีก่อนปีก่อน",
        "อยู่บ้านเก่าๆ กับนายผู้หญิง": "อยู่บ้านเก่าเก่า กับนายผู้หญิง",
        "เสื้อสีขาวๆ": "เสื้อสีขาวขาว",
        "ฝนตกปรอยๆในวังเงียบ": "ฝนตกปรอยปรอยในวังเงียบ",
        "[หัวเราะ] ดีๆ ครับ": "[laughter] ดีดี ครับ",
        "ๆ เริ่มต้น": "เริ่มต้น",
    }
    for text, spoken in cases.items():
        assert normalize_for_tts(text) == spoken, text


# ---------------------------------------------------------------- Eleven v4-style English tags
def test_english_tags_match_the_old_thai_tags():
    from thai_text import classify_tag

    pairs = [("laughs", "หัวเราะ"), ("sighs", "ถอนหายใจ"), ("slowly", "ช้า"), ("rushed", "เร็ว"),
             ("very slowly", "ช้ามาก"), ("very fast", "เร็วมาก"), ("long pause", "หยุด 2"), ("pause", "หยุด"),
             ("normal", "ปกติ"), ("narrator", "เสียงหลัก"), ("voice V05", "เสียง V05"),
             ("drawn out บรื้น 2 shaky", "ลาก บรื้น 2 สั่น"), ("drawn out เอี๊ยด 2 rising", "ลาก เอี๊ยด 2 ขึ้น")]
    for en, th in pairs:
        assert classify_tag(en) == classify_tag(th), (en, th)
    assert classify_tag("Laughs") == ("sound", "laughter")
    assert classify_tag("pause 3") == ("pause", 3.0)
    assert classify_tag("short pause") == ("pause", 0.5)
    assert classify_tag("excited") == ("mood", "excited")
    assert classify_tag("ดีใจ") == ("mood", "ดีใจ")  # old scripts keep their mood names


def test_v4_only_tags_are_skipped_not_read():
    from thai_text import classify_tag, ignored_tags, normalize_for_tts

    for t in ("footsteps", "thunder rumbling", "British accent", "pirate voice"):
        assert classify_tag(t)[0] == "ignore", t
    text = "แล้วก็ [footsteps] เงียบ"
    assert ignored_tags(text) == ["[footsteps]"]
    assert "footsteps" not in normalize_for_tts(text)


def test_combined_tags_apply_each_part():
    from thai_text import split_script, normalize_for_tts

    segs = split_script("[voice V05, sad] หลานเอ๊ย ยายรอมานานแล้ว [sighs, slowly] ยายเหนื่อยเหลือเกิน", 150, 220, 8)
    assert segs[0].voice == "V05" and segs[0].mood == "sad" and segs[0].speed == 1.0
    assert segs[-1].speed == 0.88 and segs[-1].voice == "V05" and segs[-1].mood == "sad"
    assert "[ลาก:เฮ้อ:1:fall]" in normalize_for_tts(segs[-1].text)


def test_bare_drawn_out_holds_the_next_word():
    from thai_text import normalize_for_tts

    assert normalize_for_tts("ระฆังดัง [drawn out 2.5] หง่างงง แล้วเงียบ") == "ระฆังดัง [ลาก:หง่าง:2.5:] แล้วเงียบ"
    assert normalize_for_tts("รถผ่าน [drawn out shaky] บรื้น ไป") == "รถผ่าน [ลาก:บรื้น:1.8:vib] ไป"
    assert normalize_for_tts("ไม่มีคำ [drawn out]") == "ไม่มีคำ"


def test_mood_tag_finds_a_thai_or_english_clip():
    from tag_catalog import mood_candidates

    assert mood_candidates("excited") == ["excited", "ตื่นเต้น", "ดีใจ"]
    assert mood_candidates("mad")[1:] == ["angry", "โกรธ"]
    assert mood_candidates("ดีใจ") == ["ดีใจ", "happy"]
    assert mood_candidates("ไม่มีในรายการ") == ["ไม่มีในรายการ"]


def test_ju_ju_is_written_once_for_the_model():
    from thai_text import normalize_for_tts

    # the model doubles จู่ on its own; จู่จู่ came out as "จู่จู่ จู่จู่"
    for t in ("แล้วจู่ๆ ประตูก็เปิด", "แล้วจู่ ๆ ประตูก็เปิด", "แล้วจู่จู่ ประตูก็เปิด"):
        assert normalize_for_tts(t) == "แล้วจู่ ประตูก็เปิด", t
    assert normalize_for_tts("ค่อยๆ เดิน") == "ค่อยค่อย เดิน"  # other words unchanged


def test_sfx_between_sentence_and_drawn_out_word_keeps_order():
    """[explosion] before an inline-only tag must play before that tag, not after it."""
    import thai_text as tt

    tt.set_sfx_names({"explosion": "sx1", "thunder": "sx2"})
    try:
        segs = tt.split_script("แล้วเสียงหวอก็ดังขึ้น [explosion] [ลาก หวอ 3 ขึ้น] [หยุด 1]")
        assert [s.text for s in segs] == ["แล้วเสียงหวอก็ดังขึ้น", "[ลาก หวอ 3 ขึ้น]"]
        assert segs[0].sfx_after == ["sx1"] and segs[0].pause == "clause"
        assert segs[1].sfx_after == [] and segs[1].extra_pause == 1.0
        # tag written before the effect: stays in the sentence, effect after it
        segs = tt.split_script("แล้วเสียงหวอก็ดังขึ้น [ลาก หวอ 3 ขึ้น] [explosion]")
        assert [s.text for s in segs] == ["แล้วเสียงหวอก็ดังขึ้น [ลาก หวอ 3 ขึ้น]"] and segs[0].sfx_after == ["sx1"]
        # paragraph that starts with an effect then only a drawn-out word: not dropped
        segs = tt.split_script("[thunder] [ลาก หวอ 2]")
        assert [s.text for s in segs] == ["[ลาก หวอ 2]"] and segs[0].sfx_before == ["sx2"]
        # an inline sound inside a sentence is untouched
        assert [s.text for s in tt.split_script("เขาหัวเราะ [laughs] ไม่หยุด")] == ["เขาหัวเราะ [laughs] ไม่หยุด"]
    finally:
        tt.set_sfx_names({})



def test_sigh_is_read_as_drawn_out_heu_or_a_library_clip():
    """OmniVoice ignores its [sigh] token, so [sighs] is a falling "เฮ้อ" in the
    narrator's voice; a sound-effect clip named after the tag replaces it."""
    import thai_text as tt

    for tag in ("[sighs]", "[ถอนหายใจ]", "[sigh]"):
        assert tt.normalize_for_tts(f"ร้องไห้ {tag} ตั้งแต่นั้น") == "ร้องไห้ [ลาก:เฮ้อ:1:fall] ตั้งแต่นั้น"
    assert tt.normalize_for_tts("ขำ [laughs] มาก") == "ขำ [laughter] มาก"  # other reactions unchanged
    assert tt.sfx_name_problem("sighs") is None  # may be used as a clip name
    tt.set_sfx_names({"sighs": "c1"})
    try:
        segs = tt.split_script("ร้องไห้ [ถอนหายใจ] ตั้งแต่นั้นนายก็หายไป")
        assert [(s.text, s.sfx_after) for s in segs] == [("ร้องไห้", ["c1"]), ("ตั้งแต่นั้นนายก็หายไป", [])]
    finally:
        tt.set_sfx_names({})
