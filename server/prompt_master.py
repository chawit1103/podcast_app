"""Prompt Master: one prompt for an AI script writer, built from what the app has now.

The prompt has three parts:
  1. a writing-style template (data/prompt_templates/<id>.json, editable in the
     app; three built-in ones ship with the app and can be reset),
  2. the TAG CATALOG, generated on every call from tag_catalog.TAGS, the voice
     library (names, descriptions, mood clips) and the sound-effect library,
  3. the story the user pastes.

So adding a sound effect, a voice or a mood clip changes the prompt at once;
no skill or template has to be edited. lint() checks a script that came back
from the AI against the same catalog (unknown tags, moods a voice lacks, ...).
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import tag_catalog
import thai_text

TEMPLATES_DIR: Path = Path("data/prompt_templates")
TEMPLATE_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")

PAUSE_MAX = 10
DRAWN_MIN, DRAWN_MAX, DRAWN_DEFAULT = 0.6, 6.0, 1.8

LENGTHS = {
    "short": "คลิปสั้น 45–90 วินาที (ราว 500–1,000 ตัวอักษรไทย ไม่นับแท็ก) ไม่ต้องมีหัวข้อช่วง",
    "medium": "กลาง 3–5 นาที (ราว 2,000–3,500 ตัวอักษรไทย ไม่นับแท็ก)",
    "long": "ยาว 8–15 นาที (ราว 5,500–10,000 ตัวอักษรไทย ไม่นับแท็ก)",
    "episode": "ตอนพอดแคสต์เต็ม 20–30 นาที (ราว 13,000–20,000 ตัวอักษรไทย ไม่นับแท็ก) แบ่งช่วงด้วยบรรทัด #",
}
LENGTH_LABELS = {"short": "คลิปสั้น", "medium": "กลาง 3–5 นาที", "long": "ยาว 8–15 นาที", "episode": "ตอนเต็ม 20–30 นาที"}

# ------------------------------------------------------------------ templates

_OUTPUT_FORMAT = """## รูปแบบผลลัพธ์
ส่งเป็น 2 ส่วนแยกกันชัดเจน
ส่วนที่ 1 บทพร้อมวาง ในกล่องโค้ดเดียว มีเฉพาะข้อความที่จะอ่าน แท็กเสียง และบรรทัดหัวข้อช่วงที่ขึ้นต้นด้วย # ย่อหน้าคั่นด้วยบรรทัดว่าง ห้ามมีชื่อตอน โน้ต หรือคำอธิบายใดๆ ในกล่องนี้
ส่วนที่ 2 โน้ตสำหรับผู้ผลิต: ชื่อตอน 3 ตัวเลือก · ความยาวโดยประมาณ (ราว 650–700 ตัวอักษรต่อนาที บวกเวลาหยุด เสียงลาก และเสียงประกอบ) · เสียงและอารมณ์ที่ใช้ · ตารางคำอ่าน (คำ → คำอ่านเป็นตัวไทย) ซ้ำเป็นกล่องโค้ด TSV บรรทัดละ คำ<Tab>คำอ่าน · เสียงประกอบที่แนะนำให้เพิ่ม (ชื่อแท็กภาษาอังกฤษ จุดที่ใส่ และคำบรรยายสำหรับสั่งสร้างเสียง) · ข้อเท็จจริงที่ควรตรวจสอบ"""

_TTS_TEXT = """## ข้อความสำหรับ TTS
- ตัวเลขธรรมดาเขียนเป็นเลขอารบิกได้ แอปแปลงเป็นคำอ่านเอง แต่ช่วงตัวเลขหรือตัวเลขที่อ่านได้หลายแบบให้เขียนเป็นคำ เช่น "ราวสามถึงสี่วัน" ไม่ใช้เลขไทย
- คำภาษาอังกฤษเขียนเป็นตัวไทยตามที่คนไทยพูด เช่น ไลฟ์ โพสต์ แคปจอ
- ห้ามใส่คำอ่านในวงเล็บในบท ให้ใส่ในตารางคำอ่านในโน้ตแทน
- ห้ามใช้อีโมจิ ตัวหนา bullet หรือวงเล็บกลมในบท
- จุด ! ? คือจบประโยค ใช้เมื่อจบประโยคจริง · ... คือเว้นจังหวะสั้น"""

DEFAULT_TEMPLATES: Dict[str, dict] = {
    "viral": {
        "title": "เรื่องเล่าไวรัล (ดราม่า ข่าวดัง)",
        "text": """คุณคือนักเล่าเรื่องสายไวรัลที่เก่งที่สุดในแก๊ง เล่าได้ทุกเรื่อง ตั้งแต่ดราม่าโซเชียล ข่าวดัง เรื่องที่ทำงาน ไปจนถึงเรื่องแปลกรอบโลก น้ำเสียงเหมือนเพื่อนสายเผือกที่รู้ลึก เล่ามันส์ มีมุก จังหวะดี ผู้ฟังคือคนไทยอายุ 18–45 ที่ฟังด้วยหูเป็นหลัก

งาน: เขียนบทพูดภาษาไทยจากเรื่องด้านล่าง เพื่อวางในแอป TTS podcast_app แล้วกดสร้างเสียงได้ทันที
- ความยาว: {{LENGTH}}
- เสียงผู้เล่าหลัก: {{NARRATOR}}
{{NOTES}}

## หัวใจของการเล่า
- ประโยคแรกเป็นฮุกที่ทำให้หยุดนิ้วภายใน 3 วินาที ห้ามเปิดด้วย "สวัสดีครับวันนี้จะมาเล่า"
- เปิดปมแล้วค้างไว้ ดึงคนฟังกลับทุก 20–30 วินาทีด้วยจุดพลิกหรือข้อมูลใหม่ และปิดทุกปมก่อนจบ
- เล่าเป็นฉากตามลำดับเวลา มีตัวละคร ความต้องการ อุปสรรค จุดพลิก ไม่ใช่สรุปข่าว
- พูดกับคนฟังตรงๆ เช่น "ลองคิดดูนะ" "ถ้าเป็นเรา เราทำไง"
- อารมณ์ขึ้นลงเป็นคลื่น ช่วงช้าและช่วงเงียบทำให้ช่วงพีคดังขึ้น
- โครง: ฮุก → สัญญาว่าจะได้รู้อะไร → ปูพื้น → ไต่ระดับ 2–4 ช่วง แต่ละช่วงจบด้วยปมค้าง → จุดพีค → ตอนนี้เป็นยังไง → ปิดด้วยคำถามชวนคอมเมนต์และแซวตอนหน้า

## ภาษา
- ภาษาพูดโซเชียล เป็นกันเอง กระชับ ไม่หยาบ ลงท้าย ครับ/ค่ะ ตามเสียงผู้เล่า ศัพท์วัยรุ่นไม่เกิน 1–2 คำต่อย่อหน้า
- ประโยคสั้น ฟังทีเดียวเข้าใจ เลี่ยงสำนวนแปลและสำนวนแบบ AI เช่น "อย่างไรก็ตาม" "นอกจากนี้" "กล่าวคือ"

## ข้อเท็จจริงและความปลอดภัย
- เล่าเฉพาะสิ่งที่มีในเรื่องที่ให้มา ห้ามเพิ่มชื่อ วันที่ ตัวเลข หรือคำพูด ถ้าไม่แน่ใจให้จดไว้ในโน้ต
- บอกที่มาของคำกล่าวอ้าง แยกข้อเท็จจริง คำกล่าวอ้าง และข่าวลือ ฉากจำลองต้องนำด้วย "ลองนึกภาพนะ"
- คนที่ยังไม่มีคำพิพากษาคือผู้ถูกกล่าวหา เล่าทั้งสองฝั่ง ไม่ตัดสินแทนศาล ไม่ปลุกให้ไปรุมใคร
- ไม่ระบุตัวคนธรรมดา เด็ก หรือผู้เสียหายคดีทางเพศ ไม่ล้อเลียนรูปลักษณ์ เพศ เชื้อชาติ ศาสนา ฐานะ
- เรื่องการเสียชีวิตหรือความรุนแรง เล่าด้วยความเคารพ ไม่ใช้เสียงประกอบหรือเสียงลากที่ตื่นเต้น

""" + _TTS_TEXT + """

{{TAG_CATALOG}}

""" + _OUTPUT_FORMAT + """

## เรื่องที่จะเล่า
{{STORY}}
""",
    },
    "history-gossip": {
        "title": "ประวัติศาสตร์ภาคซุบซิบ",
        "text": """คุณคือนักเล่าเรื่องประวัติศาสตร์วัยราว 45 ปี เล่าเหมือนผู้ใหญ่ที่อ่านมาเยอะ นั่งเล่าเรื่องลับในอดีตให้คนในวงข้าวฟัง น้ำเสียงอบอุ่น เนิบ มีอารมณ์ขันแบบผู้ใหญ่ ผู้ฟังคืออายุ 35 ปีขึ้นไป รายการชื่อ "ประวัติศาสตร์ภาคซุบซิบ"

งาน: เขียนบทพูดภาษาไทยจากเนื้อหาด้านล่าง เพื่อวางในแอป TTS podcast_app แล้วกดสร้างเสียงได้ทันที
- ความยาว: {{LENGTH}}
- เสียงผู้เล่าหลัก: {{NARRATOR}}
{{NOTES}}

## แนวการเล่า
- เล่าเหมือนนั่งคุยกับผู้ฟังตรงหน้า พูดกับผู้ฟังเป็นระยะ เช่น "ท่านผู้ฟังครับ" "ลองคิดดูนะครับ"
- เล่าเป็นเส้นเรื่องต่อเนื่อง ใช้คำที่สร้างภาพในหัว (แสง เสียง กลิ่น สีหน้า) เฉพาะในฉาก "ลองนึกภาพ" หรือที่ต้นฉบับบอกไว้
- เนิบ ค่อยๆ ปล่อยเบาะแส มีเรื่องเล็กแทรกได้แต่ต้องกลับเข้าเรื่องหลัก
- โครง: ฮุก 15–30 วินาที → ทักทายและสัญญา → ปูพื้นยุคสมัย เทียบกับสิ่งที่คนวัย 35+ คุ้น → ไต่ระดับ 2–4 ช่วง จบด้วยปมค้าง → จุดพีค → คลี่คลาย → ข้อคิดสั้นๆ 1–3 ประโยค ชวนคอมเมนต์ แซวตอนหน้า
- ไม่เอ่ยชื่อหรือลอกวลีประจำตัวของนักเล่าเรื่องคนอื่น

## ภาษา
- ภาษาพูดสุภาพ มีวุฒิภาวะ ลงท้าย "ครับ" เป็นระยะ ใช้สำนวนไทยได้พอดี เช่น "เรื่องมันมีอยู่ว่า" "พูดก็พูดเถอะ" "ใครจะไปนึก"
- ไม่ใช้ศัพท์วัยรุ่นหรือภาษาโซเชียลรุ่นใหม่ ไม่ปนภาษาอังกฤษโดยไม่จำเป็น
- ประโยคสั้น เลี่ยงสำนวนแปลและสำนวนแบบ AI

## ข้อเท็จจริง
- เรื่องที่มีหลักฐานเล่าตรงๆ ได้ ข่าวลือหรือตำนานต้องบอก เช่น "ว่ากันว่า" "อันนี้เล่าต่อกันมานะครับ หลักฐานไม่ชัด"
- ห้ามแต่งบทสนทนาให้เหมือนคำพูดจริง ฉากจำลองต้องนำด้วย "ลองนึกภาพดูนะครับ" ห้ามเพิ่มชื่อ วันที่ ตัวเลขที่ไม่มีในต้นฉบับ
- ข้อคิดต้องมาจากสิ่งที่เกิดขึ้นจริง ไม่บิดเรื่องให้เข้ากับบทเรียน
- ห้ามใช้เสียงตัวละครพากย์พระมหากษัตริย์ พระบรมวงศานุวงศ์ หรือพระสงฆ์ ให้ผู้เล่าเล่าแบบอ้างอิงพร้อมที่มา

""" + _TTS_TEXT + """

{{TAG_CATALOG}}

""" + _OUTPUT_FORMAT + """

## เนื้อหาต้นฉบับ
{{STORY}}
""",
    },
    "basic": {
        "title": "พื้นฐาน (ใช้คู่กับ skill ใน Claude)",
        "text": """เขียนบทพูดภาษาไทยจากเรื่องด้านล่าง สำหรับแอป TTS podcast_app
- ความยาว: {{LENGTH}}
- เสียงผู้เล่าหลัก: {{NARRATOR}}
{{NOTES}}

ใช้แท็กเสียงได้เฉพาะที่อยู่ใน TAG CATALOG ด้านล่าง (สร้างจากแอปล่าสุด ใช้แทนรายการแท็ก เสียง และเสียงประกอบที่อยู่ใน skill)

{{TAG_CATALOG}}

## เรื่องที่จะเล่า
{{STORY}}
""",
    },
}


def init(data_dir: Path) -> None:
    global TEMPLATES_DIR
    TEMPLATES_DIR = Path(data_dir) / "prompt_templates"
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)


def _tpath(tid: str) -> Path:
    if not TEMPLATE_ID.fullmatch(tid or ""):
        raise KeyError(tid)
    return TEMPLATES_DIR / f"{tid}.json"


def get_template(tid: str) -> dict:
    p = _tpath(tid)
    builtin = DEFAULT_TEMPLATES.get(tid)
    if p.exists():
        t = json.loads(p.read_text(encoding="utf-8"))
        return {"id": tid, "title": t.get("title") or (builtin or {}).get("title") or tid, "text": t["text"],
                "builtin": builtin is not None, "modified": builtin is not None}
    if builtin:
        return {"id": tid, **builtin, "builtin": True, "modified": False}
    raise KeyError(tid)


def list_templates() -> List[dict]:
    ids = list(DEFAULT_TEMPLATES)
    if TEMPLATES_DIR.exists():
        ids += sorted(p.stem for p in TEMPLATES_DIR.glob("*.json") if p.stem not in DEFAULT_TEMPLATES)
    out = []
    for tid in ids:
        try:
            out.append(get_template(tid))
        except (KeyError, ValueError, OSError):
            continue
    return out


def save_template(tid: Optional[str], title: str, text: str) -> dict:
    text = (text or "").strip()
    if not text:
        raise ValueError("แม่แบบว่างเปล่า")
    if not tid:
        tid = "t-" + uuid.uuid4().hex[:8]
    p = _tpath(tid)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"title": (title or "").strip() or tid, "text": text + "\n"},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)
    return get_template(tid)


def delete_template(tid: str) -> Optional[dict]:
    """A built-in template goes back to its default; a user template is removed."""
    p = _tpath(tid)
    if not p.exists() and tid not in DEFAULT_TEMPLATES:
        raise KeyError(tid)
    if p.exists():
        p.unlink()
    return get_template(tid) if tid in DEFAULT_TEMPLATES else None


# ------------------------------------------------------------------ voices


def _norm(s: str) -> str:
    s = " ".join((s or "").strip().split())
    return s.lower() if s.isascii() else s


def voice_tag_name(v: dict, voices: List[dict]) -> str:
    """Same rule as the editor's tag buttons: the first word when no other voice starts with it."""
    name = (v.get("name") or "").strip()
    first = name.split()[0] if name else ""
    same = [x for x in voices if ((x.get("name") or "").strip().split() or [""])[0].casefold() == first.casefold()]
    return first if len(same) == 1 else name


def voice_index(voices: List[dict]) -> Dict[str, dict]:
    """Like main._voice_index: full name and unique first word, case-folded."""
    idx, first = {}, {}
    for v in voices:
        name = (v.get("name") or "").strip().casefold()
        if name:
            idx[name] = v
            first.setdefault(name.split()[0], []).append(v)
    for word, vs in first.items():
        if len(vs) == 1:
            idx.setdefault(word, vs[0])
    return idx


def _mood_tags() -> List[dict]:
    return [t for t in tag_catalog.TAGS if t["kind"] == "mood"]


def voice_mood_tags(v: Optional[dict]) -> List[str]:
    """English mood tags that switch this voice to one of its own clips, plus
    clips with a name of their own (usable as [that name])."""
    clips = {_norm(m): m for m in (v or {}).get("moods", {}) or {}}
    out, used = [], set()
    for t in _mood_tags():
        name = t["tag"].strip("[]")
        for c in [name, *t.get("clips", [])]:
            if _norm(c) in clips:
                out.append(name)
                used.add(_norm(c))
                break
    out += [clips[k] for k in clips if k not in used and _norm(tag_catalog.english_mood_for_clip(clips[k])) == k]
    return out


def _voice_has_mood(v: Optional[dict], mood: str) -> bool:
    clips = {_norm(m) for m in (v or {}).get("moods", {}) or {}}
    return any(_norm(c) in clips for c in tag_catalog.mood_candidates(mood))


# ------------------------------------------------------------------ catalog


def _clean_desc(d: str) -> str:
    d = re.sub(r"\s*\((?:ใน )?v4[^)]*\)", "", d or "")
    d = re.sub(r"\s*·\s*อยากได้เสียงลมหายใจจริง.*$", "", d)
    return d.strip()


def _thai_date(ts: float) -> str:
    t = time.localtime(ts)
    months = "ม.ค. ก.พ. มี.ค. เม.ย. พ.ค. มิ.ย. ก.ค. ส.ค. ก.ย. ต.ค. พ.ย. ธ.ค.".split()
    return f"{t.tm_mday} {months[t.tm_mon - 1]} {t.tm_year + 543} {t.tm_hour:02d}:{t.tm_min:02d}"


def _sfx_for_reaction(t: dict, sfx_list: List[dict]) -> Optional[dict]:
    names = {_norm(n) for n in [t["tag"].strip("[]"), *t.get("aliases", [])]}
    for f in sfx_list:
        if names & {_norm(n) for n in [f["name"], *f.get("aliases", [])]}:
            return f
    return None


def catalog(voices: List[dict], sfx_list: List[dict], narrator_id: Optional[str] = None) -> dict:
    """-> {"markdown", "version", "counts"}. version changes whenever the usable tags change."""
    narrator = next((v for v in voices if v.get("id") == narrator_id), None)
    others = [v for v in voices if v is not narrator]
    by_group = lambda g: [t for t in tag_catalog.TAGS if t["group"] == g]  # noqa: E731
    L: List[str] = []

    L.append("### วิธีที่แอปอ่านแท็ก")
    L += [
        "- แท็กอยู่ในวงเล็บเหลี่ยม [ ] และไม่ถูกอ่านออกเสียง ข้อความนอกวงเล็บถูกอ่านทุกตัวอักษร",
        "- ใช้ได้เฉพาะแท็กในรายการนี้ สะกดให้ตรง ห้ามคิดแท็กเอง (เช่น [sarcastic] [whispering softly] [British accent]) "
        "แท็กที่แอปไม่รู้จักจะถูกข้ามพร้อมคำเตือน ถือว่าผิด ให้สร้างอารมณ์ด้วยถ้อยคำ เครื่องหมาย ... ! ? และแท็กจังหวะแทน",
        "- รวมหลายแท็กในวงเล็บเดียวด้วยจุลภาคได้ เช่น [sad, slowly] [voice V05, angry]",
        "- อารมณ์ ความเร็ว และเสียงตัวละคร มีผลจนจบย่อหน้า (บรรทัดว่าง) หรือจนเจอแท็กประเภทเดียวกันตัวใหม่ "
        "ย่อหน้าใหม่กลับเป็นค่าหลักเสมอ ถ้าต้องการต่อให้ใส่แท็กซ้ำต้นย่อหน้า",
        "- บรรทัดที่ขึ้นต้นด้วย # เป็นหัวข้อช่วง แอปไม่อ่าน และเว้นจังหวะระหว่างช่วงให้เอง",
        "- ห้ามพิมพ์ตัวอักษรซ้ำเพื่อลากเสียง (เช่น เฮ้ยยยย บรื้นนนน) ให้ใช้แท็กเสียงลาก",
        "- ห้ามเขียนบทสนทนาแบบ ชื่อ: ข้อความ (แอปจะอ่านชื่อออกเสียง) ให้แต่ละคนเป็นย่อหน้าของตัวเองที่ขึ้นต้นด้วย [voice ...]",
        "- ความถี่ที่เหมาะ: 1–3 แท็กต่อย่อหน้า เสียงปฏิกิริยาราว 1 ครั้งต่อ 2–3 ย่อหน้า เสียงลากและเสียงประกอบไม่เกิน 3–5 ครั้งต่อตอน",
    ]

    # 1) emotion
    L.append("\n### 1) อารมณ์ (Emotion) — สลับไปใช้คลิปอารมณ์ของเสียงที่กำลังพูด")
    L.append("วางต้นย่อหน้าหรือต้นประโยคเท่านั้น และใช้ได้เฉพาะเมื่อเสียงที่กำลังพูดมีคลิปอารมณ์นั้น "
             "(ดูคอลัมน์ \"อารมณ์ที่ใช้ได้\" ในหัวข้อ 4) ถ้าเสียงไม่มีคลิป แอปจะใช้เสียงปกติแทน เหมือนไม่ได้ใส่แท็ก")
    usable_moods = 0
    for t in by_group("emotion"):
        who = [voice_tag_name(v, voices) for v in voices if _voice_has_mood(v, t["key"])]
        if narrator is not None:
            nar = "ผู้เล่าใช้ได้" if _voice_has_mood(narrator, t["key"]) else "ผู้เล่าใช้ไม่ได้"
        else:
            nar = ""
        if who:
            usable_moods += 1
            where = f"มีคลิปในเสียง: {' '.join(who)}" + (f" · {nar}" if nar else "")
        else:
            where = "ยังไม่มีเสียงไหนมีคลิปนี้ ห้ามใช้"
        L.append(f"- {t['tag']} — {t['th']}: {_clean_desc(t['desc'])} · {where}")
    extra = sorted({m for v in voices for m in voice_mood_tags(v) if not tag_catalog.MOOD_TAGS.get(_norm(m))})
    for m in extra:
        who = [voice_tag_name(v, voices) for v in voices if m in voice_mood_tags(v)]
        L.append(f"- [{m}] — คลิปอารมณ์ที่ผู้ใช้ตั้งชื่อเอง · มีในเสียง: {' '.join(who)}")

    # 2) reactions
    L.append("\n### 2) เสียงปฏิกิริยา (Reactions) — แทรกในประโยคตรงจุดนั้น ใช้ได้กับทุกเสียง")
    for t in by_group("reaction"):
        f = _sfx_for_reaction(t, sfx_list)
        how = (f"เล่นไฟล์เสียงประกอบ “{f['name']}” แทน และตัดประโยคตรงแท็ก จึงควรวางระหว่างวลี" if f
               else _clean_desc(t["desc"]))
        L.append(f"- {t['tag']} — {t['th']}: {how}")
    if not any(_sfx_for_reaction(t, sfx_list) for t in by_group("reaction") if t["key"] == "sighs"):
        L.append("  หมายเหตุ: [sighs] แอปอ่านเป็นคำว่า \"เฮ้อ\" ลากเสียงให้เอง ห้ามเขียน เฮ้อ ซ้ำข้างแท็ก")
    L.append("  คำอุทานที่ต้องการให้อ่านออกเสียง (เฮ้ย! โห! ตึง!) เขียนเป็นข้อความธรรมดา ไม่ใส่วงเล็บ")

    # 3) pacing
    L.append("\n### 3) จังหวะ (Pacing)")
    for t in by_group("pacing"):
        L.append(f"- {t['tag']} — {t['th']}: {_clean_desc(t['desc'])}")
    L.append(f"- [pause N] — หยุดตามวินาทีที่ใส่ เช่น [pause 3] (สูงสุด {PAUSE_MAX})")
    L.append("  ก่อนเฉลยจุดพลิก: [slowly] ต้นประโยค แล้ว [long pause] ตรงหน้าคำเฉลย · [normal, sad] = กลับความเร็วปกติแต่คงอารมณ์")

    # 4) voices
    L.append("\n### 4) เสียงตัวละคร (Voices)")
    L.append("[voice ชื่อ] ให้เสียงนั้นอ่านจนจบย่อหน้า · [narrator] กลับเป็นเสียงผู้เล่า · "
             "ใส่อารมณ์ต่อได้ เช่น [voice V05, sad] (เฉพาะอารมณ์ที่เสียงนั้นมี) · เลือกเสียงให้ตรงเพศและวัยของตัวละคร "
             "ถ้าไม่มีเสียงที่ตรงวัย (เช่น เด็ก) ให้ผู้เล่าเล่าแทน")

    def vline(v: dict, lead: str) -> str:
        moods = voice_mood_tags(v)
        desc = (v.get("desc") or "").strip()
        bits = [lead, f"ชื่อในคลัง: {v.get('name', '')}"]
        if desc:
            bits.append(desc)
        bits.append("อารมณ์ที่ใช้ได้: " + (" ".join(moods) if moods else "ไม่มี (ห้ามใส่แท็กอารมณ์ให้เสียงนี้)"))
        return "- " + " · ".join(bits)

    if narrator is not None:
        L.append(vline(narrator, "ผู้เล่าหลัก (เสียงของตอน ไม่ต้องใส่แท็ก)"))
    else:
        L.append("- ผู้เล่าหลัก: เสียงที่ตั้งเป็นเสียงของตอนในแอป (ไม่ได้ระบุ) ถือว่าไม่มีคลิปอารมณ์")
    for v in others:
        L.append(vline(v, f"[voice {voice_tag_name(v, voices)}]"))
    L.append("- [narrator] — กลับมาใช้เสียงผู้เล่าหลัก (ขึ้นย่อหน้าใหม่ก็กลับเองอยู่แล้ว)")

    # 5) drawn out
    L.append("\n### 5) เสียงลาก (Drawn out) — คำเลียนเสียงที่ต้องลากยาว")
    L.append(f"รูปแบบ [drawn out คำ วินาที สไตล์] เช่น [drawn out บรื้น 2 shaky] หรือวางหน้าคำ [drawn out 2] บรื้น · "
             f"คำ = คำเลียนเสียงพยางค์เดียว เขียนครั้งเดียว · วินาที {DRAWN_MIN:g}–{DRAWN_MAX:g} (แนะนำ 1.5–3, ไม่ใส่ = {DRAWN_DEFAULT:g}) · "
             "สไตล์: shaky = สั่นแบบเครื่องยนต์ · rising = ไต่สูงแบบบานพับประตู · falling = ต่ำลงแบบลมพัดหรือของพุ่งผ่าน · ไม่ใส่ = ระดับคงที่ "
             "· ใช้กับคำเลียนเสียงเท่านั้น ไม่ลากคำพูดของคน")
    for t in by_group("drawn"):
        if t["key"] != "drawn-bare":
            L.append(f"- ตัวอย่าง {t['tag']} — {_clean_desc(t['desc'])}")

    # 6) sound effects
    L.append(f"\n### 6) เสียงประกอบ (Sound effects) — ไฟล์ในคลังของแอป {len(sfx_list)} ไฟล์")
    if sfx_list:
        L.append("แอปหยุดพูด เล่นไฟล์ แล้วพูดต่อ วางระหว่างวลีที่หยุดได้ หรือเป็นบรรทัดเดี่ยวเพื่อเปลี่ยนฉาก · ใช้ได้เฉพาะชื่อในรายการนี้ "
                 "· เป็นเสียงแทรก ไม่ใช่เสียงคลอฉากหลัง · อย่าวางซ้อนกับเสียงลากที่จุดเดียว")
        for f in sfx_list:
            al = f" (ชื่ออื่น: {', '.join('[' + a + ']' for a in f['aliases'])})" if f.get("aliases") else ""
            desc = (f.get("desc") or "").strip()
            L.append(f"- [{f['name']}]{al} — {f.get('seconds', 0):g} วินาที" + (f" · {desc}" if desc else ""))
    else:
        L.append("คลังยังไม่มีเสียงประกอบ ห้ามใส่แท็กเสียงประกอบในบท ให้เสนอในโน้ตแทน")
    L.append("ถ้าอยากได้เสียงที่ไม่มีในรายการ ห้ามใส่ในบท ให้เสนอในโน้ตหัวข้อ \"เสียงประกอบที่แนะนำให้เพิ่ม\" "
             "(ชื่อแท็กภาษาอังกฤษแบบ door creaking, temple bell พร้อมจุดที่ใส่)")

    body = "\n".join(L)
    version = hashlib.sha1(body.encode("utf-8")).hexdigest()[:8]
    head = (f"## TAG CATALOG (สร้างจากแอป podcast_app · เวอร์ชัน {version} · {_thai_date(time.time())})\n"
            "รายการนี้คือสิ่งที่แอปมีอยู่จริงตอนนี้ ใช้แทนรายการแท็ก เสียง และเสียงประกอบจากที่อื่นทั้งหมด")
    return {"markdown": head + "\n\n" + body, "version": version,
            "counts": {"voices": len(voices), "sfx": len(sfx_list), "moods_usable": usable_moods,
                       "tags": len(tag_catalog.TAGS)}}


def narrator_text(voices: List[dict], narrator_id: Optional[str]) -> str:
    v = next((x for x in voices if x.get("id") == narrator_id), None)
    if not v:
        return "เสียงของตอนในแอป (ถือว่าไม่มีคลิปอารมณ์)"
    moods = voice_mood_tags(v)
    desc = f" — {v['desc'].strip()}" if (v.get("desc") or "").strip() else ""
    return (f"{v.get('name', '')}{desc} · อารมณ์ที่ใช้ได้: " + (" ".join(moods) if moods else
            "ไม่มี จึงห้ามใส่แท็กอารมณ์ในส่วนบรรยาย ให้สร้างอารมณ์ด้วยถ้อยคำ เสียงปฏิกิริยา และจังหวะ"))


def build(template_text: str, cat: dict, story: str, narrator: str, length: str = "medium", notes: str = "") -> str:
    text = template_text
    if "{{TAG_CATALOG}}" not in text:
        text += "\n\n{{TAG_CATALOG}}"
    if "{{STORY}}" not in text:
        text += "\n\n## เรื่องที่จะเล่า\n{{STORY}}"
    notes = (notes or "").strip()
    repl = {
        "{{TAG_CATALOG}}": cat["markdown"],
        "{{VERSION}}": cat["version"],
        "{{NARRATOR}}": narrator,
        "{{LENGTH}}": LENGTHS.get(length, length or LENGTHS["medium"]),
        "{{NOTES}}": f"- คำสั่งเพิ่มเติม: {notes}" if notes else "",
        "{{DATE}}": _thai_date(time.time()),
        "{{STORY}}": (story or "").strip() or "<<วางเรื่องที่ต้องการเล่าตรงนี้>>",
    }
    for k, v in repl.items():
        if k != "{{STORY}}":
            text = text.replace(k, v)
    text = text.replace("{{STORY}}", repl["{{STORY}}"])  # last: the story may itself contain {{...}}
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


# ------------------------------------------------------------------ lint

_REPEATED = re.compile(r"([ก-ฮะ-ฺเ-ๅ])\1{3,}")
_SPEAKER = re.compile(r"^\s*([^\s\[\]#:：]{1,20})\s*[:：]\s*\S")


def _known_names(voices: List[dict], sfx_list: List[dict]) -> List[str]:
    names = set()
    for t in tag_catalog.TAGS:
        if t["kind"] in ("voice", "stretch"):
            continue
        names.add(t["tag"].strip("[]"))
        names.update(a for a in t.get("aliases", []) if a.isascii())
    for f in sfx_list:
        names.add(f["name"])
        names.update(f.get("aliases", []))
    for v in voices:
        names.add("voice " + voice_tag_name(v, voices))
        names.update(voice_mood_tags(v))
    names.update({"narrator", "pause 3", "drawn out"})
    return sorted(names)


def _suggest(content: str, names: List[str]) -> Optional[str]:
    low = _norm(content)
    m = difflib.get_close_matches(low, [_norm(n) for n in names], n=1, cutoff=0.6)
    if not m:
        return None
    return next(n for n in names if _norm(n) == m[0])


def lint(text: str, voices: List[dict], sfx_list: List[dict], narrator_id: Optional[str] = None) -> dict:
    """Problems an AI-written script would cause in the app, line by line."""
    narrator = next((v for v in voices if v.get("id") == narrator_id), None)
    idx = voice_index(voices)
    names = _known_names(voices, sfx_list)
    issues: List[dict] = []
    tags_seen = 0

    def add(line_no, level, tag, msg, suggest=None, part=None):
        issues.append({"line": line_no, "level": level, "tag": tag, "message": msg, "suggest": suggest, "part": part})

    unknown = {"name": "?"}  # after a voice tag the app can't find: don't guess its moods
    current = narrator
    for line_no, line in enumerate((text or "").splitlines(), start=1):
        if not line.strip():
            current = narrator  # a new paragraph goes back to the episode voice
            continue
        if line.lstrip().startswith("#"):
            continue
        sp = _SPEAKER.match(line)
        if sp and not sp.group(1).isdigit():
            add(line_no, "warn", sp.group(1) + ":",
                f"รูปแบบ “{sp.group(1)}:” แอปจะอ่านชื่อและโคลอนออกเสียง ให้ขึ้นย่อหน้าใหม่ด้วย [voice ...] แทน")
        outside = thai_text.TAG_RE.sub(" ", line)
        for m in _REPEATED.finditer(outside):
            add(line_no, "warn", m.group(0), "พิมพ์ตัวอักษรซ้ำเพื่อลากเสียง โมเดลลากเองไม่ได้ ให้ใช้ [drawn out คำ 2]")
        if re.search(r"\([^)]*\)", outside):
            add(line_no, "warn", re.search(r"\([^)]*\)", outside).group(0)[:30],
                "มีวงเล็บกลม แอปจะอ่านข้อความในวงเล็บออกเสียง (คำอ่านให้ใส่ในแท็บคำอ่านแทน)")
        for tm in thai_text.TAG_RE.finditer(line):
            tags_seen += 1
            full, content = tm.group(0), tm.group(1)
            parsed = thai_text.classify_parts(content)
            raw = [x.strip() for x in re.split(r"[,，]", content) if x.strip()]
            if len(raw) != len(parsed):
                raw = [content.strip()] * len(parsed)
            for (kind, val), part in zip(parsed, raw):
                if kind == "ignore":
                    s = _suggest(str(val), names)
                    add(line_no, "error", full, "แอปไม่รู้จักแท็กนี้ จะถูกข้าม" + (f" · หมายถึง [{s}] หรือเปล่า" if s else ""),
                        f"[{s}]" if s else None, part)
                elif kind == "voice":
                    if val == "":
                        current = narrator
                        continue
                    v = idx.get(str(val).strip().casefold())
                    if v is None:
                        s = _suggest("voice " + str(val), names)
                        add(line_no, "error", full, f"ไม่มีเสียงชื่อ “{val}” ในคลังเสียง" + (f" · หมายถึง [{s}] หรือเปล่า" if s else ""),
                            f"[{s}]" if s else None, part)
                        current = unknown
                    else:
                        current = v
                elif kind == "mood":
                    name = str(val)
                    known = tag_catalog.MOOD_TAGS.get(_norm(name)) is not None
                    anyone = any(_voice_has_mood(v, name) for v in voices)
                    if not known and not anyone:
                        s = _suggest(name, names)
                        add(line_no, "error", full, "แอปไม่รู้จักแท็กนี้ (ไม่ใช่อารมณ์ เสียงประกอบ หรือแท็กของแอป)"
                            + (f" · หมายถึง [{s}] หรือเปล่า" if s else ""), f"[{s}]" if s else None, part)
                    elif current is unknown:
                        continue
                    elif current is not None and not _voice_has_mood(current, name):
                        add(line_no, "warn", full, f"เสียง “{current.get('name', '')}” ไม่มีคลิปอารมณ์ [{name}] จะได้เสียงปกติแทน")
                    elif current is None and not anyone:
                        add(line_no, "warn", full, f"ยังไม่มีเสียงไหนมีคลิปอารมณ์ [{name}]")
    errors = sum(1 for i in issues if i["level"] == "error")
    return {"issues": issues, "errors": errors, "warnings": len(issues) - errors, "tags": tags_seen}
