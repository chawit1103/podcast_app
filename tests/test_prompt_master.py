"""Prompt Master: the catalog follows the libraries, the linter follows the catalog."""

import importlib
import io
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

SERVER = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(SERVER))

import prompt_master as pm  # noqa: E402
import thai_text  # noqa: E402

V08 = {"id": "v8", "name": "V08 ชายผู้บรรยาย 30", "moods": {"ดีใจ": {}, "เศร้า": {}, "กระแอม": {}}}
V05 = {"id": "v5", "name": "V05 ยาย 53", "desc": "หญิงสูงวัย ใจดี", "moods": {"sad": {}}}
AROON = {"id": "a2", "name": "Aroon2"}
VOICES = [AROON, V05, V08]
FX = [{"id": "f1", "name": "door creaking", "aliases": ["ประตูเปิด"], "seconds": 2.1, "desc": "ประตูไม้เก่า"}]


@pytest.fixture(autouse=True)
def _sfx_names():
    thai_text.set_sfx_names({"door creaking": "f1", "ประตูเปิด": "f1"})
    yield
    thai_text.set_sfx_names({})


def test_catalog_lists_what_the_libraries_have():
    md = pm.catalog(VOICES, FX, "a2")["markdown"]
    assert "[door creaking] (ชื่ออื่น: [ประตูเปิด]) — 2.1 วินาที · ประตูไม้เก่า" in md
    assert "[voice V05] · ชื่อในคลัง: V05 ยาย 53 · หญิงสูงวัย ใจดี · อารมณ์ที่ใช้ได้: sad" in md
    assert "ผู้เล่าหลัก (เสียงของตอน ไม่ต้องใส่แท็ก) · ชื่อในคลัง: Aroon2" in md
    assert "[happy] excited" not in md
    assert "- [happy] — ดีใจ ร่าเริง" in md and "มีคลิปในเสียง: V08 · ผู้เล่าใช้ไม่ได้" in md
    assert "[กระแอม] — คลิปอารมณ์ที่ผู้ใช้ตั้งชื่อเอง · มีในเสียง: V08" in md
    assert "[whispers]" in md and "ยังไม่มีเสียงไหนมีคลิปนี้ ห้ามใช้" in md


def test_catalog_version_changes_with_the_library_only():
    a = pm.catalog(VOICES, FX, "a2")["version"]
    assert pm.catalog(VOICES, FX, "a2")["version"] == a
    more = FX + [{"id": "f2", "name": "temple bell", "aliases": [], "seconds": 4}]
    assert pm.catalog(VOICES, more, "a2")["version"] != a


def test_no_sound_effects_means_none_allowed():
    md = pm.catalog(VOICES, [], None)["markdown"]
    assert "คลังยังไม่มีเสียงประกอบ ห้ามใส่แท็กเสียงประกอบในบท" in md


def test_reaction_with_a_clip_of_the_same_name_is_described_as_a_clip():
    md = pm.catalog(VOICES, [{"id": "f3", "name": "sighs", "aliases": [], "seconds": 1}], None)["markdown"]
    assert "[sighs] — ถอนหายใจ: เล่นไฟล์เสียงประกอบ “sighs” แทน" in md


def test_build_fills_every_placeholder_and_keeps_the_story_verbatim():
    cat = pm.catalog(VOICES, FX, "a2")
    story = "เรื่องจริง {{TAG_CATALOG}} ห้ามแทน"
    out = pm.build(pm.DEFAULT_TEMPLATES["viral"]["text"], cat, story, pm.narrator_text(VOICES, "a2"), "short", "เน้นมุก")
    assert "{{" not in out.replace(story, "")
    assert story in out
    assert "TAG CATALOG" in out and "คลิปสั้น 45–90 วินาที" in out and "คำสั่งเพิ่มเติม: เน้นมุก" in out
    assert "Aroon2 · อารมณ์ที่ใช้ได้: ไม่มี" in out


def test_build_appends_catalog_and_story_to_a_template_without_placeholders():
    out = pm.build("เขียนบทสั้นๆ", pm.catalog(VOICES, FX), "กาลครั้งหนึ่ง", "x")
    assert out.index("TAG CATALOG") < out.index("กาลครั้งหนึ่ง")


def test_lint_finds_unknown_tags_and_suggests_the_nearest():
    r = pm.lint("ประตูเปิด [door creak] แล้ว [sarcastic] เขาก็เข้ามา", VOICES, FX, "a2")
    by_tag = {i["tag"]: i for i in r["issues"]}
    assert by_tag["[door creak]"]["suggest"] == "[door creaking]"
    assert by_tag["[sarcastic]"]["level"] == "error"
    assert r["errors"] == 2


def test_lint_checks_moods_against_the_voice_that_is_speaking():
    text = "[happy] ผู้เล่าดีใจ\n\n[voice V05, sad] หลานเอ๊ย\n\n[voice V05, happy] ยายดีใจ\n\n[voice V08] [happy] ได้"
    r = pm.lint(text, VOICES, FX, "a2")
    warns = [(i["line"], i["tag"]) for i in r["issues"] if i["level"] == "warn"]
    assert (1, "[happy]") in warns                     # Aroon2 has no clips
    assert (3, "[voice V05, sad]") not in warns         # V05 has sad
    assert (5, "[voice V05, happy]") in warns           # ...but not happy
    assert not any(line == 7 for line, _ in warns)      # V08 has ดีใจ
    assert r["errors"] == 0


def test_lint_unknown_voice_and_good_tags():
    r = pm.lint("[voice V99] สวัสดี\n[pause 3] [laughs] [ประตูเปิด] [drawn out บรื้น 2 shaky] [narrator]", VOICES, FX)
    assert [i["tag"] for i in r["issues"]] == ["[voice V99]"]
    assert r["tags"] == 6


def test_lint_flags_text_the_app_would_read_aloud():
    r = pm.lint("ว้ายยยยย\nแม่: กลับบ้าน\nเพชรบุรี (เพ็ด-ชะ-บุ-รี)\nเวลา 10:30 น.", VOICES, FX)
    msgs = " ".join(i["message"] for i in r["issues"])
    assert "พิมพ์ตัวอักษรซ้ำ" in msgs and "“แม่:”" in msgs and "วงเล็บกลม" in msgs
    assert len(r["issues"]) == 3


def test_templates_save_reset_and_remove(tmp_path):
    pm.init(tmp_path)
    assert [t["id"] for t in pm.list_templates()][:3] == ["viral", "history-gossip", "basic"]
    pm.save_template("viral", "ของฉัน", "แม่แบบใหม่ {{STORY}}")
    assert pm.get_template("viral")["modified"] is True
    assert pm.delete_template("viral")["text"] == pm.DEFAULT_TEMPLATES["viral"]["text"]
    own = pm.save_template(None, "สารคดี", "เล่าแบบสารคดี")
    assert own["id"].startswith("t-") and not own["builtin"]
    assert pm.delete_template(own["id"]) is None
    with pytest.raises(KeyError):
        pm.get_template(own["id"])
    with pytest.raises(KeyError):
        pm.get_template("../../etc")


# ---------------------------------------------------------------- API


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    data = tmp_path_factory.mktemp("data")
    mp = pytest.MonkeyPatch()
    mp.setenv("PODCAST_TTS_MOCK", "1")
    mp.setenv("PODCAST_DATA_DIR", str(data))
    for name in ("main", "engine", "audio_utils"):
        sys.modules.pop(name, None)
    main = importlib.import_module("main")
    with TestClient(main.app, base_url="http://localhost") as c:
        end = time.time() + 10
        while c.get("/api/status").json()["engine"] != "ready" and time.time() < end:
            time.sleep(0.05)
        yield c
    mp.undo()
    for name in ("main", "engine"):
        sys.modules.pop(name, None)


def _wav(seconds=1.0, sr=24000):
    t = np.arange(int(seconds * sr)) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.2 * np.sin(2 * np.pi * 330 * t)).astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def test_api_prompt_follows_the_libraries(client):
    v = client.post("/api/voices", data={"name": "V05 ยาย", "ref_text": "ทดสอบ"},
                    files={"file": ("a.wav", _wav(3), "audio/wav")}).json()
    client.put(f"/api/voices/{v['id']}", json={"desc": "หญิงสูงวัย"})
    before = client.post("/api/prompt-master/build", json={"template_id": "basic", "story": "เรื่องเล่า"}).json()
    assert "คลังยังไม่มีเสียงประกอบ" in before["text"] and "หญิงสูงวัย" in before["text"]

    f = client.post("/api/sfx", data={"name": "temple bell", "aliases": "ระฆังวัด", "desc": "ระฆังวัดใหญ่"},
                    files={"file": ("b.wav", _wav(1), "audio/wav")}).json()
    after = client.post("/api/prompt-master/build", json={"template_id": "basic", "story": "เรื่องเล่า"}).json()
    assert after["version"] != before["version"]
    assert "[temple bell] (ชื่ออื่น: [ระฆังวัด]) — " in after["text"] and "ระฆังวัดใหญ่" in after["text"]

    # a description-only change keeps the clip (no re-processing)
    r =client.put(f"/api/sfx/{f['id']}", json={"desc": "ระฆังเล็ก"}).json()
    assert r["desc"] == "ระฆังเล็ก" and r["seconds"] == f["seconds"]

    txt = client.get("/api/prompt-master.txt?template=viral").text
    assert "<<วางเรื่องที่ต้องการเล่าตรงนี้>>" in txt and "[temple bell]" in txt

    lint = client.post("/api/script/lint", json={"text": "[temple bel] แล้ว [ระฆังวัด]"}).json()
    assert lint["errors"] == 1 and lint["issues"][0]["suggest"] == "[temple bell]"


def test_api_templates(client):
    ts = client.get("/api/prompt-master/templates").json()
    assert {t["id"] for t in ts["templates"]} >= {"viral", "history-gossip", "basic"}
    t = client.post("/api/prompt-master/templates", json={"title": "ผี", "text": "เล่าเรื่องผี {{STORY}}"}).json()
    out = client.post("/api/prompt-master/build", json={"template_id": t["id"], "story": "บ้านร้าง"}).json()["text"]
    assert out.startswith("เล่าเรื่องผี บ้านร้าง")
    unsaved = client.post("/api/prompt-master/build", json={"template_id": t["id"], "template_text": "ยังไม่บันทึก",
                                                             "story": "x"}).json()["text"]
    assert unsaved.startswith("ยังไม่บันทึก")
    assert client.delete(f"/api/prompt-master/templates/{t['id']}").json()["template"] is None
    assert client.post("/api/prompt-master/templates", json={"title": "", "text": "  "}).status_code == 400
    assert client.put("/api/prompt-master/templates/BAD!", json={"text": "x"}).status_code == 404


def test_lint_skips_mood_checks_after_an_unknown_voice():
    r = pm.lint("[voice V99, sad] หลานเอ๊ย [happy]", VOICES, FX, "a2")
    assert [i["level"] for i in r["issues"]] == ["error"]
    assert r["issues"][0]["part"] == "voice V99"
