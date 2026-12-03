"""Draft read-through (PyThaiTTS makham_paradee), word check and the
PyThaiTTS-compatible dictionary import/export.

Model tests are skipped when pythaitts is not installed; everything else runs
with PODCAST_TTS_MOCK=1 and a temporary data folder.
"""

import importlib
import io
import json
import sys
import time
from pathlib import Path

import pytest
import soundfile as sf

SERVER = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(SERVER))

try:
    import pythaitts  # noqa: F401

    HAVE_PYTHAITTS = True
except Exception:
    HAVE_PYTHAITTS = False
needs_pythaitts = pytest.mark.skipif(not HAVE_PYTHAITTS, reason="pythaitts not installed")

SCRIPT = (
    "# ตอนทดสอบ\n"
    "ช่างวาดป้ายคนหนึ่งชื่อกง บุนเธือน เล่าว่าปี 1975 เขาต้องหนีออกจากเมือง [pause 1]\n\n"
    "[sad] นักสะสมชื่อโจเอล มอนแทกิว เก็บป้ายไว้กว่า 200 แผ่น ๆ เป็นปาฏิหารย์จริงๆ"
)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    from fastapi.testclient import TestClient

    data = tmp_path_factory.mktemp("data")
    mp = pytest.MonkeyPatch()
    mp.setenv("PODCAST_TTS_MOCK", "1")
    mp.setenv("PODCAST_DATA_DIR", str(data))
    for name in ("main", "engine", "audio_utils"):
        sys.modules.pop(name, None)
    main = importlib.import_module("main")
    with TestClient(main.app, base_url="http://localhost") as client:
        end = time.time() + 10
        while client.get("/api/status").json()["engine"] != "ready" and time.time() < end:
            time.sleep(0.05)
        yield client, main, data
    mp.undo()
    for name in ("main", "engine"):
        sys.modules.pop(name, None)


def _project(client):
    p = client.post("/api/projects", json={"title": "draft test"}).json()
    return client.put(f"/api/projects/{p['id']}", json={"script": SCRIPT}).json()


# ------------------------------------------------------------------ readings
def test_pythaitts_style_readings():
    from thai_text import is_ipa_reading, normalize_for_tts, reading_for_tts

    assert reading_for_tts("เพ็ด-ชะ-บุ-รี") == "เพ็ดชะบุรี"
    assert reading_for_tts("แชต - จี - พี - ที") == "แชตจีพีที"
    assert reading_for_tts("/pʰet̚˨˩.t͡ɕʰa˦˥/") is None
    assert is_ipa_reading("pʰet̚˨˩") and not is_ipa_reading("ราสีตุน")
    d = {"เพชรบุรี": "เพ็ด-ชะ-บุ-รี", "ChatGPT": "/tʃæt/"}
    assert normalize_for_tts("ไปเพชรบุรี ใช้ ChatGPT", d) == "ไปเพ็ดชะบุรี ใช้ ChatGPT"
    # hyphens in the script itself are untouched
    assert "A-B" in normalize_for_tts("ทีม A-B", {})


def test_parse_dictionary_formats(env):
    _, main, _ = env
    parse = main.parse_dictionary_file
    assert parse('{"สถิติ": "สะ-ถิ-ติ"}'.encode(), "x.json") == {"สถิติ": "สะ-ถิ-ติ"}
    tsv = "# comment\nเพชรบุรี\tเพ็ด-ชะ-บุ-รี\nก.พ.,กอ-พอ\nChatGPT: แชตจีพีที\n\nไม่มีตัวคั่น\n"
    assert parse(("﻿" + tsv).encode(), "d.tsv") == {
        "เพชรบุรี": "เพ็ด-ชะ-บุ-รี", "ก.พ.": "กอ-พอ", "ChatGPT": "แชตจีพีที"}


def test_dictionary_import_export_add(env):
    client, _, data = env
    body = json.dumps({"สถิติ": "สะ-ถิ-ติ", "เพชรบุรี": "/pʰet̚˨˩/"}, ensure_ascii=False).encode()
    r = client.post("/api/dictionary/import", files={"file": ("d.json", body, "application/json")}).json()
    assert r["added"] == 1 and r["skipped_ipa"] == ["เพชรบุรี"]
    r = client.post("/api/dictionary/add", json={"word": "บุนเธือน", "reading": "บุน-เทือน"}).json()
    assert r["user"]["บุนเธือน"] == "บุน-เทือน"
    assert client.post("/api/dictionary/add", json={"word": "x", "reading": " "}).status_code == 400
    j = client.get("/api/dictionary/export?fmt=json")
    assert j.json() == {"สถิติ": "สะ-ถิ-ติ", "บุนเธือน": "บุน-เทือน"}
    t = client.get("/api/dictionary/export?fmt=tsv").content.decode()
    assert "บุนเธือน\tบุน-เทือน" in t
    # the export loads straight into PyThaiTTS
    if HAVE_PYTHAITTS:
        from pythaitts.preprocess import load_custom_dict

        f = data / "exported.tsv"
        f.write_text(t, encoding="utf-8")
        assert load_custom_dict(str(f))["บุนเธือน"] == "บุน-เทือน"
    client.put("/api/dictionary", json={"entries": {}})


def test_draft_unavailable_says_how_to_install(env, monkeypatch):
    client, main, _ = env
    monkeypatch.setattr(main.draft_tts, "availability", lambda: (False, main.draft_tts.INSTALL_HINT))
    p = _project(client)
    r = client.post(f"/api/projects/{p['id']}/draft")
    from platform_util import setup_hint

    assert r.status_code == 400 and setup_hint("draft") in r.json()["detail"]  # worded for this OS
    assert client.get("/api/draft/status").json()["available"] is False


def test_draft_text_drops_tags():
    from draft_tts import draft_text

    assert draft_text(" [sad] สวัสดี [laughs] ครับ [pause 2] ") == "สวัสดี ครับ"
    assert draft_text("เพ็ด-ชะ-บุ-รี") == "เพ็ดชะบุรี"


# ------------------------------------------------------------- with the model
@needs_pythaitts
def test_draft_speak(env):
    client, _, _ = env
    r = client.post("/api/draft/speak", json={"text": "วันที่ 15 พ.ย. [laughs] สวัสดีครับ"})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    x, sr = sf.read(io.BytesIO(r.content))
    assert sr == 24000 and 1.0 < len(x) / sr < 8.0 and abs(x).max() > 0.05


@needs_pythaitts
def test_project_draft(env):
    client, _, _ = env
    p = _project(client)
    r = client.post(f"/api/projects/{p['id']}/draft")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["count"] == len(p["segments"]) == len(j["timeline"])
    starts = [t["start"] for t in j["timeline"]]
    assert starts == sorted(starts) and all(t["end"] > t["start"] for t in j["timeline"])
    assert j["seconds"] >= j["timeline"][-1]["end"]
    mp3 = client.get(j["url"])
    assert mp3.status_code == 200 and len(mp3.content) > 10_000


@needs_pythaitts
def test_word_check_finds_names_and_typos(env):
    client, _, _ = env
    p = _project(client)
    items = client.post(f"/api/projects/{p['id']}/word-check").json()["items"]
    words = {i["word"] for i in items}
    assert "บุนเธือน" in words and "ปาฏิหารย์" in words  # a name and a misspelling
    assert "เมือง" not in words and "นักสะสม" not in words
    it = next(i for i in items if i["word"] == "บุนเธือน")
    assert it["syllables"] and it["first"] >= 1 and it["word"] not in it["before"]
    # once the word has a reading, it is no longer reported
    client.post("/api/dictionary/add", json={"word": "บุนเธือน", "reading": "บุน-เทือน"})
    items = client.post(f"/api/projects/{p['id']}/word-check").json()["items"]
    assert "บุนเธือน" not in {i["word"] for i in items}
    client.put("/api/dictionary", json={"entries": {}})


def test_startup_resplits_sentences_split_by_an_older_version(env):
    """A saved sentence that still holds [long pause] (split before the app
    knew that tag) is re-split once at start-up; other sentences keep their id."""
    client, main, _ = env
    p = client.post("/api/projects", json={"title": "old split"}).json()
    script = "มีคนแปลกหน้ามายื่นกระดาษให้นาย [long pause] นายผู้หญิงอ่านแล้วก็ร้องไห้\n\nตั้งแต่นั้นนายก็หายไปหลายวัน"
    p = client.put(f"/api/projects/{p['id']}", json={"script": script}).json()
    raw = main.load_project(p["id"])
    assert len(raw["segments"]) == 3
    first, second = raw["segments"][0], raw["segments"][1]
    keep_id = raw["segments"][-1]["id"]
    # what an old version stored: the tag left inside one long sentence
    first["text"] = first["text"] + " [long pause] " + second["text"]
    raw["segments"].pop(1)
    main.save_project(raw)
    assert main._has_stale_tags(main.load_project(p["id"]))
    assert main._resplit_stale_projects() == 1
    fixed = main.load_project(p["id"])
    assert not main._has_stale_tags(fixed)
    assert all("[long pause]" not in s["text"] for s in fixed["segments"])
    assert fixed["segments"][-1]["id"] == keep_id
    assert main._resplit_stale_projects() == 0  # nothing left to do
