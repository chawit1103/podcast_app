"""Proper-name scan (name_scan, OpenThai NLP Core Lite) and how the word check
merges it with the unknown-word list.

The filtering and merging are tested with a fake NER, so they run everywhere;
the tests marked needs_nlp use the real model and are skipped when
iapp-ai[nlp] is not installed (setup_names.command).
"""

import importlib
import sys
import time
from pathlib import Path

import pytest

SERVER = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(SERVER))

import name_scan  # noqa: E402

try:
    from iapp_ai.nlp import core  # noqa: F401

    HAVE_NLP = True
except Exception:
    HAVE_NLP = False
needs_nlp = pytest.mark.skipif(not HAVE_NLP, reason="iapp-ai[nlp] not installed")

KNOWN = {"ญี่ปุ่น", "ถนน", "รัฐบาล", "ไทย", "ทะเล", "ชุบ", "ศร", "คุก", "ที่", "ไป", "เขา"}
FAKE = {
    "ญี่ปุ่นสร้างถนนพโลรังฤทธิ์": [("ญี่ปุ่น", "LOCATION", 0), ("ถนนพโลรังฤทธิ์", "LOCATION", 12)],
    "รัฐบาลไทยไปที่ทะเลชุบศร": [("รัฐบาลไทย", "ORGANIZATION", 0), ("ทะเลชุบศร", "LOCATION", 14)],
    "เขาไปถนนพโลรังฤทธิ์": [("ถนนพโลรังฤทธิ์", "LOCATION", 5)],
}


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(name_scan, "entities", lambda text: FAKE.get(text.strip(), []))
    monkeypatch.setattr(name_scan, "_known", lambda: KNOWN)
    monkeypatch.setattr(name_scan, "unknown_parts", lambda name, known: ["พโล"] if "พโล" in name else [])
    monkeypatch.setattr(name_scan, "_words",
                        lambda name: {"รัฐบาลไทย": ["รัฐบาล", "ไทย"], "ทะเลชุบศร": ["ทะเล", "ชุบ", "ศร"]}.get(name, [name]))


def _segs():
    return [{"id": f"s{n}", "text": t} for n, t in enumerate(FAKE, start=1)]


def test_scan_keeps_names_worth_a_look(fake):
    items = name_scan.scan(_segs())
    assert [i["word"] for i in items] == ["ถนนพโลรังฤทธิ์", "ทะเลชุบศร"]  # unknown piece first
    road = items[0]
    assert road["unknown"] and road["parts"] == ["พโล"] and road["label_th"] == "สถานที่"
    assert road["count"] == 2 and road["segments"] == [1, 3] and road["segment_id"] == "s1"
    assert road["before"] == "ญี่ปุ่นสร้าง" and road["kind"] == "name"
    assert not items[1]["unknown"]
    # a lexicon word (ญี่ปุ่น) and two ordinary words (รัฐบาลไทย) are not listed


def test_scan_skips_names_the_dictionary_covers(fake):
    assert [i["word"] for i in name_scan.scan(_segs(), {"ถนนพโลรังฤทธิ์": "ถะ-หนน-พะ-โล-รัง-ริด"})] == ["ทะเลชุบศร"]


def test_scan_reads_the_script_without_tags(fake, monkeypatch):
    got = []
    monkeypatch.setattr(name_scan, "entities", lambda text: got.append(text) or [])
    name_scan.scan([{"id": "a", "text": "[sad] ญี่ปุ่นสร้างถนน [pause 1] แล้ว"}, {"id": "b", "text": "[laughs] 1975"}])
    assert got == ["  ญี่ปุ่นสร้างถนน   แล้ว"]  # tags blanked; a line with no Thai is not sent to the model


def test_key_is_the_spaced_piece_that_holds_the_unknown_part(fake, monkeypatch):
    monkeypatch.setattr(name_scan, "entities", lambda text: [("กง บุนเธือน", "PERSON", 4)] if "กง" in text else
                        [("บุนเธือน", "LOCATION", 0)])
    monkeypatch.setattr(name_scan, "unknown_parts", lambda name, known: ["บุนเธือน"])
    items = name_scan.scan([{"id": "a", "text": "ชื่อกง บุนเธือน เล่า"}, {"id": "b", "text": "บุนเธือนเล่า"}])
    assert len(items) == 1
    it = items[0]
    assert it["word"] == "บุนเธือน" and it["name"] == "กง บุนเธือน" and it["count"] == 2
    assert it["before"] == "ชื่อกง " and it["after"] == " เล่า"
    assert name_scan.key_span("โจเอล มอนแทกิว", ["โจเอล", "แทกิว"]) == (0, len("โจเอล มอนแทกิว"))
    assert name_scan.key_span("ถนนพโลรังฤทธิ์", ["พโล"]) == (0, len("ถนนพโลรังฤทธิ์"))


def test_merge_folds_fragments_into_their_name():
    words = [{"word": "พโล"}, {"word": "ปาฏิหารย์"}]
    names = [{"word": "ทะเลชุบศร", "unknown": False}, {"word": "ถนนพโลรังฤทธิ์", "unknown": True}]
    out = name_scan.merge(words, names)
    assert [i["word"] for i in out] == ["ถนนพโลรังฤทธิ์", "ปาฏิหารย์", "ทะเลชุบศร"]
    assert out[1]["kind"] == "word"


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
        yield client, main
    mp.undo()
    for name in ("main", "engine"):
        sys.modules.pop(name, None)


def _project(client, script):
    p = client.post("/api/projects", json={"title": "name test"}).json()
    return client.put(f"/api/projects/{p['id']}", json={"script": script}).json()


def test_word_check_answers_when_neither_check_is_installed(env, monkeypatch):
    client, main = env
    p = _project(client, "ทดสอบ")
    monkeypatch.setattr(main.word_check, "availability", lambda: (False, "ไม่มี pythaitts"))
    monkeypatch.setattr(main.name_scan, "availability", lambda: (False, "ไม่มี nlp"))
    r = client.post(f"/api/projects/{p['id']}/word-check")
    assert r.status_code == 400 and "pythaitts" in r.json()["detail"]


def test_word_check_survives_a_failing_name_scan(env, monkeypatch):
    client, main = env
    p = _project(client, "ทดสอบ")
    monkeypatch.setattr(main.word_check, "availability", lambda: (False, "ไม่มี pythaitts"))
    monkeypatch.setattr(main.name_scan, "availability", lambda: (True, ""))

    def boom(*a, **k):
        raise RuntimeError("onnx")

    monkeypatch.setattr(main.name_scan, "scan", boom)
    j = client.post(f"/api/projects/{p['id']}/word-check").json()
    assert j["items"] == [] and j["names"]["available"] is False and "onnx" in j["names"]["reason"]


@needs_nlp
def test_real_model_finds_whole_names(env):
    client, _ = env
    p = _project(client, "ทหารญี่ปุ่นเดินผ่านถนนพโลรังฤทธิ์ในเมืองอุบล\n\n"
                         "ช่างวาดป้ายชื่อกง บุนเธือน เคยอยู่ที่คุกตวลสเลง")
    j = client.post(f"/api/projects/{p['id']}/word-check").json()
    assert j["names"]["available"]
    names = {i["word"]: i for i in j["items"] if i.get("kind") == "name"}
    assert "ญี่ปุ่น" not in names
    assert any("พโล" in w for w in names) and any("ตวลสเลง" in w for w in names)
    assert all(i["label"] in main_labels() for i in names.values())
    # once a name has a reading it is no longer listed
    road = next(w for w in names if "พโล" in w)
    client.post("/api/dictionary/add", json={"word": road, "reading": "ถะหนนพะโลรังริด"})
    j = client.post(f"/api/projects/{p['id']}/word-check").json()
    assert road not in {i["word"] for i in j["items"]}
    client.put("/api/dictionary", json={"entries": {}})


def main_labels():
    return set(name_scan.LABELS)
