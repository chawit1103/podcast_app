"""Listen-back check (verify.py) and best-of-N takes, with a fake Whisper."""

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


# ------------------------------------------------------------------ judging
def test_judge_real_whisper_outputs():
    import verify as v

    # Whisper's usual small slips on a correct sentence (measured with real recordings) -> ok
    j = v.judge("สถาบันการศึกษาแห่งนี้ เจริญเติบโตอย่างรวดเร็ว จนกระทั่งขยายเป็นวิทยาเขต ถึงแปดวิทยาเขต",
                "สถาบาลการศึกษาแห่งนี้เจริญเติบโตอย่างรวดเร็วจงระทั่งขยายเป็นวิทยาเขตถึง 8 วิทยาเขต.")
    assert j["verdict"] == "ok" and j["cer"] < 0.1
    # digits in the transcript are spelled out before comparing
    assert v.judge("ปี หนึ่งพันเก้าร้อยเจ็ดสิบห้า เขาต้องทิ้งงาน", "ปี 1975 เขาต้องทิ้งงาน")["cer"] == 0
    # the repeated-word bug from today: small CER but flagged as a word issue
    j = v.judge("เราเจอมากับตัวจริงจริง ฟังจบแล้ว", "เราเจอมากับตัวจริงตัวจริง ฟังจบแล้ว")
    assert j["verdict"] == "warn" and any(i["significant"] for i in j["issues"])
    # skipped half the sentence / read a phrase twice -> bad
    j = v.judge("กลับมาทีไรก็ใส่ชุดสีกากีแกมเขียว รองเท้าหนังหุ้มข้อ มอมแทบจำไม่ได้ ถ้าไม่ใช่เพราะกลิ่น",
                "กลับมาทีไรก็ใส่ชุดสีกากีแกมเขียว มอมแทบจำไม่ได้")
    assert j["verdict"] == "bad" and "สั้นกว่า" in j["note"]
    j = v.judge("เขาบอกว่าจะมา แต่ก็ไม่มาสักที", "เขาบอกว่าจะมา เขาบอกว่าจะมา แต่ก็ไม่มาสักที")
    assert j["verdict"] == "bad" and "ยาวกว่า" in j["note"]
    # drawn-out words and laughs written out by Whisper don't count against the take
    assert v.judge("ร้องไห้ [ลาก:เฮ้อ:1:fall] ตั้งแต่นั้นนายก็หายไป", "ร้องไห้ เฮ้อ ตั้งแต่นั้นนายก็หายไป")["verdict"] == "ok"
    assert v.judge("เขาหัวเราะ [laughter] ไม่หยุดเลยจริงจริง", "เขาหัวเราะ ฮ่าฮ่า ไม่หยุดเลยจริงจริง")["verdict"] == "ok"
    assert v.judge("[ลาก:หวอ:3:rise]", "หวอ")["verdict"] == "skip"
    assert v.score({"cer": 0.0, "ratio": 1.0}) < v.score({"cer": 0.2, "ratio": 1.0})


def test_take_params():
    import engine

    assert engine.take_params(0, 1.0) == (1.0, 0.0, None)
    sp, temp, seed = engine.take_params(1, 1.0)
    assert sp < 1.0 and temp == 0.0 and seed is None
    sp, temp, seed = engine.take_params(2, 1.0)
    assert sp == 1.0 and temp > 0 and seed is not None and engine.take_params(2, 1.0) == (sp, temp, seed)


# --------------------------------------------------------------------- API
@pytest.fixture(scope="module")
def env(tmp_path_factory):
    from fastapi.testclient import TestClient

    data = tmp_path_factory.mktemp("data")
    mp = pytest.MonkeyPatch()
    mp.setenv("PODCAST_TTS_MOCK", "1")
    mp.setenv("PODCAST_DATA_DIR", str(data))
    for name in ("main", "engine", "audio_utils", "verify"):
        sys.modules.pop(name, None)
    main = importlib.import_module("main")
    with TestClient(main.app, base_url="http://localhost") as client:
        end = time.time() + 10
        while client.get("/api/status").json()["engine"] != "ready" and time.time() < end:
            time.sleep(0.05)
        yield client, main, data
    mp.undo()
    for name in ("main", "engine", "verify"):
        sys.modules.pop(name, None)


def _wav():
    t = np.arange(48000) / 24000
    buf = io.BytesIO()
    sf.write(buf, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 24000, format="WAV")
    return buf.getvalue()


def _wait_job(client, pid):
    for _ in range(300):
        p = client.get(f"/api/projects/{pid}").json()
        if not p["job"] or p["job"]["state"] not in ("queued", "running"):
            # the view may have read the project just before the job's last save
            return client.get(f"/api/projects/{pid}").json()
        time.sleep(0.05)
    raise AssertionError("job did not finish")


SENTENCE = "กลับมาทีไรก็ใส่ชุดสีกากีแกมเขียว รองเท้าหนังหุ้มข้อ มอมแทบจำไม่ได้ ถ้าไม่ใช่เพราะกลิ่น"


def _project(client, script):
    v = client.post("/api/voices", data={"name": "ผู้เล่า", "ref_text": "ข้อความ"},
                    files={"file": ("v.wav", _wav(), "audio/wav")}).json()
    return client.post("/api/projects", json={"title": "ตรวจเสียง", "voice_id": v["id"], "script": script}).json()


def test_generate_checks_and_retakes_until_heard_right(env):
    client, main, data = env
    calls = []

    def hear(ref):  # first take skips half the sentence, later takes are fine
        calls.append(ref)
        return ref[:30] if len(calls) == 1 else ref

    main.verifier.fake_hear = hear
    try:
        p = _project(client, SENTENCE)
        client.put(f"/api/projects/{p['id']}", json={"settings": {"verify": "auto"}})
        client.post(f"/api/projects/{p['id']}/generate", json={"mode": "missing"})
        p = _wait_job(client, p["id"])
        seg = p["segments"][0]
        assert seg["state"] == "done"
        assert seg["check"]["verdict"] == "ok" and seg["take"] == 1
        assert [t["verdict"] for t in seg["takes"]] == ["bad", "ok"]  # stopped once a take was heard right
        assert p["job"]["retaken"] == 1 and p["check_counts"]["ok"] == 1
        seg_dir = data / "projects" / p["id"] / "segments"
        assert {f.name for f in seg_dir.glob("*.take*.wav")} == {f"{seg['id']}.take0.wav", f"{seg['id']}.take1.wav"}
        # take audio + the user may pick the other take
        assert client.get(f"/api/projects/{p['id']}/segments/{seg['id']}/takes/0/audio").status_code == 200
        r = client.post(f"/api/projects/{p['id']}/segments/{seg['id']}/takes/0/use").json()
        assert r["take"] == 0 and r["check"]["verdict"] == "bad" and r["check"]["chosen_by_user"]
        assert client.post(f"/api/projects/{p['id']}/segments/{seg['id']}/takes/7/use").status_code == 404
    finally:
        main.verifier.fake_hear = None


def test_check_only_mode_flags_without_retaking(env):
    client, main, _ = env
    main.verifier.fake_hear = lambda ref: ref[:25]
    try:
        p = _project(client, SENTENCE)
        client.put(f"/api/projects/{p['id']}", json={"settings": {"verify": "check"}})
        assert client.put(f"/api/projects/{p['id']}", json={"settings": {"verify": "x"}}).status_code == 400
        client.post(f"/api/projects/{p['id']}/generate", json={"mode": "missing"})
        p = _wait_job(client, p["id"])
        seg = p["segments"][0]
        assert seg["check"]["verdict"] == "bad" and not seg["takes"]
        assert p["check_counts"]["bad"] == 1 and p["job"]["flagged"] == 1
        # verify-only job on existing audio (Whisper now hears it right)
        main.verifier.fake_hear = None
        r = client.post(f"/api/projects/{p['id']}/verify", json={"mode": "all"}).json()
        assert r["job"]["kind"] == "verify"
        p = _wait_job(client, p["id"])
        assert p["segments"][0]["check"]["verdict"] == "ok", (p["job"], p["segments"][0]["check"])
        # manual retake: makes every take even when the first is fine
        r = client.post(f"/api/projects/{p['id']}/retake", json={"mode": "ids", "ids": [seg["id"]]}).json()
        p = _wait_job(client, p["id"])
        assert len(p["segments"][0]["takes"]) == main.MAX_TAKES
        assert len({t["n"] for t in p["segments"][0]["takes"]}) == main.MAX_TAKES
    finally:
        main.verifier.fake_hear = None


def test_off_mode_and_stale_check(env):
    client, main, _ = env
    p = _project(client, SENTENCE)
    client.put(f"/api/projects/{p['id']}", json={"settings": {"verify": "off"}})
    client.post(f"/api/projects/{p['id']}/generate", json={"mode": "missing"})
    p = _wait_job(client, p["id"])
    assert p["segments"][0]["check"] is None and p["check_counts"]["unchecked"] == 1, (
        p["job"], p["segments"][0]["state"], p["segments"][0].get("error"), p["check_counts"])
    # a check made for older audio is not shown for new audio
    client.put(f"/api/projects/{p['id']}", json={"settings": {"verify": "check"}})
    client.post(f"/api/projects/{p['id']}/verify", json={"mode": "unchecked"})
    p = _wait_job(client, p["id"])
    assert p["segments"][0]["check"]["verdict"] == "ok"
    client.put(f"/api/projects/{p['id']}", json={"settings": {"speed": 1.2}})  # audio now stale
    p = client.get(f"/api/projects/{p['id']}").json()
    assert p["segments"][0]["state"] == "stale" and p["segments"][0]["check"] is None


def test_whisper_failure_never_fails_the_sentence(env, monkeypatch):
    client, main, _ = env

    def boom(*a, **k):
        raise RuntimeError("โหลด Whisper ไม่สำเร็จ")

    monkeypatch.setattr(main.verifier, "transcribe_words", boom)
    p = _project(client, SENTENCE)
    client.put(f"/api/projects/{p['id']}", json={"settings": {"verify": "auto"}})
    client.post(f"/api/projects/{p['id']}/generate", json={"mode": "missing"})
    p = _wait_job(client, p["id"])
    seg = p["segments"][0]
    assert seg["state"] == "done" and seg["check"]["verdict"] == "error" and "Whisper" in seg["check"]["note"]


def test_homophones_from_real_checks_are_not_flagged():
    """Whisper's sound-alike spellings seen on the user's episode (2026-11-13)."""
    import verify as v

    for ref, heard in [
        ("นายไม่ใช่คนรวยครับ เป็นคนหนุ่มธรรมดา", "ในไม่ใช่คนรวยครับ เป็นคนหนุ่มธรรมดา"),
        ("ข้าไม่รู้หรอก ข้าแค่ได้ยินมา", "ค่าไม่รู้หรอก ค่าแค่ได้ยินมา"),
        ("มอมวิ่งเข้าไปหานายผู้หญิง แล้วนั่งลงข้างข้าง", "หม่อมวิ่งเข้าไปหาในผู้หญิง แล้วนั่งลงข้างข้าง"),
        ("เด็กน้อยลูบหัวมันเบาเบา แล้วยิ้ม", "เด็กน้อยรูปหัวมันเบาเบา แล้วยิ้ม"),
    ]:
        assert v.judge(ref, heard)["verdict"] == "ok", (ref, v.judge(ref, heard))
    # a long เฮ้อ written as เฮ้เฮ้เฮ้ is the drawn-out word, not extra speech
    j = v.judge("ร้องไห้ [ลาก:เฮ้อ:1:fall] ตั้งแต่นั้นนายก็หายไป", "ร้องไห้เฮ้เฮ้เฮ้เฮ้ตั้งแต่นั้นนายก็หายไป")
    assert j["verdict"] == "ok"


def test_approve_and_learn_misheard_pair(env):
    client, main, data = env
    sentence = "ไอ้ดิ๊กมันวิ่งตามรถไปจนสุดถนน แล้วก็หยุดยืนมองอยู่นาน"
    main.verifier.fake_hear = lambda ref: ref.replace("ไอ้ดิ๊ก", "ไอ้ดึก")
    try:
        p = _project(client, sentence + "\n\n" + "เช้าวันต่อมาไอ้ดิ๊กก็กลับมานอนหน้าบ้านเหมือนเดิมทุกวัน")
        client.put(f"/api/projects/{p['id']}", json={"settings": {"verify": "check"}})
        client.post(f"/api/projects/{p['id']}/generate", json={"mode": "missing"})
        p = _wait_job(client, p["id"])
        assert [s["check"]["verdict"] for s in p["segments"]] == ["warn", "warn"]
        sid = p["segments"][0]["id"]
        r = client.post(f"/api/projects/{p['id']}/segments/{sid}/approve", json={"approved": True}).json()
        assert r["check"]["approved"] and r["learned"] == 1
        p = client.get(f"/api/projects/{p['id']}").json()
        # the same mishearing in the other sentence is no longer flagged
        assert p["segments"][1]["check"]["verdict"] == "ok"
        assert p["check_counts"]["ok"] == 2 and p["check_counts"]["approved"] == 1
        assert ["ดิ๊ก", "ดึก"] in client.get("/api/verify/accepted").json()["pairs"]
        # undo
        r = client.post(f"/api/projects/{p['id']}/segments/{sid}/approve", json={"approved": False}).json()
        assert not r["check"]["approved"]
        # approve all warn at once
        client.put("/api/verify/accepted", json={"pairs": []})
        p = client.get(f"/api/projects/{p['id']}").json()
        assert p["check_counts"]["warn"] == 2
        r = client.post(f"/api/projects/{p['id']}/approve", json={"verdict": "warn", "learn": False}).json()
        assert r["approved"] == 2 and r["project"]["check_counts"]["warn"] == 0
        # new audio drops the approval (it was for the old audio)
        client.put(f"/api/projects/{p['id']}", json={"settings": {"speed": 1.1}})
        assert client.get(f"/api/projects/{p['id']}").json()["segments"][0]["check"] is None
    finally:
        main.verifier.fake_hear = None
        client.put("/api/verify/accepted", json={"pairs": []})
