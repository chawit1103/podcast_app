"""Quick checks without a model, risk-word listening and the word-review store."""

import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pytest

SERVER = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(SERVER))

from test_verify import SENTENCE, _project, _wait_job  # noqa: E402

SR = 24000


def _speech(sec, sr=SR, pad=0.1):
    """A tone with fades and the ~0.1 s of silence every generated sentence has."""
    t = np.arange(int(sec * sr)) / sr
    env = np.minimum(1, np.minimum(t, sec - t) / 0.05)
    z = np.zeros(int(pad * sr), np.float32)
    return np.concatenate([z, (0.3 * np.sin(2 * np.pi * 180 * t) * env).astype(np.float32), z])


def test_quick_analyze_flags():
    import quick_check as q

    text = "ก" * 40
    ok = q.analyze(_speech(3.0), SR, text)
    assert ok["flags"] == [] and 12 < ok["cps"] < 15 and ok["onset"] < 0.15
    gap = q.analyze(np.concatenate([_speech(1.0), np.zeros(int(2.0 * SR), np.float32), _speech(1.0)]), SR, text)
    assert "gap" in gap["flags"]
    cut = _speech(3.0, pad=0)
    cut[-int(0.2 * SR):] = 0.3
    assert "cut" in q.analyze(cut, SR, text)["flags"]
    assert "silent" in q.analyze(np.zeros(SR, np.float32), SR, text)["flags"]
    # rate is judged against the rest of the episode
    recs = [q.analyze(_speech(3.0), SR, text) for _ in range(8)] + [q.analyze(_speech(8.0), SR, text)]
    verdicts = q.judge_all(recs, [1.0] * len(recs))
    assert [v["verdict"] for v in verdicts[:8]] == ["ok"] * 8
    assert verdicts[-1]["flags"] == ["slow"]
    # tags (laughs, drawn-out words) make the rate meaningless: not judged
    tagged = q.analyze(_speech(8.0), SR, text + " [laughter]")
    assert q.judge(tagged, recs and q.reference_rate(recs))["verdict"] == "ok"


def test_risky_words_and_review_store(tmp_path):
    import risk_words as rw

    rw.init(tmp_path)
    found = dict(rw.risky_words("ท่านตวลสเลงพบฤๅษีที่อังกฤษ", "ท่านตวลสเลงพบฤๅษีที่อังกฤษ"))
    assert found == {"ตวลสเลง": "unknown", "ฤๅษี": "ru"}  # อังกฤษ is common: read right
    assert rw.sentence_risks({"tts_text": "แมวกินปลา", "text": "แมวกินปลา"}) == []
    # ✗ makes a normal word risky (also once its reading replaced it in the model text)
    rw.mark("แมว", "p1", ok=False)
    assert rw.sentence_risks({"tts_text": "แหมวกินปลา", "text": "แมวกินปลา"}) == [{"word": "แมว", "reason": "learned"}]
    # ✓ in two episodes: not listed any more
    rw.mark("แมว", "p1", ok=True)
    assert rw.ok_here("แมว", "p1") and not rw.ok_here("แมว", "p2")
    assert rw.sentence_risks({"tts_text": "แมวกินปลา", "text": "แมวกินปลา"})
    rw.mark("แมว", "p2", ok=True)
    assert rw.sentence_risks({"tts_text": "แมวกินปลา", "text": "แมวกินปลา"}) == []
    rw.init(tmp_path)  # saved to disk
    assert rw.confirmed("แมว")


def test_locate_word():
    import verify as v

    text = "วันนี้คุณยายไหลเดินไปตลาด"
    times = v._even_times(text, 2.6)
    at = v.locate("ยายไหล", text, text, {"word_times": times}, None, 2.6)
    assert not at["approx"] and 0.4 < at["start"] < 1.0 and at["end"] < 1.8
    approx = v.locate("ตลาด", text, text, None, {"onset": 0.1, "offset": 2.5}, 2.6)
    assert approx["approx"] and approx["end"] == 2.6
    # the word was replaced by its reading in the model text: found in the shown text
    assert v.locate("ไหล", "วันนี้คุณยายหลายเดินไปตลาด", text, None, None, 2.6)["approx"]
    assert v.locate("ไม่มี", text, text, None, None, 2.6) is None


# --------------------------------------------------------------------- API
@pytest.fixture(scope="module")
def env(tmp_path_factory):
    from fastapi.testclient import TestClient

    data = tmp_path_factory.mktemp("data")
    mp = pytest.MonkeyPatch()
    mp.setenv("PODCAST_TTS_MOCK", "1")
    mp.setenv("PODCAST_DATA_DIR", str(data))
    for name in ("main", "engine", "audio_utils", "verify", "risk_words"):
        sys.modules.pop(name, None)
    main = importlib.import_module("main")
    with TestClient(main.app, base_url="http://localhost") as client:
        end = time.time() + 10
        while client.get("/api/status").json()["engine"] != "ready" and time.time() < end:
            time.sleep(0.05)
        yield client, main, data
    mp.undo()
    for name in ("main", "engine", "verify", "risk_words"):
        sys.modules.pop(name, None)


RISKY = "แล้วท่านตวลสเลงก็เดินทางมาถึงเมืองนี้ในคืนที่ฝนตกหนัก"


def test_default_mode_is_off_and_never_checks(env):
    """Checking is off by default: the user listens to every sentence anyway."""
    client, main, _ = env
    heard = []
    main.verifier.fake_hear = lambda ref: heard.append(ref) or ref
    try:
        p = _project(client, SENTENCE)
        assert p["settings"]["verify"] == "off"
        client.post(f"/api/projects/{p['id']}/generate", json={"mode": "missing"})
        p = _wait_job(client, p["id"])
        seg = p["segments"][0]
        assert seg["state"] == "done" and seg["check"] is None and seg["quick"] is None
        assert heard == []
    finally:
        main.verifier.fake_hear = None


def test_quick_mode_never_calls_whisper(env):
    client, main, _ = env
    heard = []
    main.verifier.fake_hear = lambda ref: heard.append(ref) or ref
    try:
        p = _project(client, SENTENCE)
        client.put(f"/api/projects/{p['id']}", json={"settings": {"verify": "quick"}})
        client.post(f"/api/projects/{p['id']}/generate", json={"mode": "missing"})
        p = _wait_job(client, p["id"])
        seg = p["segments"][0]
        assert seg["state"] == "done" and seg["check"] is None and seg["quick"]["verdict"] in ("ok", "warn")
        assert heard == [] and "quick_warn" in p["check_counts"]
    finally:
        main.verifier.fake_hear = None


def test_risk_mode_listens_after_render_only_to_risky_sentences(env):
    client, main, _ = env
    heard = []
    main.verifier.fake_hear = lambda ref: heard.append(ref) or ref
    try:
        p = _project(client, SENTENCE + "\n\n" + RISKY)
        client.put(f"/api/projects/{p['id']}", json={"settings": {"verify": "risk"}})
        client.post(f"/api/projects/{p['id']}/generate", json={"mode": "missing"})
        p = _wait_job(client, p["id"])
        plain, risky = p["segments"]
        assert plain["check"] is None and risky["check"]["verdict"] == "ok"
        assert [r["word"] for r in risky["risks"]] == ["ตวลสเลง"] and len(heard) == 1
        assert p["job"]["kind"] == "verify" and "word_times" not in risky["check"]
        assert p["check_counts"]["risky"] == 1

        # word review: a clip of the word, ✓ / ✗ with a reading
        r = client.get(f"/api/projects/{p['id']}/risk-review").json()
        it = next(i for i in r["items"] if i["word"] == "ตวลสเลง")
        place = it["places"][0]
        assert place["id"] == risky["id"] and place["approx"] is False and place["end"] > place["start"]
        clip = client.get(f"/api/projects/{p['id']}/segments/{risky['id']}/clip",
                          params={"start": place["start"], "end": place["end"]})
        assert clip.status_code == 200 and clip.headers["content-type"] == "audio/wav"
        assert client.get(f"/api/projects/{p['id']}/segments/{risky['id']}/clip",
                          params={"start": 1, "end": 1}).status_code == 400

        r = client.post(f"/api/projects/{p['id']}/risk-review", json={"word": "ตวลสเลง", "ok": True}).json()
        assert r["project"]["check_counts"]["risky"] == 0
        r = client.post(f"/api/projects/{p['id']}/risk-review",
                        json={"word": "ตวลสเลง", "ok": False, "reading": "ตวน-สะ-เลง"}).json()
        assert r["affected"] == [risky["id"]]
        seg = r["project"]["segments"][1]
        assert seg["state"] == "stale" and "ตวน-สะ-เลง" in seg["tts_text"].replace(" ", "") or "ตวนสะเลง" in seg["tts_text"]
        assert client.get("/api/dictionary").json()["user"]["ตวลสเลง"] == "ตวน-สะ-เลง"
        # still listed (learned) until confirmed again
        assert [x["reason"] for x in seg["risks"]] == ["learned"]
    finally:
        main.verifier.fake_hear = None


def test_check_mode_runs_whisper_after_render_and_risky_pick(env):
    client, main, _ = env
    order = []
    orig = main.engine.synthesize

    def synth(*a, **k):
        order.append("tts")
        return orig(*a, **k)

    main.verifier.fake_hear = lambda ref: order.append("asr") or ref
    main.engine.synthesize = synth
    try:
        p = _project(client, SENTENCE + "\n\n" + RISKY + "\n\nฝนตกหนักมากในคืนนั้นจนไม่มีใครกล้าออกจากบ้านเลยสักคน")
        client.put(f"/api/projects/{p['id']}", json={"settings": {"verify": "check"}})
        client.post(f"/api/projects/{p['id']}/generate", json={"mode": "missing"})
        p = _wait_job(client, p["id"])
        assert order == ["tts"] * 3 + ["asr"] * 3  # every sentence made before any listening
        assert all(s["check"]["verdict"] == "ok" for s in p["segments"])
        # "risky" picks only risky sentences that Whisper has not heard yet
        client.put(f"/api/projects/{p['id']}", json={"settings": {"verify": "off"}})
        assert client.post(f"/api/projects/{p['id']}/verify", json={"mode": "risky"}).json()["job"] is None
    finally:
        main.verifier.fake_hear = None
        main.engine.synthesize = orig
