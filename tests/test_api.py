"""API integration tests with PODCAST_TTS_MOCK=1 and a temporary data folder.

No model, GPU, network or credentials needed. Covers the voice / preview /
generate / export path and the error handling around uploads.
"""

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


@pytest.fixture(scope="module")
def app_env(tmp_path_factory):
    from fastapi.testclient import TestClient

    data = tmp_path_factory.mktemp("data")
    mp = pytest.MonkeyPatch()
    mp.setenv("PODCAST_TTS_MOCK", "1")
    mp.setenv("PODCAST_DATA_DIR", str(data))
    mp.setenv("PODCAST_MAX_REF_MB", "1")
    for name in ("main", "engine", "audio_utils"):
        sys.modules.pop(name, None)
    main = importlib.import_module("main")
    with TestClient(main.app, base_url="http://localhost") as client:  # app only answers localhost
        _wait(lambda: client.get("/api/status").json()["engine"] == "ready")
        yield client, main, data
    mp.undo()
    for name in ("main", "engine"):
        sys.modules.pop(name, None)


def _wait(cond, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def _wav_bytes(seconds=2.0, sr=24000):
    t = np.arange(int(seconds * sr)) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def _voice_dirs(data):
    return sorted(p.name for p in (data / "voices").iterdir())


def _make_voice(client, ref_text=""):
    r = client.post("/api/voices", data={"name": "ทดสอบ", "ref_text": ref_text},
                    files={"file": ("clip.wav", _wav_bytes(), "audio/wav")})
    assert r.status_code == 200, r.text
    return r.json()


# --------------------------------------------------------------------- status


def test_status_contract(app_env):
    client, _, _ = app_env
    s = client.get("/api/status").json()
    assert {"engine", "device", "error", "mock", "model", "asr_loaded"} <= s.keys()
    assert s["engine"] == "ready" and s["mock"] is True


def test_engine_reload_after_error(app_env):
    client, main, _ = app_env
    main.engine.state, main.engine.error = "error", "OSError: simulated"
    try:
        r = client.post("/api/voices", data={"name": "x", "ref_text": "ข้อความ"},
                        files={"file": ("clip.wav", _wav_bytes(), "audio/wav")})
        assert r.status_code == 400 and "simulated" in r.json()["detail"]
        assert client.post("/api/engine/load").status_code == 200
        _wait(lambda: client.get("/api/status").json()["engine"] == "ready")
        assert client.get("/api/status").json()["error"] is None
    finally:
        main.engine.state, main.engine.error = "ready", None


# --------------------------------------------------------------------- voices


def test_create_voice_auto_transcribed(app_env):
    client, _, data = app_env
    meta = _make_voice(client)
    assert meta["auto_transcribed"] is True and meta["ref_text"]
    assert meta["ref_seconds"] == pytest.approx(2.0, abs=0.05)
    d = data / "voices" / meta["id"]
    assert (d / "prompt.pt").exists() and (d / "ref.wav").exists()
    assert not [p for p in d.iterdir() if p.name.endswith(".tmp")]


def test_create_voice_with_text_keeps_text(app_env):
    client, _, _ = app_env
    meta = _make_voice(client, "สวัสดีครับ ผมชื่อทดสอบ")
    assert meta["ref_text"] == "สวัสดีครับ ผมชื่อทดสอบ"
    assert meta["auto_transcribed"] is False


def test_empty_upload_rejected_and_cleaned_up(app_env):
    client, _, data = app_env
    before = _voice_dirs(data)
    r = client.post("/api/voices", data={"name": "x"}, files={"file": ("clip.wav", b"", "audio/wav")})
    assert r.status_code == 400
    assert _voice_dirs(data) == before


def test_oversized_upload_rejected_and_cleaned_up(app_env):
    client, _, data = app_env
    before = _voice_dirs(data)
    big = b"\0" * (1024 * 1024 + 10)  # limit set to 1 MB in this module
    r = client.post("/api/voices", data={"name": "x"}, files={"file": ("clip.wav", big, "audio/wav")})
    assert r.status_code == 413
    assert _voice_dirs(data) == before


def test_engine_failure_cleans_up_voice_folder(app_env, monkeypatch):
    client, main, data = app_env
    before = _voice_dirs(data)

    def boom(*a, **k):
        raise RuntimeError("decoder exploded")

    monkeypatch.setattr(main.engine, "create_prompt", boom)
    r = client.post("/api/voices", data={"name": "x"}, files={"file": ("clip.wav", _wav_bytes(), "audio/wav")})
    assert r.status_code == 400 and "decoder exploded" in r.json()["detail"]
    assert _voice_dirs(data) == before


def test_odd_extension_is_sanitised(app_env):
    client, _, data = app_env
    r = client.post("/api/voices", data={"name": "x", "ref_text": "ข้อความ"},
                    files={"file": ("clip.w@v!", _wav_bytes(), "audio/wav")})
    assert r.status_code == 200
    assert r.json()["ref_file"] == "ref.wav"


def test_mood_upload_failure_keeps_voice_intact(app_env):
    client, _, data = app_env
    meta = _make_voice(client, "ข้อความหลัก")
    r = client.post(f"/api/voices/{meta['id']}/moods", data={"mood": "ตื่นเต้น"},
                    files={"file": ("m.wav", b"", "audio/wav")})
    assert r.status_code == 400
    moods = data / "voices" / meta["id"] / "moods"
    assert not moods.exists() or not list(moods.iterdir())
    r = client.post(f"/api/voices/{meta['id']}/moods", data={"mood": "ตื่นเต้น", "ref_text": "ว้าว"},
                    files={"file": ("m.wav", _wav_bytes(), "audio/wav")})
    assert r.status_code == 200 and "ตื่นเต้น" in r.json()["moods"]


# -------------------------------------------------------------------- preview


def test_preview_returns_wav_and_leaves_no_file(app_env):
    client, _, data = app_env
    meta = _make_voice(client, "ข้อความ")
    r = client.post(f"/api/voices/{meta['id']}/preview", json={"text": "สวัสดีครับ"})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    audio, sr = sf.read(io.BytesIO(r.content))
    assert sr == 24000 and len(audio) > 0
    assert not list(data.glob(f"preview-{meta['id']}*"))


def test_preview_missing_prompt_is_400(app_env):
    client, _, data = app_env
    meta = _make_voice(client, "ข้อความ")
    (data / "voices" / meta["id"] / "prompt.pt").rename(data / "voices" / meta["id"] / "moved.pt")
    r = client.post(f"/api/voices/{meta['id']}/preview", json={"text": "สวัสดี"})
    assert r.status_code == 400 and "prompt" in r.json()["detail"]


# ---------------------------------------------------------- generate + export


def test_generate_and_export_episode(app_env):
    client, _, _ = app_env
    meta = _make_voice(client, "ข้อความ")
    script = "สวัสดีครับท่านผู้ฟัง วันนี้เราจะเล่าเรื่องสนุก\n\nย่อหน้าที่สองสั้นๆ ครับ"
    p = client.post("/api/projects", json={"title": "ตอนทดสอบ", "voice_id": meta["id"], "script": script}).json()
    assert p["segments"]
    r = client.post(f"/api/projects/{p['id']}/generate", json={"mode": "missing"})
    assert r.status_code == 200 and r.json()["job"]
    _wait(lambda: (client.get(f"/api/projects/{p['id']}").json()["job"] or {}).get("state") == "finished", 30)
    view = client.get(f"/api/projects/{p['id']}").json()
    assert view["counts"]["done"] == len(view["segments"]) and view["counts"]["error"] == 0
    seg = view["segments"][0]["id"]
    assert client.get(f"/api/projects/{p['id']}/segments/{seg}/audio").status_code == 200
    out = client.post(f"/api/projects/{p['id']}/export", json={"format": "wav"}).json()
    wav = client.get(out["url"])
    assert wav.status_code == 200
    audio, sr = sf.read(io.BytesIO(wav.content))
    assert len(audio) / sr > 1.0


def test_generate_without_voice_is_400(app_env):
    client, _, _ = app_env
    p = client.post("/api/projects", json={"title": "ไม่มีเสียง", "script": "สวัสดีครับ"}).json()
    assert client.post(f"/api/projects/{p['id']}/generate", json={}).status_code == 400


def test_bad_ids_rejected(app_env):
    client, _, _ = app_env
    assert client.get("/api/projects/..%2Fetc").status_code in (400, 404)
    assert client.put("/api/voices/bad.id", json={"name": "x"}).status_code == 400


def test_quality_24_steps_offered_and_used(app_env, monkeypatch):
    """The quality menu offers 16 / 24 / 32 and the chosen value reaches the engine."""
    client, main, _ = app_env
    html = client.get("/").text
    for v in ("32", "24", "16"):
        assert f'<option value="{v}">' in html
    meta = _make_voice(client, "ข้อความ")
    p = client.post("/api/projects", json={"title": "24 ขั้น", "voice_id": meta["id"], "script": "สวัสดีครับ"}).json()
    r = client.put(f"/api/projects/{p['id']}", json={"settings": {"num_step": 24}})
    assert r.status_code == 200 and r.json()["settings"]["num_step"] == 24
    seen = []
    real = main.engine.synthesize

    def spy(text, prompt, speed=1.0, num_step=32, timeout=None):
        seen.append(num_step)
        return real(text, prompt, speed, num_step, timeout)

    monkeypatch.setattr(main.engine, "synthesize", spy)
    client.post(f"/api/projects/{p['id']}/generate", json={"mode": "all"})
    _wait(lambda: (client.get(f"/api/projects/{p['id']}").json()["job"] or {}).get("state") == "finished", 30)
    assert seen and set(seen) == {24}


def test_voice_tag_reads_with_another_voice_and_its_moods(app_env, monkeypatch):
    client, main, _ = app_env
    wav = ("clip.wav", _wav_bytes(), "audio/wav")
    narrator = client.post("/api/voices", data={"name": "ผู้เล่าหลัก", "ref_text": "ข้อความ"}, files={"file": wav}).json()
    grandma = client.post("/api/voices", data={"name": "V05 ยาย 53", "ref_text": "ข้อความ"}, files={"file": wav}).json()
    r = client.post(f"/api/voices/{grandma['id']}/moods", data={"mood": "เศร้า", "ref_text": "ข้อความ"}, files={"file": wav})
    assert r.status_code == 200, r.text
    script = "ผู้เล่าเริ่ม\n\n[เสียง V05][เศร้า] หลานเอ๊ย ยายเหนื่อยแล้ว\n\n[เสียง ไม่มีเสียงนี้] ประโยคนี้ใช้เสียงหลัก"
    p = client.post("/api/projects", json={"title": "หลายเสียง", "voice_id": narrator["id"], "script": script}).json()
    segs = p["segments"]
    assert [s["voice_used"] for s in segs] == [None, "V05 ยาย 53", None]
    assert segs[1]["voice_id_used"] == grandma["id"] and segs[1]["mood_used"] == "เศร้า"
    assert segs[1]["mood_warning"] is None and segs[1]["voice_warning"] is None
    assert segs[0]["voice_id_used"] == narrator["id"]
    assert "ไม่มีเสียงนี้" in segs[2]["voice_warning"] and segs[2]["voice_id_used"] == narrator["id"]

    used = []
    real = main.engine.synthesize
    monkeypatch.setattr(main.engine, "synthesize", lambda text, prompt, *a, **k: used.append((text, str(prompt))) or real(text, prompt, *a, **k))
    client.post(f"/api/projects/{p['id']}/generate", json={"mode": "missing"})
    _wait(lambda: (client.get(f"/api/projects/{p['id']}").json()["job"] or {}).get("state") == "finished", 30)
    by_text = dict(used)
    mood_dir = client.get("/api/voices").json()
    grandma_now = next(v for v in mood_dir if v["id"] == grandma["id"])
    assert by_text["ผู้เล่าเริ่ม"].endswith(f"{narrator['id']}/prompt.pt")
    assert f"{grandma['id']}/moods/{grandma_now['moods']['เศร้า']['dir']}/prompt.pt" in by_text["หลานเอ๊ย ยายเหนื่อยแล้ว"]
    view = client.get(f"/api/projects/{p['id']}").json()
    assert view["counts"]["done"] == 3

    # changing the voice in the script makes only that sentence need new audio
    script2 = script.replace("[เสียง V05][เศร้า]", "[เสียงหลัก]")
    client.put(f"/api/projects/{p['id']}", json={"script": script2})
    states = [s["state"] for s in client.get(f"/api/projects/{p['id']}").json()["segments"]]
    assert states == ["done", "pending", "done"]


def test_voice_menu_overrides_the_script_voice(app_env):
    client, _, _ = app_env
    wav = ("clip.wav", _wav_bytes(), "audio/wav")
    narrator = client.post("/api/voices", data={"name": "ผู้เล่าเมนู", "ref_text": "ข้อความ"}, files={"file": wav}).json()
    mom = client.post("/api/voices", data={"name": "แม่เมนู 46", "ref_text": "ข้อความ"}, files={"file": wav}).json()
    script = "ผู้เล่าพูด\n\n[เสียง แม่เมนู][เศร้า] ไปเถิดลูก"
    p = client.post("/api/projects", json={"title": "เมนูเสียง", "voice_id": narrator["id"], "script": script}).json()
    first, second = p["segments"]
    url = f"/api/projects/{p['id']}/segments"

    seg = client.patch(f"{url}/{first['id']}", json={"voice": mom["id"]}).json()  # narrator line -> mom
    assert seg["voice_id_used"] == mom["id"] and seg["voice_used"] == "แม่เมนู 46" and seg["voice_override"] == mom["id"]
    seg = client.patch(f"{url}/{second['id']}", json={"voice": ""}).json()  # tagged line -> episode voice
    assert seg["voice_id_used"] == narrator["id"] and seg["voice_used"] is None
    assert seg["mood_warning"]  # the narrator has no "เศร้า" clip: told, main clip used
    assert client.patch(f"{url}/{second['id']}", json={"voice": "nope"}).status_code == 404

    # the choice survives re-splitting the script
    client.put(f"/api/projects/{p['id']}", json={"script": script + "\n\nย่อหน้าใหม่"})
    segs = client.get(f"/api/projects/{p['id']}").json()["segments"]
    assert [s["voice_id_used"] for s in segs] == [mom["id"], narrator["id"], narrator["id"]]

    seg = client.patch(f"{url}/{second['id']}", json={"voice": "__script__"}).json()  # back to the tag
    assert seg["voice_override"] is None and seg["voice_id_used"] == mom["id"]
