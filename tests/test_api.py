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
    # paths compared with "/" on every OS (Windows uses "\\")
    monkeypatch.setattr(main.engine, "synthesize", lambda text, prompt, *a, **k: used.append((text, Path(prompt).as_posix())) or real(text, prompt, *a, **k))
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


def test_stretch_tag_generates_and_method_setting(app_env, monkeypatch):
    """[ลาก ...] makes the word a separate model call; changing the method only
    marks sentences with the tag as needing regeneration."""
    client, main, _ = app_env
    assert '<select id="s-stretch">' in client.get("/").text
    assert "world_available" in client.get("/api/presets").json()
    meta = _make_voice(client, "ข้อความ")
    script = "รถวิ่งผ่านหน้าบ้านไป [ลาก บรื้น 2 สั่น] แล้วก็เงียบ\n\nย่อหน้าธรรมดาไม่มีแท็ก"
    p = client.post("/api/projects", json={"title": "เสียงลาก", "voice_id": meta["id"], "script": script}).json()
    assert p["settings"]["stretch_method"] == "psola"
    seen = []
    real = main.engine.synthesize

    def spy(text, prompt, speed=1.0, num_step=32, timeout=None):
        seen.append(text)
        return real(text, prompt, speed, num_step, timeout)

    monkeypatch.setattr(main.engine, "synthesize", spy)
    client.post(f"/api/projects/{p['id']}/generate", json={"mode": "all"})
    _wait(lambda: (client.get(f"/api/projects/{p['id']}").json()["job"] or {}).get("state") == "finished", 30)
    assert "บรื้น" in seen and not any("[ลาก" in t for t in seen)
    view = client.get(f"/api/projects/{p['id']}").json()
    assert view["counts"]["done"] == 2 and view["segments"][0]["tag_warning"] is None

    assert client.put(f"/api/projects/{p['id']}", json={"settings": {"stretch_method": "nope"}}).status_code == 400
    view = client.put(f"/api/projects/{p['id']}", json={"settings": {"stretch_method": "world"}}).json()
    assert view["settings"]["stretch_method"] == "world"
    states = [s["state"] for s in view["segments"]]
    assert states == ["stale", "done"]


def test_stretch_tag_typo_and_unknown_style(app_env):
    client, _, _ = app_env
    meta = _make_voice(client, "ข้อความ")
    script = "ประตูเปิด [ลาก เอี๊ยด 1 ขี้น]\n\nรถวิ่ง [ลาก บรื้น 2 ยาวๆ]"
    p = client.post("/api/projects", json={"title": "พิมพ์ผิด", "voice_id": meta["id"], "script": script}).json()
    a, b = p["segments"]
    assert "[ลาก:เอี๊ยด:1:rise]" in a["tts_text"] and a["tag_warning"] is None
    assert "[ลาก:บรื้น:2:]" in b["tts_text"] and "ยาวๆ" in b["tag_warning"]


def test_english_mood_tag_uses_the_thai_clip_and_tag_samples(app_env):
    client, main, data = app_env
    wav = ("clip.wav", _wav_bytes(), "audio/wav")
    v = client.post("/api/voices", data={"name": "ทดสอบแท็ก", "ref_text": "ข้อความ"}, files={"file": wav}).json()
    client.post(f"/api/voices/{v['id']}/moods", data={"mood": "ดีใจ", "ref_text": "ข้อความ"}, files={"file": wav})
    p = client.post("/api/projects", json={"title": "แท็กอังกฤษ", "voice_id": v["id"],
                                           "script": "[excited] ข่าวดีมาก\n\n[whispers] เบาๆ นะ"}).json()
    a, b = p["segments"]
    assert a["mood_used"] == "ดีใจ" and a["mood_warning"] is None  # no ตื่นเต้น clip: ดีใจ is next in line
    assert b["mood_used"] == "" and b["mood_warning"]  # no whisper clip: main clip, with a warning

    pr = client.get("/api/presets").json()
    keys = {t["key"] for t in pr["tags"]["tags"]}
    assert {"laughs", "excited", "long-pause", "drawn-shaky"} <= keys

    q = {"voice": v["id"]}
    assert client.post("/api/tag-samples/status", json=q).json()["laughs"] == {"tagged": False, "plain": False}
    r = client.post("/api/tag-samples/laughs/tagged", json=q)
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    assert sf.read(io.BytesIO(r.content))[0].size > 0
    assert client.post("/api/tag-samples/status", json=q).json()["laughs"]["tagged"] is True
    assert client.post("/api/tag-samples/long-pause/plain", json=q).status_code == 200
    assert client.post("/api/tag-samples/nope/tagged", json=q).status_code == 404
    assert client.post("/api/tag-samples/laughs/other", json=q).status_code == 404
    assert client.post("/api/tag-samples/laughs/tagged", json={"voice": "missing"}).status_code == 404
    assert (data / "cache" / "tag_samples" / v["id"]).is_dir()

    # the plain variant is the same words without tags
    t = main._TAGS_BY_KEY["long-pause"]
    assert main.tag_sample_script(t, "plain", None) == "และผลการตรวจก็ออกมาว่า ไม่ใช่ลูกของเขา"


def _sfx_wav(seconds=0.6, freq=880, sr=44100):
    t = np.arange(int(seconds * sr)) / sr
    x = np.concatenate([np.zeros(int(0.3 * sr)), 0.5 * np.sin(2 * np.pi * freq * t), np.zeros(int(0.3 * sr))])
    buf = io.BytesIO()
    sf.write(buf, x.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def test_sound_effect_library_inserts_clips(app_env):
    client, main, data = app_env
    wav = ("clip.wav", _wav_bytes(), "audio/wav")
    v = client.post("/api/voices", data={"name": "ผู้เล่าเสียงประกอบ", "ref_text": "ข้อความ"}, files={"file": wav}).json()
    script = "ผู้เล่าเริ่มเล่า\n\n[door creaking]\n\nประตูเปิดออก [door creaking] แล้วเขาก็เข้ามา"
    p = client.post("/api/projects", json={"title": "เสียงประกอบ", "voice_id": v["id"], "script": script}).json()
    assert len(p["segments"]) == 2 and "door creaking" in p["segments"][1]["text"]  # not in the library yet: skipped
    assert p["segments"][1]["tag_warning"]

    # reserved names and bad files are refused
    fx = ("door.wav", _sfx_wav(), "audio/wav")
    assert client.post("/api/sfx", data={"name": "pause"}, files={"file": fx}).status_code == 400
    assert client.post("/api/sfx", data={"name": "door creaking"},
                       files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 400
    r = client.post("/api/sfx", data={"name": "Door creaking", "aliases": "ประตูเปิด"}, files={"file": fx})
    assert r.status_code == 200, r.text
    door = r.json()
    assert door["name"] == "door creaking" and door["aliases"] == ["ประตูเปิด"]
    assert 0.5 < door["seconds"] < 0.75  # silence trimmed
    assert client.post("/api/sfx", data={"name": "ประตูเปิด"}, files={"file": fx}).status_code == 400  # taken
    assert client.get(f"/api/sfx/{door['id']}/audio").status_code == 200

    # adding the clip re-reads the script: the tag is now an effect
    segs = client.get(f"/api/projects/{p['id']}").json()["segments"]
    assert [s["text"] for s in segs] == ["ผู้เล่าเริ่มเล่า", "ประตูเปิดออก", "แล้วเขาก็เข้ามา"]
    assert segs[1]["sfx_before"] == [door["id"]] and segs[1]["sfx_after"] == [door["id"]]
    assert segs[1]["sfx_names"] == {"before": ["door creaking"], "after": ["door creaking"]}

    client.post(f"/api/projects/{p['id']}/generate", json={"mode": "missing"})
    _wait(lambda: (client.get(f"/api/projects/{p['id']}").json()["job"] or {}).get("state") == "finished", 30)
    plain = sf.read(io.BytesIO(client.get(f"/api/projects/{p['id']}/segments/{segs[0]['id']}/audio").content))[0]
    with_fx = sf.read(io.BytesIO(client.get(f"/api/projects/{p['id']}/segments/{segs[1]['id']}/audio").content))[0]
    speech_only = sf.read(str(data / "projects" / p["id"] / "segments" / f"{segs[1]['id']}.wav"))[0]
    assert len(with_fx) > len(speech_only) + int(2 * 0.5 * main.SAMPLE_RATE)  # two clips added
    assert len(plain) > 0

    out = client.post(f"/api/projects/{p['id']}/export", json={"format": "wav"}).json()
    full = sf.read(io.BytesIO(client.get(out["url"]).content))[0]
    assert len(full) > len(with_fx)

    # louder clip, then delete: the tag goes back to being skipped
    louder = client.put(f"/api/sfx/{door['id']}", json={"volume_db": 6}).json()
    assert louder["volume_db"] == 6
    assert client.delete(f"/api/sfx/{door['id']}").status_code == 200
    segs = client.get(f"/api/projects/{p['id']}").json()["segments"]
    assert all(not s["sfx_before"] and not s["sfx_after"] for s in segs)
