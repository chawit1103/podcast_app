"""OV-01 access control and OV-14 busy timeout (mock engine, temporary data folder)."""

import importlib
import io
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

TOKEN = "s3cret-token-for-tests-1234"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from fastapi.testclient import TestClient

    mp = pytest.MonkeyPatch()
    mp.setenv("PODCAST_TTS_MOCK", "1")
    mp.setenv("PODCAST_DATA_DIR", str(tmp_path_factory.mktemp("data")))
    mp.delenv("PODCAST_AUTH_TOKEN", raising=False)
    mp.delenv("PODCAST_ALLOWED_HOSTS", raising=False)
    for name in ("main", "engine", "audio_utils"):
        sys.modules.pop(name, None)
    main = importlib.import_module("main")
    with TestClient(main.app, base_url="http://localhost") as c:
        end = time.time() + 10
        while c.get("/api/status").json()["engine"] != "ready" and time.time() < end:
            time.sleep(0.05)
        yield c, main
    mp.undo()
    for name in ("main", "engine"):
        sys.modules.pop(name, None)


def _wav():
    buf = io.BytesIO()
    sf.write(buf, np.zeros(24000, dtype=np.float32) + 0.01, 24000, format="WAV")
    return buf.getvalue()


# ------------------------------------------------------------ loopback mode


@pytest.mark.parametrize("host", ["localhost", "localhost:7860", "127.0.0.1:7860", "[::1]:7860"])
def test_loopback_hosts_allowed(app, host):
    c, _ = app
    assert c.get("/api/status", headers={"host": host}).status_code == 200


@pytest.mark.parametrize("host", ["evil.example", "192.168.1.20:7860", "attacker.localhost.evil.com"])
def test_other_hosts_refused_without_token(app, host):
    """DNS rebinding: a web page whose domain resolves to 127.0.0.1 sends its own Host."""
    c, _ = app
    assert c.get("/api/status", headers={"host": host}).status_code == 403
    assert c.get("/", headers={"host": host}).status_code == 403


def test_extra_allowed_host(app, monkeypatch):
    c, _ = app
    monkeypatch.setenv("PODCAST_ALLOWED_HOSTS", "studio.local")
    assert c.get("/api/status", headers={"host": "studio.local:7860"}).status_code == 200


def test_cross_origin_post_blocked(app):
    c, _ = app
    r = c.post("/api/series", json={"title": "x"}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403
    r = c.post("/api/voices", data={"name": "x", "ref_text": "ข้อความ"},
               files={"file": ("a.wav", _wav(), "audio/wav")}, headers={"origin": "null"})
    assert r.status_code == 403


def test_same_origin_post_allowed(app):
    c, _ = app
    r = c.post("/api/series", json={"title": "เรื่องทดสอบ"}, headers={"origin": "http://localhost"})
    assert r.status_code == 200


def test_requests_without_origin_still_work(app):
    """curl / scripts send no Origin header."""
    c, _ = app
    assert c.post("/api/text/normalize", json={"text": "พ.ศ. 2569"}).status_code == 200


# ---------------------------------------------------------------- token mode


def test_token_required_when_set(app, monkeypatch):
    c, _ = app
    monkeypatch.setenv("PODCAST_AUTH_TOKEN", TOKEN)
    c.cookies.clear()
    assert c.get("/api/status").status_code == 401
    assert c.get("/").status_code == 401
    assert c.get("/api/status", headers={"authorization": f"Bearer {TOKEN}"}).status_code == 200
    assert c.get("/api/status", headers={"authorization": "Bearer wrong"}).status_code == 401


def test_token_login_sets_cookie_and_allows_lan_host(app, monkeypatch):
    c, _ = app
    monkeypatch.setenv("PODCAST_AUTH_TOKEN", TOKEN)
    c.cookies.clear()
    lan = {"host": "192.168.1.20:7860"}
    assert c.get("/?token=wrong", headers=lan, follow_redirects=False).status_code == 401
    r = c.get(f"/?token={TOKEN}", headers=lan, follow_redirects=False)
    assert r.status_code == 303
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert c.get("/api/status", headers=lan).status_code == 200
    c.cookies.clear()


@pytest.mark.parametrize(
    "host,token,ok",
    [("127.0.0.1", "", True), ("localhost", "", True), ("::1", "", True),
     ("0.0.0.0", "", False), ("0.0.0.0", "short", False), ("192.168.1.5", "", False),
     ("0.0.0.0", TOKEN, True),
     ("0.0.0.0", "<16+ characters>", False),  # README placeholder pasted as-is
     ("0.0.0.0", "aaaaaaaaaaaaaaaaaaaa", False), ("0.0.0.0", "my secret token 123", False)],
)
def test_check_bind(app, host, token, ok):
    _, main = app
    assert (main.check_bind(host, token) is None) is ok


# ---------------------------------------------------------- OV-14 busy timeout


def test_preview_answers_busy_instead_of_hanging(app, monkeypatch):
    c, main = app
    r = c.post("/api/voices", data={"name": "v", "ref_text": "ข้อความ"}, files={"file": ("a.wav", _wav(), "audio/wav")})
    vid = r.json()["id"]
    monkeypatch.setenv("PODCAST_LOCK_TIMEOUT", "1")
    assert main.engine._lock.acquire(timeout=5)  # a generation is "running"
    try:
        t = time.time()
        r = c.post(f"/api/voices/{vid}/preview", json={"text": "สวัสดี"})
        assert r.status_code == 503
        assert time.time() - t < 5
    finally:
        main.engine._lock.release()
    assert c.post(f"/api/voices/{vid}/preview", json={"text": "สวัสดี"}).status_code == 200


def test_new_voice_busy_cleans_up(app, monkeypatch):
    c, main = app
    monkeypatch.setenv("PODCAST_LOCK_TIMEOUT", "1")
    voices = main.VOICES_DIR
    before = sorted(p.name for p in voices.iterdir())
    assert main.engine._lock.acquire(timeout=5)
    try:
        r = c.post("/api/voices", data={"name": "v", "ref_text": "ข้อความ"},
                   files={"file": ("a.wav", _wav(), "audio/wav")})
        assert r.status_code == 503
    finally:
        main.engine._lock.release()
    assert sorted(p.name for p in voices.iterdir()) == before


def test_background_jobs_wait_without_timeout(app):
    """synthesize() without timeout keeps the old behaviour: it waits."""
    _, main = app
    import threading

    assert main.engine._lock.acquire(timeout=5)
    done = []
    voice_prompt = next(main.VOICES_DIR.glob("*/prompt.pt"))
    t = threading.Thread(target=lambda: done.append(main.engine.synthesize("ทดสอบ", voice_prompt)))
    t.start()
    time.sleep(1.2)
    assert not done
    main.engine._lock.release()
    t.join(5)
    assert done and len(done[0]) > 0
