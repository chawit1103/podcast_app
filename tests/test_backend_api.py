"""API for choosing the backend (PyTorch / MLX), mock engine."""

import importlib
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from fastapi.testclient import TestClient

    data = tmp_path_factory.mktemp("data")
    mp = pytest.MonkeyPatch()
    mp.setenv("PODCAST_TTS_MOCK", "1")
    mp.setenv("PODCAST_DATA_DIR", str(data))
    for k in ("PODCAST_MLX_PYTHON", "OMNIVOICE_BACKEND", "PODCAST_AUTH_TOKEN"):
        mp.delenv(k, raising=False)
    for name in ("main", "engine", "audio_utils", "mlx_backend"):
        sys.modules.pop(name, None)
    main = importlib.import_module("main")
    with TestClient(main.app, base_url="http://localhost") as c:
        end = time.time() + 10
        while c.get("/api/status").json()["engine"] != "ready" and time.time() < end:
            time.sleep(0.05)
        yield c, main, data
    mp.undo()
    for name in ("main", "engine"):
        sys.modules.pop(name, None)


def test_status_reports_backend(app):
    c, _, _ = app
    s = c.get("/api/status").json()
    assert s["backend"] == "torch"
    assert s["backends"]["torch"] is True
    assert "mlx" in s["backends"] and "mlx_hint" in s["backends"]
    assert "voxcpm2" in s["backends"] and "voxcpm2_hint" in s["backends"]


def test_menu_offers_both_backends(app):
    c, _, _ = app
    html = c.get("/").text
    assert '<option value="torch">' in html and '<option value="mlx">' in html
    assert '<option value="voxcpm2">' in html


def test_switch_to_torch_is_saved(app):
    c, _, data = app
    r = c.post("/api/engine/backend", json={"backend": "torch"})
    assert r.status_code == 200 and r.json()["backend"] == "torch"
    assert json.loads((data / "app_settings.json").read_text())["backend"] == "torch"


def test_unknown_backend_400(app):
    c, _, _ = app
    assert c.post("/api/engine/backend", json={"backend": "quantum"}).status_code == 400


def test_mlx_unavailable_explains_how_to_install(app, monkeypatch):
    c, main, _ = app
    monkeypatch.setattr(main.engine, "backends", lambda: {"torch": True, "mlx": False, "mlx_hint": "x"})
    import mlx_backend

    monkeypatch.setattr(mlx_backend, "availability", lambda: (False, "ยังไม่ได้ติดตั้ง MLX — setup_mlx.command"))
    r = c.post("/api/engine/backend", json={"backend": "mlx"})
    assert r.status_code == 400 and "setup_mlx" in r.json()["detail"]


def test_cannot_switch_while_generating(app):
    c, main, _ = app
    main.jobs.state["fake-project"] = {"state": "running"}
    try:
        assert c.post("/api/engine/backend", json={"backend": "torch"}).status_code == 409
    finally:
        main.jobs.state.pop("fake-project")


def test_voxcpm_audio_is_tracked_apart_from_omnivoice(app, monkeypatch):
    """Switching to VoxCPM2 marks OmniVoice sentences as 'to regenerate' (and back)."""
    _, main, _ = app
    seg = {"id": "s1", "tts_text": "สวัสดีครับ"}
    p = {"voice_id": None, "settings": {"speed": 1.0, "num_step": 32}}
    omni = main.render_key(seg, p, None)
    monkeypatch.setattr(main.engine, "backend", "voxcpm2")
    vox = main.render_key(seg, p, None)
    assert vox != omni
    assert main._legacy_key(seg, p, None) is None  # old OmniVoice audio never counts as VoxCPM2's
    # audio from the MLX port never counts as the original VoxCPM2's (the port sounded wavy)
    monkeypatch.setattr(main.engine, "_vox_impl", "mlx")
    port = main.render_key(seg, p, None)
    monkeypatch.setattr(main.engine, "_vox_impl", "pytorch")
    assert main.render_key(seg, p, None) not in (port, omni)
    monkeypatch.setattr(main.engine, "backend", "mlx")
    assert main.render_key(seg, p, None) == omni  # PyTorch and MLX OmniVoice share audio, as before


def test_voxcpm_key_ignores_speed(app, monkeypatch):
    """VoxCPM2 does not use speed: changing it must not ask to regenerate (and old stretched audio is stale)."""
    _, main, _ = app
    seg = {"id": "s1", "tts_text": "สวัสดีครับ"}
    slow = {"voice_id": None, "settings": {"speed": 0.9, "num_step": 32}}
    normal = {"voice_id": None, "settings": {"speed": 1.0, "num_step": 32}}
    monkeypatch.setattr(main.engine, "backend", "voxcpm2")
    assert main.render_key(seg, slow, None) == main.render_key(seg, normal, None)
    monkeypatch.setattr(main.engine, "backend", "torch")
    assert main.render_key(seg, slow, None) != main.render_key(seg, normal, None)
