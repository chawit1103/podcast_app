"""macOS / Windows / Linux differences: venv layouts, install hints, launcher choices."""

import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "server"))

import platform_util as pu  # noqa: E402


def _load_launcher():
    spec = importlib.util.spec_from_file_location("podcast_launcher", HERE.parent / "podcast.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("layout", [("bin", "python"), ("Scripts", "python.exe")])
def test_venv_python_finds_both_layouts(tmp_path, layout):
    p = tmp_path.joinpath(*layout)
    p.parent.mkdir(parents=True)
    p.write_text("")
    assert pu.venv_python(tmp_path) == p


def test_venv_python_missing(tmp_path):
    assert pu.venv_python(tmp_path / "nope") is None


def test_setup_hint_is_worded_for_each_system():
    assert "setup_draft.command" in pu.setup_hint("draft", "darwin")
    assert "setup_draft.bat" in pu.setup_hint("draft", "win32")
    assert "podcast.py setup draft" in pu.setup_hint("draft", "linux")
    assert "setup_voxcpm2.bat" in pu.setup_hint("voxcpm2", "win32")
    assert "Apple Silicon" in pu.setup_hint("mlx", "linux")


def test_voxcpm_on_windows_venv_and_non_mac_default(tmp_path, monkeypatch):
    import mlx_backend as mb

    py = tmp_path / ".vox-venv" / "Scripts" / "python.exe"
    py.parent.mkdir(parents=True)
    py.write_text("")
    monkeypatch.setattr(mb, "APP_DIR", tmp_path)
    for k in ("PODCAST_VOX_PYTHON", "PODCAST_VOXCPM_IMPL"):
        monkeypatch.delenv(k, raising=False)
    assert mb.vox_pt_python() == py
    monkeypatch.setattr(mb, "IS_MAC", False)
    py.unlink()
    assert mb.voxcpm_impl() == "pytorch"  # no MLX outside macOS: never offer the MLX port
    ok, why = mb.voxcpm_availability()
    assert not ok and "VoxCPM2" in why


def test_safe_export_names_are_valid_on_windows():
    import importlib
    import os

    os.environ.setdefault("PODCAST_TTS_MOCK", "1")
    src = (HERE.parent / "server" / "main.py").read_text(encoding="utf-8")
    start = src.index("def _safe_name")
    ns = {"re": importlib.import_module("re")}
    exec(src[start:src.index("\n\n\n", start)], ns)
    f = ns["_safe_name"]
    assert f("ตอน 1: เปิดเรื่อง?") == "ตอน 1_ เปิดเรื่อง_"
    assert f("a/b\\c. ") == "a_b_c" and f("...") == "podcast"


def test_launcher_torch_choice_per_system():
    m = _load_launcher()
    assert "--index-url" in m.torch_install_args("win32", nvidia=True)  # PyPI torch is CPU-only on Windows
    assert "--index-url" not in m.torch_install_args("win32", nvidia=False)
    assert m.torch_install_args("linux", nvidia=True) == ["torch", "torchaudio"]
    assert m.torch_install_args("darwin", nvidia=False) == ["torch", "torchaudio"]


def test_launcher_picks_a_voice_with_clip_and_text(tmp_path):
    import json

    m = _load_launcher()
    for vid, name, clip in (("a", "Alpha", True), ("b", "Beta", True), ("c", "NoClip", False)):
        d = tmp_path / "voices" / vid
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"name": name, "ref_file": "ref.wav", "ref_text": "สวัสดี"}),
                                     encoding="utf-8")
        if clip:
            (d / "ref.wav").write_bytes(b"RIFF")
    assert m.first_voice(tmp_path)[0] == "Alpha"
    assert m.first_voice(tmp_path, "beta")[0] == "Beta"
    assert m.first_voice(tmp_path / "empty") is None


def test_launcher_env_puts_core_on_path_and_utf8():
    m = _load_launcher()
    env = m.app_env()
    assert env["PYTHONPATH"].split(__import__("os").pathsep)[0] == str(m.CORE_DIR)
    assert env["PYTHONUTF8"] == "1"


def test_batch_files_use_crlf_and_call_the_launcher():
    for name, arg in (("start.bat", "start"), ("setup_voxcpm2.bat", "setup voxcpm2"),
                      ("setup_draft.bat", "setup draft"), ("setup_names.bat", "setup names")):
        raw = (HERE.parent / name).read_bytes()
        assert b"\r\n" in raw and raw.count(b"\n") == raw.count(b"\r\n"), name
        assert f"podcast.py {arg}".encode() in raw, name
