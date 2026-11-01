"""MLX backend: worker protocol, voice-prompt reuse, switching, crash recovery.

Uses tests/fake_mlx_worker.py instead of the real MLX worker, so it runs on
any machine (no MLX, GPU or model download).
"""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "server"))
sys.path.insert(0, str(HERE))

import fakes  # noqa: E402


def _wait(cond, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError("timed out")


@pytest.fixture
def mlx_env(monkeypatch, tmp_path):
    for name, mod in fakes.fake_modules().items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("OMNIVOICE_DEVICE", "cpu")
    monkeypatch.delenv("PODCAST_TTS_MOCK", raising=False)
    monkeypatch.setenv("OMNIVOICE_BACKEND", "mlx")
    monkeypatch.setenv("PODCAST_MLX_PYTHON", sys.executable)
    monkeypatch.setenv("PODCAST_MLX_WORKER", str(HERE / "fake_mlx_worker.py"))
    monkeypatch.setenv("PODCAST_DATA_DIR", str(tmp_path / "data"))
    log = tmp_path / "worker.jsonl"
    monkeypatch.setenv("FAKE_MLX_LOG", str(log))
    for k in ("FAKE_MLX_FAIL_LOAD", "FAKE_MLX_EXIT_ON_SYNTH", "OMNIVOICE_MLX_MODEL"):
        monkeypatch.delenv(k, raising=False)
    fakes.reset()
    import engine as engine_module
    import mlx_backend

    # Core helpers need the real omnivoice package; their wiring is checked here,
    # their presence in Core by test_core_contract.py
    monkeypatch.setattr(mlx_backend, "estimate_duration_s", lambda text, ref_text, n, speed: 0.5 / speed)
    monkeypatch.setattr(mlx_backend, "post_process", lambda audio, rms: audio * 0.5)
    made = []

    def make():
        e = engine_module.Engine()
        made.append(e)
        return e

    yield SimpleNamespace(make=make, log=log, tmp=tmp_path, mb=mlx_backend)
    for e in made:
        e.shutdown()


def _ready(e):
    e.start_loading()
    _wait(lambda: e.state in ("ready", "error"))
    return e


def _requests(log, cmd):
    if not log.exists():
        return []
    return [r for r in map(json.loads, log.read_text(encoding="utf-8").splitlines()) if r.get("cmd") == cmd]


def _prompt(tmp):
    p = tmp / "voice" / "prompt.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("สถาบันการศึกษาแห่งนี้.", encoding="utf-8")
    return p


def test_mlx_loads_without_pytorch_model(mlx_env):
    e = _ready(mlx_env.make())
    assert e.state == "ready", e.error
    assert e.device == "mlx" and e.backend == "mlx"
    assert fakes.FakeOmniVoice.loads == 0  # PyTorch model not loaded: memory stays free
    assert _requests(mlx_env.log, "load")[0]["model"] == "mlx-community/OmniVoice-bf16"


def test_synthesize_reuses_voice_prompt_and_core_shaping(mlx_env):
    e = _ready(mlx_env.make())
    p = _prompt(mlx_env.tmp)
    audio = e.synthesize("ทดสอบเสียง", p, speed=0.8, num_step=24)
    assert audio.dtype == np.float32
    assert len(audio) == round(0.5 / 0.8 * 24000)  # length from the (Core) estimate incl. speed
    assert abs(float(np.max(np.abs(audio))) - 0.15) < 0.01  # Core post-processing applied
    req = _requests(mlx_env.log, "synth")[-1]
    assert req["ref_shape"] == [50, 8]  # prompt.pt tokens [8, T] transposed for mlx-audio
    assert req["ref_text"] == "สถาบันการศึกษาแห่งนี้."
    assert req["language"] == "th" and req["num_steps"] == 24 and req["class_temperature"] == 0.0
    assert req["text"] == "ทดสอบเสียง"


def test_new_voice_in_mlx_mode_loads_pytorch_only_temporarily(mlx_env):
    e = _ready(mlx_env.make())
    clip = mlx_env.tmp / "ref.wav"
    clip.write_bytes(b"RIFF" + b"\0" * 1000)
    out = mlx_env.tmp / "new_prompt.pt"
    assert e.create_prompt(clip, "ข้อความ", out) == "ข้อความ"
    assert out.exists()
    assert fakes.FakeOmniVoice.loads == 1
    assert e._model is None  # released again
    assert e.state == "ready" and e.backend == "mlx"


def test_worker_crash_is_reported_and_reload_recovers(mlx_env, monkeypatch):
    monkeypatch.setenv("FAKE_MLX_EXIT_ON_SYNTH", "1")
    e = _ready(mlx_env.make())
    p = _prompt(mlx_env.tmp)
    with pytest.raises(RuntimeError, match="MLX"):
        e.synthesize("ทดสอบ", p)
    assert e.state == "error" and "MLX" in e.error
    monkeypatch.delenv("FAKE_MLX_EXIT_ON_SYNTH")
    _ready(e)
    assert e.state == "ready"
    assert len(e.synthesize("ทดสอบ", p)) > 0


def test_load_failure_is_reported(mlx_env, monkeypatch):
    monkeypatch.setenv("FAKE_MLX_FAIL_LOAD", "1")
    e = _ready(mlx_env.make())
    assert e.state == "error"
    assert "cannot download" in e.error


def test_switch_between_backends(mlx_env):
    e = _ready(mlx_env.make())
    assert e.set_backend("torch") is True
    _wait(lambda: e.state in ("ready", "error"))
    assert e.state == "ready" and e.backend == "torch" and e.device == "cpu"
    assert e._mlx is None and fakes.FakeOmniVoice.loads == 1
    assert e.set_backend("mlx") is True
    _wait(lambda: e.state in ("ready", "error"))
    assert e.state == "ready" and e.device == "mlx" and e._model is None
    assert e.set_backend("mlx") is False  # already there


def test_unknown_or_unavailable_backend_rejected(mlx_env, monkeypatch):
    e = _ready(mlx_env.make())
    with pytest.raises(ValueError):
        e.set_backend("cuda-magic")
    monkeypatch.setenv("PODCAST_MLX_PYTHON", str(mlx_env.tmp / "missing" / "python"))
    assert e.backends()["mlx"] is False and e.backends()["mlx_hint"]
    e.set_backend("torch")
    _wait(lambda: e.state in ("ready", "error"))
    with pytest.raises(ValueError, match="MLX"):
        e.set_backend("mlx")


def test_shutdown_stops_the_worker(mlx_env):
    e = _ready(mlx_env.make())
    proc = e._mlx.proc
    e.shutdown()
    proc.wait(timeout=5)
    assert proc.poll() is not None and e._mlx is None


def test_ref_tokens_array_layout(mlx_env):
    a = mlx_env.mb.ref_tokens_array(fakes.FakePrompt("x"))
    assert a.shape == (50, 8) and a.dtype == np.int32
