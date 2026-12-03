"""VoxCPM2 backend: runs in the MLX worker, clones from the voice's WAV clip.

Uses tests/fake_mlx_worker.py (no MLX, GPU or model download).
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
def vox_env(monkeypatch, tmp_path):
    for name, mod in fakes.fake_modules().items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("OMNIVOICE_DEVICE", "cpu")
    monkeypatch.delenv("PODCAST_TTS_MOCK", raising=False)
    monkeypatch.setenv("OMNIVOICE_BACKEND", "voxcpm2")
    monkeypatch.setenv("PODCAST_MLX_PYTHON", sys.executable)
    monkeypatch.setenv("PODCAST_MLX_WORKER", str(HERE / "fake_mlx_worker.py"))
    monkeypatch.setenv("PODCAST_DATA_DIR", str(tmp_path / "data"))
    log = tmp_path / "worker.jsonl"
    monkeypatch.setenv("FAKE_MLX_LOG", str(log))
    monkeypatch.setenv("PODCAST_VOXCPM_IMPL", "mlx")  # these tests: the MLX port, even where .vox-venv exists
    for k in ("FAKE_MLX_FAIL_LOAD", "FAKE_MLX_EXIT_ON_SYNTH", "OMNIVOICE_VOXCPM_MODEL", "PODCAST_VOXCPM_CFG",
              "PODCAST_VOX_PYTHON", "PODCAST_VOX_WORKER", "PODCAST_VOXCPM_DTYPE", "OMNIVOICE_VOXCPM_PT_MODEL"):
        monkeypatch.delenv(k, raising=False)
    fakes.reset()
    import engine as engine_module
    import mlx_backend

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


def _voice(tmp, wav="ref.wav", meta=None):
    d = tmp / "voice"
    d.mkdir(parents=True, exist_ok=True)
    (d / "prompt.pt").write_text("สถาบันการศึกษาแห่งนี้.", encoding="utf-8")
    if wav:
        (d / wav).write_bytes(b"RIFF" + b"\0" * 100)
    if meta is not None:
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return d / "prompt.pt"


def test_loads_voxcpm_weights_in_the_mlx_worker(vox_env):
    e = _ready(vox_env.make())
    assert e.state == "ready", e.error
    assert e.backend == "voxcpm2" and e.device == "mlx"
    assert fakes.FakeOmniVoice.loads == 0  # no PyTorch OmniVoice in memory
    assert _requests(vox_env.log, "load")[0]["model"] == "mlx-community/VoxCPM2-8bit"


def test_clones_from_the_wav_and_returns_24k(vox_env):
    e = _ready(vox_env.make())
    p = _voice(vox_env.tmp)
    text = "ทดสอบเสียงภาษาไทย"
    audio = e.synthesize(text, p, speed=1.0, num_step=32)
    assert audio.dtype == np.float32
    assert abs(len(audio) - 0.05 * len(text) * 24000) <= 2  # 48 kHz from the model -> 24 kHz app rate
    assert abs(float(np.max(np.abs(audio))) - 0.15) < 0.01  # post-processing applied
    req = _requests(vox_env.log, "synth_vox")[-1]
    assert req["ref_audio"] == str(p.parent / "ref.wav")
    assert req["text"] == text and req["inference_timesteps"] == 10 and req["cfg_value"] == 2.0
    assert req["seed"] == 0  # fixed seed: same sentence -> same audio
    assert req["prompt_audio"] is None and req["prompt_text"] is None  # no meta.json: clip only
    assert not _requests(vox_env.log, "synth")  # OmniVoice command not used


def test_quality_setting_maps_to_diffusion_steps(vox_env):
    e = _ready(vox_env.make())
    p = _voice(vox_env.tmp)
    for app_steps, vox_steps in ((24, 8), (16, 6), (99, 10)):
        e.synthesize("ทดสอบ", p, num_step=app_steps)
        assert _requests(vox_env.log, "synth_vox")[-1]["inference_timesteps"] == vox_steps


def test_alternative_take_uses_another_fixed_seed(vox_env):
    e = _ready(vox_env.make())
    p = _voice(vox_env.tmp)
    e.synthesize("ทดสอบ", p, variant=2)
    assert _requests(vox_env.log, "synth_vox")[-1]["seed"] == 1002


def test_speed_does_not_stretch_voxcpm_audio(vox_env):
    """Stretching made VoxCPM2 wavy, so the speed setting is not applied to it."""
    e = _ready(vox_env.make())
    p = _voice(vox_env.tmp)
    text = "ทดสอบความเร็วของเสียงพูด"
    normal = e.synthesize(text, p, speed=1.0)
    slow = e.synthesize(text, p, speed=0.79)
    assert len(slow) == len(normal)


def test_meta_ref_file_is_used(vox_env):
    e = _ready(vox_env.make())
    p = _voice(vox_env.tmp, wav="clip.wav", meta={"ref_file": "clip.wav"})
    e.synthesize("ทดสอบ", p)
    assert _requests(vox_env.log, "synth_vox")[-1]["ref_audio"].endswith("clip.wav")


def test_mp3_clip_is_used_when_there_is_no_wav(vox_env):
    e = _ready(vox_env.make())
    p = _voice(vox_env.tmp, wav="ref.mp3", meta={"ref_file": "ref.mp3"})  # like Aroon2
    e.synthesize("ทดสอบ", p)
    assert _requests(vox_env.log, "synth_vox")[-1]["ref_audio"].endswith("ref.mp3")


def test_missing_wav_explains_itself(vox_env):
    e = _ready(vox_env.make())
    p = _voice(vox_env.tmp, wav=None)
    with pytest.raises(FileNotFoundError, match="VoxCPM2"):
        e.synthesize("ทดสอบ", p)
    assert e.state == "ready"  # one bad voice does not break the engine


def test_switch_from_voxcpm_back_to_omnivoice_mlx(vox_env):
    e = _ready(vox_env.make())
    assert e.set_backend("mlx") is True
    _wait(lambda: e.state in ("ready", "error"))
    assert e.state == "ready" and e.backend == "mlx"
    assert _requests(vox_env.log, "load")[-1]["model"] == "mlx-community/OmniVoice-bf16"


def test_backends_report_voxcpm(vox_env):
    e = vox_env.make()
    b = e.backends()
    assert b["voxcpm2"] is True and b["voxcpm2_hint"] == ""


def test_voxcpm_unavailable_without_mlx_audio_model(vox_env, monkeypatch, tmp_path):
    monkeypatch.delenv("PODCAST_MLX_PYTHON")
    monkeypatch.setattr(vox_env.mb, "availability", lambda: (True, ""))
    monkeypatch.setattr(vox_env.mb, "APP_DIR", tmp_path / "no_app")  # no .mlx-venv/.../voxcpm2 there
    ok, why = vox_env.mb.voxcpm_availability()
    assert not ok and "setup_mlx" in why


def test_clip_text_is_sent_with_the_clip(vox_env):
    e = _ready(vox_env.make())
    p = _voice(vox_env.tmp, wav="ref.mp3",
               meta={"ref_file": "ref.mp3", "ref_text": " สถาบันการศึกษาแห่งนี้ ", "ref_seconds": 7.77})
    e.synthesize("ทดสอบ", p)
    req = _requests(vox_env.log, "synth_vox")[-1]
    assert req["prompt_text"] == "สถาบันการศึกษาแห่งนี้"
    assert req["prompt_audio"] == req["ref_audio"] and req["ref_audio"].endswith("ref.mp3")


def test_mood_clip_text_comes_from_the_voice_meta(vox_env):
    e = _ready(vox_env.make())
    vdir = vox_env.tmp / "v"
    mood = vdir / "moods" / "5bfaeda9"
    mood.mkdir(parents=True)
    (mood / "prompt.pt").write_text("x", encoding="utf-8")
    (mood / "ref.wav").write_bytes(b"RIFF" + b"\0" * 100)
    (vdir / "meta.json").write_text(json.dumps({"ref_text": "เสียงหลัก", "moods": {
        "ดีใจ": {"dir": "5bfaeda9", "ref_file": "ref.wav", "ref_text": "ดีใจมากเลย", "ref_seconds": 8.9}}}),
        encoding="utf-8")
    e.synthesize("ทดสอบ", mood / "prompt.pt")
    req = _requests(vox_env.log, "synth_vox")[-1]
    assert req["prompt_text"] == "ดีใจมากเลย" and req["ref_audio"] == str(mood / "ref.wav")


def test_long_auto_transcribed_clip_is_sent_without_text(vox_env):
    """Core transcribed only the first ~20 s: that text does not match the whole clip."""
    e = _ready(vox_env.make())
    p = _voice(vox_env.tmp, meta={"ref_text": "ครึ่งแรก", "ref_seconds": 28.5, "auto_transcribed": True})
    e.synthesize("ทดสอบ", p)
    assert _requests(vox_env.log, "synth_vox")[-1]["prompt_text"] is None


def test_long_typed_clip_keeps_its_text(vox_env):
    e = _ready(vox_env.make())
    p = _voice(vox_env.tmp, meta={"ref_text": "ข้อความที่พิมพ์เองทั้งคลิป", "ref_seconds": 23.5,
                                  "auto_transcribed": False})
    e.synthesize("ทดสอบ", p)
    assert _requests(vox_env.log, "synth_vox")[-1]["prompt_text"] == "ข้อความที่พิมพ์เองทั้งคลิป"


def test_omnivoice_sound_tags_are_not_sent_to_voxcpm(vox_env):
    e = _ready(vox_env.make())
    p = _voice(vox_env.tmp)
    e.synthesize("[question-en] ท่านผู้ฟังเชื่อไหมครับ... ตะเกียง", p)
    assert _requests(vox_env.log, "synth_vox")[-1]["text"] == "ท่านผู้ฟังเชื่อไหมครับ... ตะเกียง"


def test_sound_tag_alone_gives_short_silence(vox_env):
    e = _ready(vox_env.make())
    p = _voice(vox_env.tmp)
    before = len(_requests(vox_env.log, "synth_vox"))
    audio = e.synthesize("[laughter]", p)
    assert len(_requests(vox_env.log, "synth_vox")) == before and len(audio) == int(0.3 * 24000)


# ---- the original VoxCPM2 (PyTorch) in its own environment: same protocol, another worker


@pytest.fixture
def pt_env(vox_env, monkeypatch):
    monkeypatch.delenv("PODCAST_VOXCPM_IMPL", raising=False)
    monkeypatch.setenv("PODCAST_VOX_PYTHON", sys.executable)
    monkeypatch.setenv("PODCAST_VOX_WORKER", str(HERE / "fake_mlx_worker.py"))
    monkeypatch.delenv("PODCAST_MLX_PYTHON", raising=False)  # no MLX environment at all
    return vox_env


def test_original_voxcpm_is_used_when_its_environment_exists(pt_env):
    assert pt_env.mb.voxcpm_impl() == "pytorch" and pt_env.mb.voxcpm_availability() == (True, "")
    e = _ready(pt_env.make())
    assert e.state == "ready", e.error
    assert e.backend == "voxcpm2" and e.vox_impl == "pytorch" and e.device != "mlx"
    load = _requests(pt_env.log, "load")[0]
    assert load["model"] == "openbmb/VoxCPM2" and load["dtype_env"] == "float16"
    p = _voice(pt_env.tmp, meta={"ref_file": "ref.wav", "ref_text": "สวัสดีครับ"})
    audio = e.synthesize("ทดสอบเสียงภาษาไทย", p, speed=0.8, num_step=32)
    assert len(audio) > 0
    req = _requests(pt_env.log, "synth_vox")[-1]
    assert req["prompt_text"] == "สวัสดีครับ" and req["prompt_audio"] == req["ref_audio"] and req["seed"] == 0


def test_original_voxcpm_number_format_and_model_can_be_set(pt_env, monkeypatch):
    monkeypatch.setenv("PODCAST_VOXCPM_DTYPE", "float32")
    monkeypatch.setenv("OMNIVOICE_VOXCPM_PT_MODEL", "local/VoxCPM2")
    _ready(pt_env.make())
    load = _requests(pt_env.log, "load")[0]
    assert load["model"] == "local/VoxCPM2" and load["dtype_env"] == "float32"
    monkeypatch.setenv("PODCAST_VOXCPM_DTYPE", "bogus")
    assert pt_env.mb.voxcpm_pt_dtype() == "float16"


def test_mlx_port_can_still_be_forced(pt_env, monkeypatch):
    monkeypatch.setenv("PODCAST_VOXCPM_IMPL", "mlx")
    monkeypatch.setenv("PODCAST_MLX_PYTHON", sys.executable)
    monkeypatch.setenv("PODCAST_MLX_WORKER", str(HERE / "fake_mlx_worker.py"))
    e = _ready(pt_env.make())
    assert e.vox_impl == "mlx" and e.device == "mlx"
    assert _requests(pt_env.log, "load")[0]["model"] == "mlx-community/VoxCPM2-8bit"


def test_missing_original_environment_says_how_to_install(pt_env, monkeypatch):
    monkeypatch.setenv("PODCAST_VOXCPM_IMPL", "pytorch")
    monkeypatch.setenv("PODCAST_VOX_PYTHON", str(pt_env.tmp / "nope" / "python"))
    ok, why = pt_env.mb.voxcpm_availability()
    assert not ok and pt_env.mb.setup_hint("voxcpm2") in why  # .command / .bat / podcast.py, per OS
