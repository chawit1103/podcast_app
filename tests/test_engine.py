"""Engine lifecycle tests: model loading, ASR, locking, failure recovery.

Run without torch, a GPU or a model download: `omnivoice` and `torch` are
replaced by the fakes in fakes.py.
"""

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fakes  # noqa: E402


@pytest.fixture
def engine_mod(monkeypatch):
    for name, mod in fakes.fake_modules().items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("OMNIVOICE_DEVICE", "cpu")
    monkeypatch.delenv("PODCAST_TTS_MOCK", raising=False)
    monkeypatch.delenv("OMNIVOICE_ASR_MODEL", raising=False)
    monkeypatch.delenv("OMNIVOICE_ASR_DEVICE", raising=False)
    fakes.reset()
    import engine as engine_module

    return engine_module


def _ready(engine_mod):
    e = engine_mod.Engine()
    e.start_loading()
    _wait(lambda: e.state in ("ready", "error"))
    assert e.state == "ready", e.error
    return e


def _wait(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


@pytest.fixture
def clip(tmp_path):
    p = tmp_path / "ref.wav"
    p.write_bytes(b"RIFF" + b"\0" * 2000)  # the fake model never decodes it
    return p


# --------------------------------------------------------------------- loading


def test_concurrent_start_loading_loads_model_once(engine_mod):
    e = engine_mod.Engine()
    fakes.FakeOmniVoice.load_delay = 0.2
    barrier = threading.Barrier(8)

    def go():
        barrier.wait()
        e.start_loading()

    ts = [threading.Thread(target=go) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    _wait(lambda: e.state == "ready")
    assert fakes.FakeOmniVoice.loads == 1


def test_load_failure_is_reported_and_can_be_retried(engine_mod):
    fakes.FakeOmniVoice.fail_next = 1
    e = engine_mod.Engine()
    e.start_loading()
    _wait(lambda: e.state in ("ready", "error"))
    assert e.state == "error"
    assert "model download failed" in e.error
    with pytest.raises(RuntimeError, match="โหลดไม่สำเร็จ"):
        e.synthesize("ทดสอบ", Path("x.pt"))
    e.start_loading()  # retry
    _wait(lambda: e.state in ("ready", "error") and fakes.FakeOmniVoice.loads == 2)
    assert e.state == "ready"
    assert e.error is None


def test_not_started_message_is_not_a_load_failure(engine_mod):
    e = engine_mod.Engine()
    with pytest.raises(RuntimeError) as exc:
        e.synthesize("ทดสอบ", Path("x.pt"))
    assert "None" not in str(exc.value)


def test_asr_env_settings_are_passed_to_core(engine_mod, monkeypatch):
    monkeypatch.setenv("OMNIVOICE_ASR_DEVICE", "cpu")
    monkeypatch.setenv("OMNIVOICE_ASR_MODEL", "openai/whisper-small")
    _ready(engine_mod)
    assert fakes.FakeOmniVoice.last_kwargs["asr_device"] == "cpu"
    assert fakes.FakeOmniVoice.last_kwargs["asr_model_name"] == "openai/whisper-small"


def test_asr_kwargs_not_sent_when_unset(engine_mod):
    _ready(engine_mod)
    assert "asr_device" not in fakes.FakeOmniVoice.last_kwargs
    assert "asr_model_name" not in fakes.FakeOmniVoice.last_kwargs


# ------------------------------------------------------------------------- ASR


def test_auto_transcription_uses_core_preprocessed_audio(engine_mod, clip, tmp_path):
    """Regression: the app used to transcribe the raw file itself and pass that
    text to Core, which then skipped trimming long clips, so the transcript
    could describe audio that was not in the prompt."""
    e = _ready(engine_mod)
    model = fakes.FakeOmniVoice.instances[0]
    text = e.create_prompt(clip, None, tmp_path / "prompt.pt")
    assert model.last_prompt_args["ref_text"] is None  # Core transcribes + trims
    assert "transcribe" not in model.calls
    assert text == model.asr_text + "."
    assert (tmp_path / "prompt.pt").read_text(encoding="utf-8") == text


def test_supplied_ref_text_skips_asr(engine_mod, clip, tmp_path):
    e = _ready(engine_mod)
    model = fakes.FakeOmniVoice.instances[0]
    text = e.create_prompt(clip, "สวัสดีครับ", tmp_path / "prompt.pt")
    assert text == "สวัสดีครับ"  # returned exactly as typed (unchanged behaviour)
    assert model.last_prompt_args["ref_text"] == "สวัสดีครับ"
    assert model.asr_loads == 0
    assert "load_asr_model" not in model.calls


def test_blank_ref_text_is_treated_as_missing(engine_mod, clip, tmp_path):
    e = _ready(engine_mod)
    model = fakes.FakeOmniVoice.instances[0]
    e.create_prompt(clip, "   ", tmp_path / "prompt.pt")
    assert model.last_prompt_args["ref_text"] is None


def test_asr_loaded_lazily_and_only_once(engine_mod, clip, tmp_path):
    e = _ready(engine_mod)
    model = fakes.FakeOmniVoice.instances[0]
    assert model.asr_loads == 0 and not e.asr_loaded
    for i in range(3):
        e.create_prompt(clip, None, tmp_path / f"p{i}.pt")
    assert model.asr_loads == 1
    assert e.asr_loaded


def test_concurrent_prompt_creation_is_serialised(engine_mod, clip, tmp_path):
    e = _ready(engine_mod)
    model = fakes.FakeOmniVoice.instances[0]
    errors = []
    barrier = threading.Barrier(6)

    def go(i):
        try:
            barrier.wait()
            if i % 2:
                e.synthesize("ทดสอบ", _prompt_file(tmp_path))
            else:
                e.create_prompt(clip, None, tmp_path / f"c{i}.pt")
        except Exception as ex:  # pragma: no cover - reported below
            errors.append(ex)

    ts = [threading.Thread(target=go, args=(i,)) for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors
    assert not model.overlap, "two model calls ran at the same time"
    assert model.asr_loads == 1


def test_asr_load_failure_is_clear_and_recoverable(engine_mod, clip, tmp_path):
    e = _ready(engine_mod)
    model = fakes.FakeOmniVoice.instances[0]
    model.fail_asr_times = 1
    with pytest.raises(RuntimeError, match="Whisper"):
        e.create_prompt(clip, None, tmp_path / "prompt.pt")
    assert not (tmp_path / "prompt.pt").exists()
    assert e.state == "ready"  # the TTS model is still usable
    e.synthesize("ทดสอบ", _prompt_file(tmp_path))
    text = e.create_prompt(clip, None, tmp_path / "prompt.pt")  # retry works
    assert text
    assert model.asr_loads == 1


def test_empty_transcript_is_rejected(engine_mod, clip, tmp_path):
    e = _ready(engine_mod)
    fakes.FakeOmniVoice.instances[0].asr_text = ""
    with pytest.raises(ValueError, match="ถอดเสียง"):
        e.create_prompt(clip, None, tmp_path / "prompt.pt")
    assert not (tmp_path / "prompt.pt").exists()


# ---------------------------------------------------------------- audio input


def test_missing_reference_file(engine_mod, tmp_path):
    e = _ready(engine_mod)
    model = fakes.FakeOmniVoice.instances[0]
    with pytest.raises(ValueError, match="ไม่พบไฟล์"):
        e.create_prompt(tmp_path / "nope.wav", "ข้อความ", tmp_path / "prompt.pt")
    assert model.calls == []


def test_empty_reference_file(engine_mod, tmp_path):
    e = _ready(engine_mod)
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="ว่าง"):
        e.create_prompt(empty, "ข้อความ", tmp_path / "prompt.pt")
    assert fakes.FakeOmniVoice.instances[0].calls == []


def test_failed_save_keeps_previous_prompt(engine_mod, clip, tmp_path):
    """Rebuilding a voice (editing its text) must not destroy the working
    prompt.pt if writing the new one fails."""
    e = _ready(engine_mod)
    out = tmp_path / "prompt.pt"
    e.create_prompt(clip, "ข้อความเดิม", out)
    fakes.FakeModel.fail_save = True
    with pytest.raises(OSError):
        e.create_prompt(clip, "ข้อความใหม่", out)
    assert out.read_text(encoding="utf-8") == "ข้อความเดิม."
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith("prompt")] == ["prompt.pt"]


def test_rebuilt_prompt_is_not_served_from_cache(engine_mod, clip, tmp_path):
    e = _ready(engine_mod)
    out = tmp_path / "prompt.pt"
    e.create_prompt(clip, "หนึ่ง", out)
    e.synthesize("ทดสอบ", out)
    e.create_prompt(clip, "สอง", out)
    e.synthesize("ทดสอบ", out)
    assert fakes.FakeModel.prompt_loads == 2


# ------------------------------------------------------------------- synthesis


def test_synthesize_missing_prompt_is_clear(engine_mod, tmp_path):
    e = _ready(engine_mod)
    with pytest.raises(FileNotFoundError, match="prompt"):
        e.synthesize("ทดสอบ", tmp_path / "gone" / "prompt.pt")


def test_synthesize_returns_float32(engine_mod, tmp_path):
    e = _ready(engine_mod)
    audio = e.synthesize("ทดสอบ", _prompt_file(tmp_path))
    assert audio.dtype == np.float32 and audio.ndim == 1


def test_lock_released_after_model_error(engine_mod, tmp_path):
    e = _ready(engine_mod)
    model = fakes.FakeOmniVoice.instances[0]

    def boom(*a, **k):
        raise RuntimeError("MPS out of memory")

    model.generate = boom
    with pytest.raises(RuntimeError, match="out of memory"):
        e.synthesize("ทดสอบ", _prompt_file(tmp_path))
    assert e._lock.acquire(timeout=1)
    e._lock.release()


def test_mock_mode_needs_no_model(monkeypatch, tmp_path):
    monkeypatch.setenv("PODCAST_TTS_MOCK", "1")
    import engine as engine_module

    e = engine_module.Engine()
    e.start_loading()
    _wait(lambda: e.state == "ready")
    clip = tmp_path / "r.wav"
    clip.write_bytes(b"x" * 100)
    text = e.create_prompt(clip, None, tmp_path / "prompt.pt")
    assert text
    audio = e.synthesize("ทดสอบ", tmp_path / "prompt.pt")
    assert len(audio) > 0


def _prompt_file(tmp_path):
    p = tmp_path / "ready_prompt.pt"
    if not p.exists():
        p.write_text("เสียงพร้อม.", encoding="utf-8")
    return p
