"""Contract with OmniVoice Core, checked from its source (no torch, no model).

podcast_app relies on these parts of the upstream API. If a `git pull` from
k2-fsa/OmniVoice changes them, this test fails before the app does.
"""

import ast
import os
from pathlib import Path

import pytest

# OmniVoice Core checkout: OMNIVOICE_CORE_DIR, else the folder that contains podcast_app
CORE_DIR = Path(os.environ.get("OMNIVOICE_CORE_DIR") or Path(__file__).resolve().parents[2])
CORE = CORE_DIR / "omnivoice" / "models" / "omnivoice.py"

pytestmark = pytest.mark.skipif(not CORE.exists(), reason="OmniVoice Core source not next to podcast_app")


def _classes():
    tree = ast.parse(CORE.read_text(encoding="utf-8"))
    return {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}


def _methods(cls):
    return {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}


def _args(fn):
    return [a.arg for a in fn.args.args + fn.args.kwonlyargs]


def test_omnivoice_methods_used_by_engine():
    m = _methods(_classes()["OmniVoice"])
    for name in ("from_pretrained", "load_asr_model", "transcribe", "create_voice_clone_prompt", "generate"):
        assert name in m, f"OmniVoice.{name} missing"
    assert _args(m["create_voice_clone_prompt"])[:3] == ["self", "ref_audio", "ref_text"]
    assert _args(m["load_asr_model"]) == ["self", "model_name", "device"]
    # load_asr_model() is called with no arguments: both must have defaults
    assert len(m["load_asr_model"].args.defaults) == 2


def test_from_pretrained_accepts_asr_kwargs():
    src = ast.unparse(_methods(_classes()["OmniVoice"])["from_pretrained"])
    for kw in ("asr_model_name", "asr_device"):
        assert f"kwargs.pop('{kw}'" in src, f"from_pretrained no longer accepts {kw}"


def test_create_prompt_transcribes_lazily_when_text_missing():
    """Engine relies on Core transcribing the *preprocessed* clip when
    ref_text is None, and on `_asr_pipe` meaning 'Whisper is loaded'."""
    src = ast.unparse(_methods(_classes()["OmniVoice"])["create_voice_clone_prompt"])
    assert "if ref_text is None" in src
    assert "self._asr_pipe is None" in src
    assert "self.transcribe(" in src
    assert "trim_long_audio" in src


def test_generate_accepts_engine_kwargs():
    fn = _methods(_classes()["OmniVoice"])["generate"]
    names = set(_args(fn))
    assert {"text", "language"} <= names
    # voice_clone_prompt / speed / num_step / class_temperature go through **kwargs
    assert fn.args.kwarg is not None or {"voice_clone_prompt", "speed", "num_step"} <= names


def test_voice_clone_prompt_save_load():
    cls = _classes()["VoiceClonePrompt"]
    m = _methods(cls)
    assert "save" in m and "load" in m
    fields = {n.target.id for n in cls.body if isinstance(n, ast.AnnAssign)}
    assert "ref_text" in fields


def test_private_helpers_used_by_mlx_backend():
    """mlx_backend reuses Core's length estimate and post-processing (private methods)."""
    m = _methods(_classes()["OmniVoice"])
    assert _args(m["_estimate_target_tokens"])[:4] == ["self", "text", "ref_text", "num_ref_audio_tokens"]
    assert "speed" in _args(m["_estimate_target_tokens"])
    assert _args(m["_post_process_audio"])[:4] == ["self", "generated_audio", "ref_rms", "gen_config"]
    cfg = _classes()["OmniVoiceGenerationConfig"]
    fields = {n.target.id for n in cfg.body if isinstance(n, ast.AnnAssign)}
    assert {"postprocess_output", "pad_duration", "fade_duration"} <= fields
