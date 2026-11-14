"""Joining segments, loudness, MP3 export."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf

SEGMENT_LUFS = -20.0  # every sentence brought to the same level first


def _lufs(x: np.ndarray, sr: int) -> float | None:
    try:
        import pyloudnorm as pyln

        if len(x) < int(0.5 * sr):
            return None
        val = pyln.Meter(sr).integrated_loudness(x.astype(np.float64))
        return None if not np.isfinite(val) else float(val)
    except Exception:
        return None


def _gain_to(x: np.ndarray, sr: int, target: float) -> np.ndarray:
    current = _lufs(x, sr)
    if current is None:  # fall back to RMS
        rms = float(np.sqrt(np.mean(x**2))) if len(x) else 0.0
        if rms < 1e-6:
            return x
        return x * (10 ** ((target + 3.0) / 20) / rms)
    return x * (10 ** ((target - current) / 20))


def stretch(x: np.ndarray, sr: int, tempo: float) -> np.ndarray:
    """Slow down (tempo < 1) or speed up speech without changing the pitch."""
    if not tempo or abs(tempo - 1.0) < 1e-3 or len(x) < sr // 10:
        return x
    try:  # WSOLA: made for speech, few artefacts
        from audiotsm import wsola
        from audiotsm.io.array import ArrayReader, ArrayWriter

        writer = ArrayWriter(1)
        wsola(1, speed=float(tempo)).run(ArrayReader(x.reshape(1, -1).astype(np.float32)), writer)
        return writer.data[0].astype(np.float32)
    except ImportError:
        import librosa  # installed with OmniVoice; phase vocoder, slightly more echo

        return librosa.effects.time_stretch(x.astype(np.float32), rate=float(tempo)).astype(np.float32)


def stretched_copy(src: Path, tempo: float) -> Path:
    """Cached slowed-down copy of a sentence for playback in the app."""
    if not tempo or abs(tempo - 1.0) < 1e-3:
        return src
    out = src.parent / "_tempo" / f"{src.stem}_{tempo:.2f}.wav"
    if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    out.parent.mkdir(exist_ok=True)
    x, sr = sf.read(str(src), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    sf.write(str(out), stretch(x, sr, tempo), sr, subtype="PCM_16")
    return out


def prepare_segments(paths: List[Path], sr: int, tempo: float = 1.0) -> List[np.ndarray]:
    """Read every sentence, resample, slow down if asked, bring to the same level."""
    out = []
    for path in paths:
        x, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if file_sr != sr:
            x = resample(x, file_sr, sr)
        x = stretch(x, sr, tempo)
        out.append(_gain_to(x, sr, SEGMENT_LUFS).astype(np.float32))
    return out


LEAD_SECONDS = 0.3  # silence at the start and end of a whole episode


def _join(chunks: List[np.ndarray], pauses: List[float], sr: int) -> np.ndarray:
    parts: List[np.ndarray] = []
    for i, x in enumerate(chunks):
        parts.append(x)
        if i < len(chunks) - 1:
            parts.append(np.zeros(int(max(pauses[i], 0) * sr), dtype=np.float32))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def episode_gain(chunks: List[np.ndarray], pauses: List[float], sr: int, target_lufs: float) -> float:
    """One gain for the whole episode: loudness target, peaks under -1 dBFS."""
    audio = _join(chunks, pauses, sr)
    if not len(audio):
        return 1.0
    current = _lufs(audio, sr)
    if current is None:
        rms = float(np.sqrt(np.mean(audio ** 2)))
        gain = 10 ** ((target_lufs + 3.0) / 20) / rms if rms > 1e-6 else 1.0
    else:
        gain = 10 ** ((target_lufs - current) / 20)
    peak = float(np.max(np.abs(audio))) * gain
    if peak > 0.89:
        gain *= 0.89 / peak
    return gain


def build_episode(parts: List[Tuple[Path, float]], sr: int, target_lufs: float = -16.0, tempo: float = 1.0) -> np.ndarray:
    """parts = [(wav_path, pause_after_seconds), ...]; tempo < 1 slows the speech (pauses unchanged)."""
    chunks = prepare_segments([p for p, _ in parts], sr, tempo)
    return join_episode(chunks, [pause for _, pause in parts], sr, target_lufs)


def join_episode(chunks: List[np.ndarray], pauses: List[float], sr: int, target_lufs: float = -16.0) -> np.ndarray:
    """Prepared chunks + pauses -> the whole episode at one loudness, with lead silence."""
    gain = episode_gain(chunks, pauses, sr, target_lufs)
    lead = np.zeros(int(LEAD_SECONDS * sr), dtype=np.float32)
    return np.concatenate([lead, _join(chunks, pauses, sr) * gain, lead]).astype(np.float32)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr_in, sr_out)
        return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)
    except Exception:
        n = int(len(x) * sr_out / sr_in)
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def write_mp3(audio: np.ndarray, sr: int, path: Path, kbps: int = 128) -> None:
    import lameenc

    out_sr = 44100
    pcm = resample(audio, sr, out_sr)
    pcm16 = (np.clip(pcm, -1, 1) * 32767).astype(np.int16)
    enc = lameenc.Encoder()
    enc.set_bit_rate(kbps)
    enc.set_in_sample_rate(out_sr)
    enc.set_channels(1)
    enc.set_quality(2)
    data = enc.encode(pcm16.tobytes()) + enc.flush()
    path.write_bytes(bytes(data))


def write_wav(audio: np.ndarray, sr: int, path: Path) -> None:
    sf.write(str(path), audio, sr, subtype="PCM_16")


def duration_of(path: Path) -> float:
    try:
        info = sf.info(str(path))
        return round(info.frames / info.samplerate, 2)
    except Exception:
        return 0.0
