"""Sound-effect library: WAV/MP3 clips played where the script has their tag.

A clip uploaded as "door creaking" is inserted wherever the script says
[door creaking] (Eleven v4 names its sound effects the same way). The speech
stops, the clip plays, the speech goes on. Clips are kept out of the
sentence audio, so changing a clip's volume never means re-generating speech.

data/sfx/<id>/meta.json   name, aliases, volume_db, max_seconds, fade_out
data/sfx/<id>/original.*  the uploaded file, untouched
data/sfx/<id>/clip.wav    ready to play: 24 kHz mono, trimmed, faded, levelled
"""

from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf

import audio_utils

GAP_SECONDS = 0.15  # breath between speech and an inserted sound
MAX_UPLOAD_SECONDS = 60.0
SFX_DIR: Path = Path("data/sfx")
_clip_cache: Dict[str, tuple] = {}

NAME_RE = re.compile(r"^[a-z0-9฀-๿][a-z0-9฀-๿ '\-]{0,38}[a-z0-9฀-๿]$")


def init(data_dir: Path) -> None:
    global SFX_DIR
    SFX_DIR = Path(data_dir) / "sfx"
    SFX_DIR.mkdir(parents=True, exist_ok=True)


def norm_name(name: str) -> str:
    n = " ".join((name or "").strip().strip("[]").split())
    return n.lower() if n.isascii() else n


def _meta_path(sid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{8}", sid or ""):
        raise KeyError(sid)
    return SFX_DIR / sid / "meta.json"


def load(sid: str) -> dict:
    p = _meta_path(sid)
    if not p.exists():
        raise KeyError(sid)
    return json.loads(p.read_text(encoding="utf-8"))


def _save(meta: dict) -> None:
    p = _meta_path(meta["id"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def list_all() -> List[dict]:
    out = []
    for d in sorted(SFX_DIR.iterdir()) if SFX_DIR.exists() else []:
        try:
            out.append(load(d.name))
        except (KeyError, ValueError, OSError):
            continue
    return sorted(out, key=lambda m: m["name"])


def names() -> Dict[str, str]:
    """Every tag name and alias -> clip id."""
    out: Dict[str, str] = {}
    for m in list_all():
        for n in [m["name"], *m.get("aliases", [])]:
            out.setdefault(norm_name(n), m["id"])
    return out


# ---------------------------------------------------------------- audio


def read_any(path: Path) -> tuple:
    """-> (mono float32, sr). WAV/FLAC/OGG/MP3 through libsndfile; librosa as a fallback."""
    try:
        x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        try:
            import librosa
        except ImportError as e:  # pragma: no cover
            raise ValueError("อ่านไฟล์เสียงนี้ไม่ได้ ลองแปลงเป็น WAV ก่อน") from e
        x, sr = librosa.load(str(path), sr=None, mono=True)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return np.asarray(x, dtype=np.float32), int(sr)


def _trim(x: np.ndarray, sr: int, floor_db: float = -45.0) -> np.ndarray:
    if not len(x):
        return x
    peak = float(np.max(np.abs(x)))
    if peak < 1e-6:
        return x[:0]
    loud = np.flatnonzero(np.abs(x) > peak * 10 ** (floor_db / 20))
    pad = int(0.02 * sr)
    return x[max(0, loud[0] - pad): min(len(x), loud[-1] + pad)]


def process(src: Path, sr: int, volume_db: float = 0.0, max_seconds: float = 0.0, fade_out: float = 0.05) -> np.ndarray:
    x, file_sr = read_any(src)
    if file_sr != sr:
        x = audio_utils.resample(x, file_sr, sr)
    x = _trim(x, sr)
    if not len(x):
        raise ValueError("ไฟล์นี้ไม่มีเสียง (เงียบทั้งไฟล์)")
    limit = max_seconds if max_seconds and max_seconds > 0 else MAX_UPLOAD_SECONDS
    cut = len(x) > int(limit * sr)
    x = x[: int(limit * sr)].astype(np.float32)
    fi = min(int(0.005 * sr), len(x) // 4)
    if fi:
        x[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
    fo = int(max(fade_out, 0.3 if cut else 0.0) * sr)  # a cut clip always fades out
    fo = min(fo, len(x) // 2)
    if fo:
        x[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
    x = audio_utils._gain_to(x, sr, audio_utils.SEGMENT_LUFS + float(volume_db))
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.97:
        x = x * (0.97 / peak)
    return x.astype(np.float32)


def _original(sid: str) -> Path:
    found = sorted((SFX_DIR / sid).glob("original.*"))
    if not found:
        raise KeyError(sid)
    return found[0]


def rebuild(meta: dict, sr: int) -> dict:
    x = process(_original(meta["id"]), sr, meta.get("volume_db", 0.0), meta.get("max_seconds", 0.0),
                meta.get("fade_out", 0.05))
    out = SFX_DIR / meta["id"] / "clip.wav"
    sf.write(str(out), x, sr, subtype="PCM_16")
    meta["seconds"] = round(len(x) / sr, 2)
    _clip_cache.pop(meta["id"], None)
    return meta


def create(src_bytes: bytes, filename: str, name: str, aliases: List[str], volume_db: float,
           max_seconds: float, sr: int) -> dict:
    sid = uuid.uuid4().hex[:8]
    d = SFX_DIR / sid
    d.mkdir(parents=True)
    ext = (Path(filename or "").suffix.lower() or ".wav")[:6]
    (d / f"original{ext}").write_bytes(src_bytes)
    meta = {"id": sid, "name": name, "aliases": aliases, "volume_db": volume_db, "max_seconds": max_seconds,
            "fade_out": 0.05, "file_name": Path(filename or "").name, "created": time.time()}
    try:
        info_x, info_sr = read_any(d / f"original{ext}")
        meta["original_seconds"] = round(len(info_x) / info_sr, 2)
        rebuild(meta, sr)
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    _save(meta)
    return meta


def update(sid: str, changes: dict, sr: int) -> dict:
    meta = load(sid)
    meta.update(changes)
    rebuild(meta, sr)
    _save(meta)
    return meta


def set_fields(sid: str, changes: dict) -> dict:
    """Name, aliases or description only: the clip audio stays as it is."""
    meta = load(sid)
    meta.update(changes)
    _save(meta)
    return meta


def set_desc(sid: str, desc: str) -> dict:
    return set_fields(sid, {"desc": (desc or "").strip()[:300]})


def remove(sid: str, trash: Path) -> None:
    load(sid)
    trash.mkdir(parents=True, exist_ok=True)
    shutil.move(str(SFX_DIR / sid), str(trash / f"sfx-{sid}-{int(time.time())}"))
    _clip_cache.pop(sid, None)


def clip_path(sid: str) -> Path:
    load(sid)
    return SFX_DIR / sid / "clip.wav"


def clip(sid: str, sr: int) -> Optional[np.ndarray]:
    """The ready clip, or None if it was deleted."""
    try:
        path = clip_path(sid)
        stamp = path.stat().st_mtime_ns
    except (KeyError, OSError):
        return None
    hit = _clip_cache.get(sid)
    if hit and hit[0] == stamp:
        return hit[1]
    x, file_sr = read_any(path)
    if file_sr != sr:
        x = audio_utils.resample(x, file_sr, sr)
    _clip_cache[sid] = (stamp, x)
    return x


def seconds(sid: str) -> float:
    try:
        return float(load(sid).get("seconds") or 0.0)
    except KeyError:
        return 0.0


def compose(speech: np.ndarray, before: List[str], after: List[str], sr: int) -> np.ndarray:
    """[clips before] gap [speech] gap [clips after]; missing clips are skipped."""
    gap = np.zeros(int(GAP_SECONDS * sr), dtype=np.float32)
    parts: List[np.ndarray] = []
    for sid in before or []:
        c = clip(sid, sr)
        if c is not None:
            parts += [c, gap]
    parts.append(speech.astype(np.float32))
    for sid in after or []:
        c = clip(sid, sr)
        if c is not None:
            parts += [gap, c]
    return np.concatenate(parts).astype(np.float32)
