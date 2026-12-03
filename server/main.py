"""Thai Podcast TTS — web app on top of OmniVoice.

Run:  python server/main.py      (then open http://localhost:7860)
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import queue
import re
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))

import audio_utils  # noqa: E402
import prompt_master  # noqa: E402
import quick_check  # noqa: E402
import risk_words  # noqa: E402
import sfx  # noqa: E402
import stretch  # noqa: E402
import tag_catalog  # noqa: E402
import verify  # noqa: E402
from verify import verifier  # noqa: E402
from engine import SAMPLE_RATE, EngineBusy, engine, lock_timeout, max_ref_bytes  # noqa: E402
from thai_text import (  # noqa: E402
    DEFAULT_DICTIONARY,
    NONVERBAL_ALIASES,
    SPEED_TAGS,
    SUGGESTED_MOODS,
    TAG_RE,
    classify_tag,
    set_sfx_names,
    sfx_name_problem,
    estimate_seconds,
    ignored_tags,
    normalize_for_tts,
    split_script,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

APP_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("PODCAST_DATA_DIR", APP_DIR / "data"))
VOICES_DIR = DATA_DIR / "voices"
PROJECTS_DIR = DATA_DIR / "projects"
SERIES_DIR = DATA_DIR / "series"
UNASSIGNED = "_none"  # virtual series for episodes not filed under any story
DICT_FILE = DATA_DIR / "dictionary.json"
APP_SETTINGS = DATA_DIR / "app_settings.json"  # app-wide choices, e.g. {"backend": "mlx"}
for d in (VOICES_DIR, PROJECTS_DIR, SERIES_DIR):
    d.mkdir(parents=True, exist_ok=True)
sfx.init(DATA_DIR)
risk_words.init(DATA_DIR)
prompt_master.init(DATA_DIR)
set_sfx_names(sfx.names())

DEFAULT_SETTINGS = {
    "speed": 1.0,
    "tempo": 1.0,  # slow down after generation (pitch kept); 1.0 = off
    "num_step": 32,
    "target_chars": 150,
    # every generated sentence already carries ~0.1 s of silence on each side,
    # so the real gap is about 0.2 s longer than these numbers
    "pauses": {"clause": 0.2, "sentence": 0.45, "paragraph": 0.9, "section": 1.8},
    "target_lufs": -16.0,
    "genre": "custom",
    "default_mood": "",  # "" = the voice's main clip
    "stretch_method": "psola",  # [ลาก ...] tag: psola (built in) or world (needs pyworld)
    # after rendering: off | quick (no model, instant) | risk (+ Whisper on sentences with risky words,
    # after the whole render) | check (+ Whisper on every sentence, after the render) | auto (Whisper
    # inline, best of 3 takes when misread). off by default: the user listens to every sentence anyway,
    # so checking only adds waiting; turn it on per episode when wanted.
    "verify": "off",
}

# Genre presets: one click sets speed, pauses, sentence length and main mood.
GENRES = {
    "bedtime": {"label": "ฟังสบาย / ก่อนนอน", "hint": "ช้า นุ่ม หยุดยาว เหมาะเปิดฟังเพลินๆ หรือก่อนนอน",
                "speed": 0.9, "tempo": 0.85, "target_chars": 110, "default_mood": "ผ่อนคลาย",
                "pauses": {"clause": 0.35, "sentence": 0.9, "paragraph": 1.8, "section": 3.0}},
    "documentary": {"label": "สารคดี", "hint": "สุขุม ชัดเจน หยุดเป็นจังหวะ",
                    "speed": 1.0, "target_chars": 160, "default_mood": "",
                    "pauses": {"clause": 0.25, "sentence": 0.55, "paragraph": 1.1, "section": 2.2}},
    "history": {"label": "เล่าประวัติศาสตร์", "hint": "จริงจัง ช้า สร้างบรรยากาศ",
                "speed": 0.95, "target_chars": 160, "default_mood": "จริงจัง",
                "pauses": {"clause": 0.25, "sentence": 0.6, "paragraph": 1.2, "section": 2.5}},
    "comedy": {"label": "เรื่องเล่าขำขัน", "hint": "สดใส กระชับ จังหวะเร็ว",
               "speed": 1.05, "target_chars": 140, "default_mood": "สนุก",
               "pauses": {"clause": 0.15, "sentence": 0.35, "paragraph": 0.7, "section": 1.4}},
    "horoscope": {"label": "ดูดวง / พูดคุย", "hint": "อบอุ่น เป็นกันเอง",
                  "speed": 1.0, "target_chars": 150, "default_mood": "อบอุ่น",
                  "pauses": {"clause": 0.2, "sentence": 0.45, "paragraph": 0.9, "section": 1.8}},
    "news": {"label": "ข่าว / สรุปประเด็น", "hint": "ฉับไว เป็นทางการ",
             "speed": 1.05, "target_chars": 160, "default_mood": "จริงจัง",
             "pauses": {"clause": 0.15, "sentence": 0.4, "paragraph": 0.8, "section": 1.6}},
    "custom": {"label": "กำหนดเอง", "hint": "ตั้งค่าทุกอย่างเอง"},
}

_io_lock = threading.RLock()


# ---------------------------------------------------------------------------
# Storage helpers
# ---------------------------------------------------------------------------


def _new_id() -> str:
    return time.strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6]


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def _write_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    _replace(tmp, path)


def _replace(src: Path, dst: Path, tries: int = 20) -> None:
    """os.replace, retried briefly: on Windows it fails while another thread or a
    virus scanner has the target open for a moment."""
    for i in range(tries):
        try:
            src.replace(dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.05)


def _safe_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value or ""):
        raise HTTPException(400, "รหัสไม่ถูกต้อง")
    return value


def user_dictionary() -> Dict[str, str]:
    return _read_json(DICT_FILE, {}) or {}


def voice_dir(voice_id: str) -> Path:
    return VOICES_DIR / _safe_id(voice_id)


def load_voice(voice_id: str) -> dict:
    meta = _read_json(voice_dir(voice_id) / "meta.json")
    if not meta:
        raise HTTPException(404, "ไม่พบเสียงนี้")
    return meta


def project_dir(project_id: str) -> Path:
    return PROJECTS_DIR / _safe_id(project_id)


def load_project(project_id: str) -> dict:
    with _io_lock:
        p = _read_json(project_dir(project_id) / "project.json")
    if not p:
        raise HTTPException(404, "ไม่พบโปรเจกต์")
    for k, v in DEFAULT_SETTINGS.items():  # projects made by an older version
        p["settings"].setdefault(k, v)
    return p


def save_project(p: dict) -> None:
    p["updated"] = time.time()
    with _io_lock:
        _write_json(project_dir(p["id"]) / "project.json", p)


def _voice_or_none(voice_id: Optional[str]) -> Optional[dict]:
    if not voice_id:
        return None
    return _read_json(VOICES_DIR / voice_id / "meta.json")


_voice_index_cache: dict = {"at": 0.0, "index": None}


def _invalidate_voice_index() -> None:
    _voice_index_cache["index"] = None


def _voice_index() -> Dict[str, dict]:
    """Voices by name for [เสียง ...] tags: full name, and the first word
    (e.g. "V05" for "V05 ยาย 53 (...)") when only one voice starts with it."""
    now = time.time()
    idx = _voice_index_cache["index"]
    if idx is not None and now - _voice_index_cache["at"] < 2.0:
        return idx
    idx, first = {}, {}
    for d in VOICES_DIR.iterdir() if VOICES_DIR.exists() else []:
        meta = _read_json(d / "meta.json")
        if not meta:
            continue
        name = (meta.get("name") or "").strip().casefold()
        if name:
            idx[name] = meta
            first.setdefault(name.split()[0], []).append(meta)
    for word, metas in first.items():
        if len(metas) == 1:
            idx.setdefault(word, metas[0])
    _voice_index_cache.update(at=now, index=idx)
    return idx


def segment_voice(seg: dict, project_voice: Optional[dict]):
    """-> (voice, warning). A [เสียง ...] tag picks a voice from the library;
    the per-sentence menu (voice_override: voice id, "" = episode voice) wins."""
    override = seg.get("voice_override")
    if override is not None:
        if not override:
            return project_voice, None
        v = _voice_or_none(override)
        if v:
            return v, None
        return project_voice, "เสียงที่เลือกไว้ถูกลบจากคลังเสียงแล้ว จึงใช้เสียงหลักของตอนแทน"
    name = (seg.get("voice") or "").strip()
    if not name:
        return project_voice, None
    v = _voice_index().get(name.casefold())
    if v:
        return v, None
    return project_voice, f"ไม่พบเสียง “{name}” ในคลังเสียง จึงใช้เสียงหลักของตอนแทน"


def resolve_prompt(voice: Optional[dict], seg: dict, settings: dict):
    """-> (prompt_path, mood_used, warning). Missing mood falls back to the main clip."""
    if not voice:
        return None, "", None
    override = seg.get("mood_override")
    wanted = (override if override is not None else seg.get("mood")) or settings.get("default_mood") or ""
    moods = voice.get("moods", {})
    base = VOICES_DIR / voice["id"] / "prompt.pt"
    if wanted == "__base__":
        return base, "", None
    if wanted:
        # [excited] uses a clip named "excited", else "ตื่นเต้น", else "ดีใจ" (see tag_catalog)
        by_name = {(k.lower() if k.isascii() else k): k for k in moods}
        for cand in tag_catalog.mood_candidates(wanted):
            clip = by_name.get(cand.lower() if cand.isascii() else cand)
            if clip:
                return VOICES_DIR / voice["id"] / "moods" / moods[clip]["dir"] / "prompt.pt", clip, None
    if wanted:
        return base, "", f"เสียงนี้ยังไม่มีอารมณ์ “{wanted}” จึงใช้คลิปหลักแทน"
    return base, "", None


def segment_speed(seg: dict, settings: dict) -> float:
    return round(float(settings["speed"]) * float(seg.get("speed") or 1.0), 3)


def render_key(seg: dict, p: dict, voice: Optional[dict] = None) -> str:
    """Identifies the audio a segment should have; changes => regenerate."""
    s = p["settings"]
    if voice is None:
        voice = _voice_or_none(p.get("voice_id"))
    voice, _ = segment_voice(seg, voice)
    prompt, mood, _ = resolve_prompt(voice, seg, s)
    stamp = prompt.stat().st_mtime if prompt and prompt.exists() else 0
    vid = voice["id"] if voice else p.get("voice_id")
    vox = engine.backend == "voxcpm2"
    speed = "-" if vox else segment_speed(seg, s)  # VoxCPM2 ignores speed (stretching made it wavy)
    raw = f'{seg["tts_text"]}|{vid}|{mood}|{stamp}|{speed}|{s["num_step"]}'
    if stretch.has_stretch(seg["tts_text"]):  # only these sentences depend on the method
        raw += f'|{s.get("stretch_method") or "psola"}'
    if vox:  # a different model: its audio never counts as OmniVoice's (or back)
        raw += "|voxcpm2+text"  # +text: clones with the clip's transcript (older audio: clip only)
        if engine.vox_impl == "pytorch":  # the original model: audio from the MLX port is stale (it sounded wavy)
            raw += "+pt"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _legacy_key(seg: dict, p: dict, voice: Optional[dict]) -> Optional[str]:
    """Audio made by the first app version (no moods) stays valid if nothing changed."""
    if engine.backend == "voxcpm2":  # that audio was made by OmniVoice
        return None
    _, mood, _ = resolve_prompt(voice, seg, p["settings"])
    if mood or seg.get("voice") or seg.get("voice_override") or float(seg.get("speed") or 1.0) != 1.0:
        return None
    s = p["settings"]
    raw = f'{seg["tts_text"]}|{p.get("voice_id")}|{s["speed"]}|{s["num_step"]}'
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _quick_rec(seg: dict) -> Optional[dict]:
    q = seg.get("quick")
    return q if q and q.get("audio_key") == seg.get("audio_key") else None


def episode_rate(p: dict) -> Optional[float]:
    return quick_check.reference_rate(_quick_rec(s) for s in p["segments"])


_NO_REF = object()


def segment_view(seg: dict, p: dict, voice: Optional[dict] = None, ref_cps=_NO_REF) -> dict:
    out = dict(seg)
    seg_voice, voice_warning = segment_voice(seg, voice)
    _, mood_used, warning = resolve_prompt(seg_voice, seg, p["settings"])
    out["mood_used"] = mood_used
    out["mood_warning"] = warning
    override = seg.get("voice_override")
    custom = bool(override) if override is not None else bool(seg.get("voice"))
    out["voice_used"] = seg_voice["name"] if custom and seg_voice and not voice_warning else None
    out["voice_id_used"] = seg_voice["id"] if seg_voice else None
    out["voice_warning"] = voice_warning
    skipped = ignored_tags(seg["text"])
    out["tag_warning"] = f"ข้ามแท็กที่แอปไม่รู้จัก (ไม่ถูกอ่านออกเสียง): {' '.join(skipped)}" if skipped else None
    odd = [w for w in (stretch.unknown_style(m.group(1)) for m in TAG_RE.finditer(seg["text"])) if w]
    if odd:
        note = f"ไม่รู้จักสไตล์ลากเสียง “{'”, “'.join(odd)}” จึงลากแบบระดับเสียงคงที่ (สไตล์ที่มี: สั่น ขึ้น ลง)"
        out["tag_warning"] = f'{out["tag_warning"]} · {note}' if out["tag_warning"] else note
    has_audio = bool(seg.get("audio_key")) and (project_dir(p["id"]) / "segments" / f'{seg["id"]}.wav').exists()
    if seg.get("status") == "error":
        out["state"] = "error"
    elif not has_audio:
        out["state"] = "pending"
    elif seg.get("audio_key") != render_key(seg, p, voice) and seg.get("audio_key") != _legacy_key(seg, p, voice):
        out["state"] = "stale"
    else:
        out["state"] = "done"
    chk = seg.get("check")
    out["check"] = chk if (out["state"] == "done" and chk and chk.get("audio_key") == seg.get("audio_key")) else None
    if out["check"] is None:
        out["takes"] = []
    out.pop("quick", None)
    qrec = _quick_rec(seg) if out["state"] == "done" else None
    if ref_cps is _NO_REF:
        ref_cps = episode_rate(p) if qrec else None
    out["quick"] = quick_check.judge(qrec, ref_cps, segment_speed(seg, p["settings"])) if qrec else None
    if out["check"] and out["check"].get("word_times"):
        out["check"] = {k: v for k, v in out["check"].items() if k != "word_times"}
    out["risks"] = risk_words.sentence_risks(seg)
    out["est_seconds"] = estimate_seconds(seg["text"])
    out["sfx_names"] = {k: [_sfx_label(i) for i in seg.get(f"sfx_{k}") or []] for k in ("before", "after")}
    gone = [n for k in ("before", "after") for n in out["sfx_names"][k] if n.startswith("?")]
    out["sfx_warning"] = "เสียงประกอบบางไฟล์ถูกลบจากคลังแล้ว จึงข้ามไป" if gone else None
    return out


def _sfx_label(sid: str) -> str:
    try:
        return sfx.load(sid)["name"]
    except KeyError:
        return "?" + sid


def project_view(p: dict, with_series: bool = True) -> dict:
    out = {k: v for k, v in p.items() if k != "segments"}
    voice = _voice_or_none(p.get("voice_id"))
    ref = episode_rate(p)
    segs = [segment_view(s, p, voice, ref) for s in p["segments"]]
    out["segments"] = segs
    counts = {"done": 0, "pending": 0, "stale": 0, "error": 0}
    for s in segs:
        counts[s["state"]] += 1
    out["counts"] = counts
    checks = {"ok": 0, "warn": 0, "bad": 0, "skip": 0, "error": 0, "unchecked": 0}
    for sv in segs:
        if sv["state"] == "done":
            chk = sv.get("check") or {}
            verdict = "ok" if chk.get("approved") else chk.get("verdict", "unchecked")
            checks[verdict] = checks.get(verdict, 0) + 1
            if chk.get("approved"):
                checks["approved"] = checks.get("approved", 0) + 1
    checks["quick_warn"] = sum(1 for sv in segs if (sv.get("quick") or {}).get("verdict") == "warn"
                               and not (sv.get("check") or {}).get("approved"))
    checks["risky"] = sum(1 for sv in segs if sv["state"] == "done" and _open_risks(sv, p["id"]))
    out["check_counts"] = checks
    out["est_total_seconds"] = round(sum(s["est_seconds"] / segment_speed(s, p["settings"]) / (p["settings"].get("tempo") or 1.0) for s in segs)
                                     + sum(p["settings"]["pauses"].get(s["pause"], 0.5) + s.get("extra_pause", 0) for s in segs)
                                     + sum(sfx.seconds(i) + sfx.GAP_SECONDS for s in segs
                                           for i in (s.get("sfx_before") or []) + (s.get("sfx_after") or [])), 1)
    out["audio_seconds"] = round(sum(s.get("duration", 0) for s in segs if s["state"] == "done"), 1)
    out["job"] = jobs.status(p["id"])
    if not with_series:
        return out
    sid = _series_of(p)
    s = _unassigned_series() if sid == UNASSIGNED else _read_json(SERIES_DIR / f"{sid}.json")
    out["series_id"], out["series_title"] = sid, s["title"]
    eps = [e["id"] for e in _episodes(sid)] if sid else []
    out["episode_number"] = eps.index(p["id"]) + 1 if p["id"] in eps else None
    return out


def make_segments(script: str, settings: dict, old: List[dict]) -> List[dict]:
    """Split the script; reuse ids/audio of sentences whose text did not change."""
    target = int(settings.get("target_chars", 150))
    pool: Dict[tuple, List[dict]] = {}
    for s in old:
        pool.setdefault((s["text"], s.get("mood"), s.get("speed", 1.0), s.get("voice")), []).append(s)
    d = user_dictionary()
    out = []
    for seg in split_script(script, target_chars=target, max_chars=int(target * 1.45), min_chars=max(20, target // 4)):
        reuse = pool.get((seg.text, seg.mood, seg.speed, seg.voice))
        base = reuse.pop(0) if reuse else {"id": uuid.uuid4().hex[:8], "status": "pending"}
        base.update(
            text=seg.text,
            tts_text=normalize_for_tts(seg.text, d),
            pause=seg.pause,
            section=seg.section,
            paragraph=seg.paragraph,
            mood=seg.mood,
            speed=seg.speed,
            extra_pause=seg.extra_pause,
            section_title=seg.section_title,
            voice=seg.voice,
            sfx_before=seg.sfx_before,
            sfx_after=seg.sfx_after,
        )
        out.append(base)
    return out


# ---------------------------------------------------------------------------
# Background generation (one sentence at a time, saved after each)
# ---------------------------------------------------------------------------


# Listen-back check (verify.py) and "best of N" takes
#   settings["verify"]: off | check (flag only) | auto (flag, and when Whisper
#   hears a clear misreading make up to MAX_TAKES takes and keep the best)
VERIFY_MODES = ("off", "quick", "risk", "check", "auto")
WHISPER_AFTER = ("risk", "check")  # Whisper runs after the whole render, never makes the user wait
MAX_TAKES = int(os.environ.get("PODCAST_MAX_TAKES", "3"))


def verify_mode(p: dict) -> str:
    m = (p.get("settings") or {}).get("verify", "off")
    return m if m in VERIFY_MODES else "off"


def _open_risks(seg: dict, pid: str) -> List[dict]:
    """Risky words of a sentence the user has not confirmed in this episode."""
    return [r for r in (seg.get("risks") if "risks" in seg else risk_words.sentence_risks(seg))
            if not risk_words.ok_here(r["word"], pid)]


def quick_audio(audio: np.ndarray, tts_text: str) -> Optional[dict]:
    try:
        return quick_check.analyze(audio, SAMPLE_RATE, tts_text)
    except Exception:  # never fail the sentence for it
        log.exception("quick check failed")
        return None


def take_path(seg_dir: Path, sid: str, n: int) -> Path:
    return seg_dir / f"{sid}.take{int(n)}.wav"


def clear_takes(seg_dir: Path, sid: str) -> None:
    for f in seg_dir.glob(f"{sid}.take*.wav"):
        try:
            f.unlink()
        except OSError:
            pass


def check_audio(audio: np.ndarray, tts_text: str) -> dict:
    try:
        return verifier.check(audio, SAMPLE_RATE, tts_text)
    except Exception as e:  # Whisper missing / failed: never fail the sentence for it
        log.exception("listen-back check failed")
        return {"verdict": "error", "cer": None, "ratio": None, "note": str(e), "checked_at": round(time.time())}


def _take_summary(n: int, audio: np.ndarray, check: dict) -> dict:
    keep = ("verdict", "cer", "ratio", "note", "heard", "heard_words", "ref_words", "issues")
    return {"n": n, "duration": round(len(audio) / SAMPLE_RATE, 2), **{k: check.get(k) for k in keep}}


class Jobs:
    KIND_LABEL = {"generate": "สร้างเสียง", "verify": "ตรวจเสียง", "retake": "สร้างหลายรอบ"}

    def __init__(self) -> None:
        self.q: "queue.Queue[tuple]" = queue.Queue()
        self.state: Dict[str, dict] = {}
        threading.Thread(target=self._worker, daemon=True).start()

    def status(self, pid: str) -> Optional[dict]:
        return self.state.get(pid)

    def submit(self, pid: str, seg_ids: List[str], kind: str = "generate") -> dict:
        cur = self.state.get(pid)
        if cur and cur["state"] in ("queued", "running"):
            raise HTTPException(409, "โปรเจกต์นี้กำลังสร้างเสียงอยู่")
        st = {"state": "queued", "kind": kind, "total": len(seg_ids), "done": 0, "failed": 0, "current": None,
              "started": time.time(), "cancel": False, "message": "", "phase": "", "flagged": 0, "retaken": 0}
        self.state[pid] = st
        self.q.put((pid, seg_ids, kind))
        return st

    def cancel(self, pid: str) -> None:
        st = self.state.get(pid)
        if st:
            st["cancel"] = True

    def _worker(self) -> None:
        while True:
            pid, seg_ids, kind = self.q.get()
            st = self.state[pid]
            st["state"] = "running"
            try:
                self._run(pid, seg_ids, st, kind)
                st["state"] = "cancelled" if st["cancel"] else "finished"
            except Exception as e:  # pragma: no cover
                log.exception("job failed")
                st["state"], st["message"] = "error", str(e)
            st["current"] = None
            st["phase"] = ""
            st["finished"] = time.time()

    @staticmethod
    def _same(a: dict, b: dict) -> bool:
        keys = ("tts_text", "mood", "speed", "voice", "voice_override")
        return all(a.get(k) == b.get(k) for k in keys)

    def _save_result(self, pid: str, sid: str, seg: dict, result: dict) -> None:
        with _io_lock:  # re-read so edits made meanwhile are kept
            p = load_project(pid)
            for s in p["segments"]:
                if s["id"] == sid:
                    if self._same(s, seg):
                        s.update(result)
                    break
            save_project(p)

    def _best_of(self, make, first: tuple, seg: dict, st: dict, force: bool) -> tuple:
        """first = (n, audio, check). Make more takes until one is heard OK
        (or all MAX_TAKES when force). -> (best (n, audio, check), all takes)."""
        cands = [first]
        others = [v for v in range(MAX_TAKES + 1) if v != first[0]][:MAX_TAKES - 1]
        for i, v in enumerate(others, start=2):
            if st["cancel"]:
                break
            if not force and cands[-1][2].get("verdict") == "ok":
                break
            st["phase"] = f"รอบที่ {i}/{MAX_TAKES}"
            a = make(v)
            cands.append((v, a, check_audio(a, seg["tts_text"])))
        best = min(cands, key=lambda c: verify.score(c[2]))
        return best, cands

    def _run(self, pid: str, seg_ids: List[str], st: dict, kind: str = "generate") -> None:
        while engine.state == "loading":
            st["message"] = "กำลังโหลดโมเดล…"
            time.sleep(1)
        st["message"] = ""
        seg_dir = project_dir(pid) / "segments"
        seg_dir.mkdir(exist_ok=True)
        made: List[str] = []
        for sid in seg_ids:
            if st["cancel"]:
                return
            p = load_project(pid)
            seg = next((s for s in p["segments"] if s["id"] == sid), None)
            if seg is None:
                st["done"] += 1
                continue
            st["current"], st["phase"] = sid, ""
            try:
                if kind == "verify":
                    result = self._verify_only(p, seg, seg_dir, st)
                else:
                    result = self._render(p, seg, seg_dir, st, force=(kind == "retake"))
            except Exception as e:
                log.exception("segment %s failed", sid)
                result = {"status": "error", "error": str(e)} if kind != "verify" else {}
                st["failed"] += 1
            if result:
                self._save_result(pid, sid, seg, result)
                if (result.get("check") or {}).get("verdict") in ("warn", "bad"):
                    st["flagged"] += 1
                if kind == "generate" and result.get("status") == "done":
                    made.append(sid)
            st["done"] += 1
        if kind == "generate" and made and not st["cancel"]:
            self._listen_after(pid, made, st)

    def _listen_after(self, pid: str, made: List[str], st: dict) -> None:
        """risk / check mode: Whisper listens once the audio is all there."""
        p = load_project(pid)
        mode = verify_mode(p)
        if mode not in WHISPER_AFTER:
            return
        want = set(made)
        segs = [s for s in p["segments"] if s["id"] in want]
        if mode == "risk":
            segs = [s for s in segs if _open_risks(s, pid)]
        if not segs:
            return
        st.update(kind="verify", total=len(segs), done=0, started=time.time(), message="",
                  after_render=mode)
        self._run(pid, [s["id"] for s in segs], st, "verify")

    def _verify_only(self, p: dict, seg: dict, seg_dir: Path, st: dict) -> dict:
        path = seg_dir / f'{seg["id"]}.wav'
        if not path.exists() or seg.get("status") != "done":
            return {}
        st["phase"] = "กำลังฟังตรวจ"
        audio, sr = sf.read(str(path), dtype="float32")
        audio = np.asarray(audio).reshape(-1)
        check = verifier.check(audio, sr, seg["tts_text"])
        out = {"check": dict(check, audio_key=seg.get("audio_key"), take=seg.get("take", 0))}
        if not _quick_rec(seg):
            q = quick_audio(audio, seg["tts_text"])
            if q:
                out["quick"] = dict(q, audio_key=seg.get("audio_key"))
        return out

    def _render(self, p: dict, seg: dict, seg_dir: Path, st: dict, force: bool = False) -> dict:
        sid = seg["id"]
        voice = _voice_or_none(p["voice_id"])
        prompt, _, _ = resolve_prompt(segment_voice(seg, voice)[0], seg, p["settings"])
        if prompt is None:
            raise RuntimeError("ยังไม่ได้เลือกเสียง")
        speed, steps = segment_speed(seg, p["settings"]), p["settings"]["num_step"]
        method = p["settings"].get("stretch_method") or "psola"
        key = render_key(seg, p, voice)

        def make(variant: int) -> np.ndarray:
            extra = {"variant": variant} if variant else {}  # take 1 = the plain call, as before
            return stretch.synthesize(
                seg["tts_text"], lambda t: engine.synthesize(t, prompt, speed, steps, **extra),
                SAMPLE_RATE, method=method)

        t0 = time.time()
        mode = verify_mode(p)
        existing = seg_dir / f"{sid}.wav"
        if force and seg.get("audio_key") == key and existing.exists():
            a0, _ = sf.read(str(existing), dtype="float32")  # the take we already have counts as take 1
            first_n = int(seg.get("take") or 0)
            audio = np.asarray(a0).reshape(-1)
        else:
            first_n, audio = 0, make(0)
        clear_takes(seg_dir, sid)
        check, takes = None, []
        if mode == "auto" or force:
            st["phase"] = "กำลังฟังตรวจ"
            check = check_audio(audio, seg["tts_text"])
            if force or (mode == "auto" and check.get("verdict") == "bad"):
                (best_n, audio, check), cands = self._best_of(make, (first_n, audio, check), seg, st, force)
                if len(cands) > 1:
                    st["retaken"] += 1
                    for n, a, c in cands:
                        sf.write(str(take_path(seg_dir, sid, n)), a, SAMPLE_RATE, subtype="PCM_16")
                    takes = [_take_summary(n, a, c) for n, a, c in cands]
                first_n = best_n
        sf.write(str(existing), audio, SAMPLE_RATE, subtype="PCM_16")
        quick = quick_audio(audio, seg["tts_text"]) if mode != "off" or force else None
        return {"status": "done", "audio_key": key, "engine": engine.backend,
                "quick": dict(quick, audio_key=key) if quick else None,
                "duration": round(len(audio) / SAMPLE_RATE, 2), "render_seconds": round(time.time() - t0, 2),
                "error": None, "take": first_n, "takes": takes,
                "check": dict(check, audio_key=key, take=first_n) if check else None}


jobs = Jobs()


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

from contextlib import asynccontextmanager  # noqa: E402


@asynccontextmanager
async def _lifespan(_app):
    saved = (_read_json(APP_SETTINGS, {}) or {}).get("backend")
    if saved in ("torch", "mlx", "voxcpm2") and not engine.mock and not os.environ.get("OMNIVOICE_BACKEND"):
        if saved != "torch" and not engine.backends()[saved]:
            log.warning("%s was selected but is not installed; using PyTorch", saved)
        else:
            engine.backend = saved
    try:  # built-in readings may have changed since the projects were saved
        _refresh_all_tts(user_dictionary())
    except Exception:  # never block start-up
        log.exception("could not refresh the model text of saved projects")
    try:  # listen-back checks: learned pairs, then re-score saved checks with today's rules
        _load_accepted()
        _rejudge_all()
    except Exception:
        log.exception("could not re-score saved checks")
    # sentences made before the quick check existed: measure them in the background
    threading.Thread(target=_backfill_quick, daemon=True).start()
    try:  # sentences split by an older version that did not know a tag yet
        n = _resplit_stale_projects()
        if n:
            log.info("re-split %d episode(s) whose sentences still held pause/mood/effect tags", n)
    except Exception:
        log.exception("could not re-split old projects")
    engine.start_loading()
    yield
    engine.shutdown()


app = FastAPI(title="Thai Podcast TTS", lifespan=_lifespan)


# ---------------------------------------------------------------------------
# Access control (OV-01)
#   * default: loopback only. Requests must carry Host localhost / 127.0.0.1 /
#     ::1 (stops DNS-rebinding pages), and state-changing requests from another
#     origin are refused (stops other web pages posting to the app).
#   * LAN use needs PODCAST_AUTH_TOKEN (16+ characters): open
#     http://<mac-ip>:7860/?token=<token> once; a cookie keeps you signed in.
#     main.py refuses to listen on a non-loopback HOST without a token.
# ---------------------------------------------------------------------------

import hmac  # noqa: E402
from urllib.parse import urlsplit  # noqa: E402

from fastapi import Request  # noqa: E402
from fastapi.responses import JSONResponse, RedirectResponse  # noqa: E402

LOOPBACK = {"localhost", "127.0.0.1", "::1"}
TOKEN_COOKIE = "podcast_token"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def auth_token() -> str:
    return os.environ.get("PODCAST_AUTH_TOKEN", "").strip()


def _host_only(netloc: str) -> str:
    netloc = (netloc or "").strip().lower()
    if netloc.startswith("["):  # [::1]:7860
        return netloc[1:].split("]", 1)[0]
    if netloc.count(":") > 1:  # bare IPv6
        return netloc
    return netloc.split(":", 1)[0]


def allowed_hosts() -> set:
    extra = {h.strip().lower() for h in os.environ.get("PODCAST_ALLOWED_HOSTS", "").split(",") if h.strip()}
    return LOOPBACK | extra


def check_bind(host: str, token: str) -> Optional[str]:
    """Error message if serving `host` would expose the app without a token."""
    if _host_only(host) in LOOPBACK:
        return None
    if len(token) < 16 or any(c.isspace() or c in "<>'\"" for c in token) or len(set(token)) < 6:
        return ("ไม่เปิดให้เครื่องอื่นในวงแลนเข้าถึงโดยไม่มีรหัสผ่านที่ปลอดภัย: ตั้ง PODCAST_AUTH_TOKEN "
                "(อย่างน้อย 16 ตัว ไม่มีช่องว่างหรือ < > เช่น สร้างด้วย  openssl rand -hex 16) "
                f"หรือใช้ HOST=127.0.0.1 (refusing to listen on {host} without PODCAST_AUTH_TOKEN)")
    return None


def _deny(request: Request, status: int, message: str):
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": message}, status_code=status)
    return HTMLResponse(f"<!doctype html><meta charset='utf-8'><p style='font:16px sans-serif;margin:2em'>{message}</p>",
                        status_code=status)


@app.middleware("http")
async def _access_guard(request: Request, call_next):
    token = auth_token()
    host_header = request.headers.get("host", "")
    if not token and _host_only(host_header) not in allowed_hosts():
        return _deny(request, 403, "เข้าได้เฉพาะจากเครื่องนี้ (localhost) เท่านั้น")
    if request.method not in SAFE_METHODS:
        origin = request.headers.get("origin")
        if origin is not None and (origin == "null" or urlsplit(origin).netloc.lower() != host_header.lower()):
            return _deny(request, 403, "ปฏิเสธคำขอจากเว็บไซต์อื่น (cross-origin request blocked)")
    if token:
        given_q = request.query_params.get("token")
        if request.url.path == "/" and given_q is not None:
            if hmac.compare_digest(given_q.encode(), token.encode()):
                resp = RedirectResponse("/", status_code=303)
                resp.set_cookie(TOKEN_COOKIE, token, httponly=True, samesite="strict", max_age=30 * 86400)
                return resp
            return _deny(request, 401, "รหัสไม่ถูกต้อง")
        given = request.cookies.get(TOKEN_COOKIE, "")
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            given = auth[7:].strip()
        if not given or not hmac.compare_digest(given.encode(), token.encode()):
            return _deny(request, 401, "ต้องใส่รหัส: เปิด http://&lt;ที่อยู่เครื่อง&gt;:7860/?token=&lt;รหัส&gt; หนึ่งครั้ง")
    return await call_next(request)


@app.get("/api/status")
def status():
    return {"engine": engine.state, "device": engine.device, "error": engine.error, "mock": engine.mock,
            "model": engine.model_name, "asr_loaded": engine.asr_loaded,
            "backend": engine.backend, "backends": engine.backends()}


class BackendBody(BaseModel):
    backend: str


@app.post("/api/engine/backend")
def engine_backend(body: BackendBody):
    """Switch between PyTorch (original), MLX (faster on Apple Silicon) and VoxCPM2 (another model)."""
    if any(st.get("state") in ("queued", "running") for st in jobs.state.values()):
        raise HTTPException(409, "กำลังสร้างเสียงอยู่ รอให้เสร็จหรือกดหยุดก่อนเปลี่ยนตัวประมวลผล")
    try:
        engine.set_backend(body.backend)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    settings = _read_json(APP_SETTINGS, {}) or {}
    settings["backend"] = engine.backend
    _write_json(APP_SETTINGS, settings)
    return status()


@app.post("/api/engine/load")
def engine_load():
    """Retry loading the model after a failure, without restarting the app."""
    engine.start_loading()
    return status()


ALLOWED_REF_EXT = re.compile(r"\.[a-z0-9]{1,5}")


def _store_upload(file: UploadFile, folder: Path) -> Path:
    """Save an uploaded reference clip as folder/ref<ext>, with a size cap."""
    ext = (Path(file.filename or "ref.wav").suffix or ".wav").lower()
    if not ALLOWED_REF_EXT.fullmatch(ext):
        ext = ".wav"
    ref_path = folder / f"ref{ext}"
    limit, size = max_ref_bytes(), 0
    with ref_path.open("wb") as f:
        while True:
            chunk = file.file.read(1 << 20)
            if not chunk:
                break
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"ไฟล์เสียงใหญ่เกิน {limit // 1048576} MB ใช้คลิปสั้น 5–10 วินาที")
            f.write(chunk)
    if size == 0:
        raise HTTPException(400, "ไฟล์เสียงว่างเปล่า")
    return ref_path


# ---- voices ----------------------------------------------------------------


@app.get("/api/voices")
def list_voices():
    out = []
    for d in sorted(VOICES_DIR.iterdir(), reverse=True):
        meta = _read_json(d / "meta.json")
        if meta:
            out.append(meta)
    return out


@app.post("/api/voices")
def create_voice(name: str = Form(...), ref_text: str = Form(""), file: UploadFile = File(...)):
    vid = _new_id()
    d = VOICES_DIR / vid
    d.mkdir(parents=True)
    try:
        ref_path = _store_upload(file, d)
        text = engine.create_prompt(ref_path, ref_text.strip() or None, d / "prompt.pt", timeout=lock_timeout())
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    except EngineBusy as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(503, str(e))
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, f"สร้างเสียงไม่สำเร็จ: {e}")
    dur = audio_utils.duration_of(ref_path)
    meta = {"id": vid, "name": name.strip() or "เสียงใหม่", "ref_text": text, "ref_file": ref_path.name,
            "ref_seconds": dur, "auto_transcribed": not ref_text.strip(), "created": time.time()}
    _write_json(d / "meta.json", meta)
    _invalidate_voice_index()
    return meta


class VoiceUpdate(BaseModel):
    name: Optional[str] = None
    ref_text: Optional[str] = None
    desc: Optional[str] = None  # who this voice is, for the Prompt Master (เพศ วัย บุคลิก เหมาะกับบทไหน)


@app.put("/api/voices/{vid}")
def update_voice(vid: str, body: VoiceUpdate):
    meta = load_voice(vid)
    d = voice_dir(vid)
    if body.name is not None:
        meta["name"] = body.name.strip() or meta["name"]
    if body.desc is not None:
        meta["desc"] = body.desc.strip()[:300]
    if body.ref_text is not None and body.ref_text.strip() != meta["ref_text"]:
        try:
            meta["ref_text"] = engine.create_prompt(d / meta["ref_file"], body.ref_text.strip(), d / "prompt.pt")
        except Exception as e:
            raise HTTPException(400, f"สร้างเสียงไม่สำเร็จ: {e}")
        meta["auto_transcribed"] = False
        meta["rebuilt"] = time.time()
    _write_json(d / "meta.json", meta)
    _invalidate_voice_index()
    return meta


@app.delete("/api/voices/{vid}")
def delete_voice(vid: str):
    load_voice(vid)
    in_use = [p["title"] for p in _all_projects() if p.get("voice_id") == vid]
    if in_use:
        raise HTTPException(409, "เสียงนี้ยังถูกใช้ในโปรเจกต์: " + ", ".join(in_use))
    trash = DATA_DIR / "trash"
    trash.mkdir(exist_ok=True)
    shutil.move(str(voice_dir(vid)), str(trash / f"voice-{vid}"))
    _invalidate_voice_index()
    return {"ok": True}


@app.get("/api/voices/{vid}/reference")
def voice_reference(vid: str):
    meta = load_voice(vid)
    return FileResponse(voice_dir(vid) / meta["ref_file"])


@app.get("/api/voices/{vid}/prompt")
def voice_prompt_download(vid: str):
    meta = load_voice(vid)
    return FileResponse(voice_dir(vid) / "prompt.pt", filename=f'{meta["name"]}.pt')


class PreviewBody(BaseModel):
    text: str
    speed: float = 1.0
    mood: str = ""
    raw: bool = False  # text is already normalized


@app.post("/api/voices/{vid}/preview")
def voice_preview(vid: str, body: PreviewBody):
    voice = load_voice(vid)
    text = body.text[:400] if body.raw else normalize_for_tts(body.text[:400], user_dictionary())
    prompt, _, _ = resolve_prompt(voice, {"mood": body.mood}, {"default_mood": ""})
    try:
        audio = stretch.synthesize(
            text, lambda t: engine.synthesize(t, prompt, body.speed, timeout=lock_timeout()), SAMPLE_RATE)
    except EngineBusy as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(400, str(e))
    buf = io.BytesIO()  # in memory: no leftover file, no clash between two previews
    sf.write(buf, audio, SAMPLE_RATE, subtype="PCM_16", format="WAV")
    return Response(buf.getvalue(), media_type="audio/wav")


# ---------------------------------------------------------------- tag guide samples
# The "Audio Tags" tab plays each tag's example twice: as written, and the same
# words without the tag. Clips are made on first request with the chosen voice
# and kept in data/cache/tag_samples, so later visits play instantly.
TAG_SAMPLES_DIR = DATA_DIR / "cache" / "tag_samples"
_TAGS_BY_KEY = {t["key"]: t for t in tag_catalog.TAGS}


def _voice_tag_name(v: dict) -> str:
    name = (v.get("name") or "").strip()
    first = name.split()[0] if name else ""
    return first if first and _voice_index().get(first.casefold(), {}).get("id") == v["id"] else name


def tag_sample_script(entry: dict, variant: str, other: Optional[dict]) -> str:
    """variant "tagged" = the example as written; "plain" = same words, no tags."""
    text = entry.get("sample") or ""
    if variant == "plain":
        text = entry.get("plain") or text
    if "{voice}" in text:
        text = text.replace("{voice}", f"[voice {_voice_tag_name(other)}]" if other else "")
    if variant == "plain" and not entry.get("plain"):
        text = "\n".join(re.sub(r"\s{2,}", " ", TAG_RE.sub(" ", line)).strip() for line in text.split("\n"))
    return text.strip()


def render_snippet(script: str, voice: dict, num_step: int = 32) -> np.ndarray:
    """A short script with tags -> one clip (moods, speeds, pauses and voices applied)."""
    settings = dict(DEFAULT_SETTINGS, default_mood="")
    dictionary = user_dictionary()
    chunks, pauses = [], []
    for seg in split_script(script, 150, 220, 8):
        sd = {"mood": seg.mood, "voice": seg.voice}
        v = segment_voice(sd, voice)[0]
        prompt, _, _ = resolve_prompt(v, sd, settings)
        speed = segment_speed({"speed": seg.speed}, settings)
        audio = stretch.synthesize(
            normalize_for_tts(seg.text, dictionary),
            lambda t, prompt=prompt, speed=speed: engine.synthesize(t, prompt, speed, num_step, timeout=lock_timeout()),
            SAMPLE_RATE)
        chunks.append(audio_utils._gain_to(audio.astype(np.float32), SAMPLE_RATE, audio_utils.SEGMENT_LUFS))
        pauses.append(settings["pauses"][seg.pause] + seg.extra_pause)
    gain = audio_utils.episode_gain(chunks, pauses, SAMPLE_RATE, settings["target_lufs"])
    lead = np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32)
    return np.concatenate([lead, audio_utils._join(chunks, pauses, SAMPLE_RATE) * gain, lead]).astype(np.float32)


def _tag_sample_path(key: str, variant: str, voice: dict, other: Optional[dict], num_step: int) -> Path:
    script = tag_sample_script(_TAGS_BY_KEY[key], variant, other)
    stamps = []
    for vid in {voice["id"], (other or {}).get("id")} - {None}:
        d = VOICES_DIR / vid
        stamps += [f"{f.relative_to(d)}:{f.stat().st_mtime_ns}" for f in sorted(d.rglob("prompt.pt"))]
    raw = "|".join([script, voice["id"], (other or {}).get("id") or "", str(num_step), engine.backend or "",
                    json.dumps({**DEFAULT_DICTIONARY, **user_dictionary()}, sort_keys=True, ensure_ascii=False),
                    *stamps])
    h = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    return TAG_SAMPLES_DIR / voice["id"] / f"{key}-{variant}-{h}.wav"


class TagSampleQuery(BaseModel):
    voice: str
    other: str = ""
    num_step: int = 32


def _tag_sample_args(key: str, variant: str, q: TagSampleQuery):
    if key not in _TAGS_BY_KEY or not _TAGS_BY_KEY[key].get("sample"):
        raise HTTPException(404, "ไม่มีตัวอย่างของแท็กนี้")
    if variant not in ("tagged", "plain"):
        raise HTTPException(404, "ไม่รู้จักรูปแบบตัวอย่างนี้")
    voice = _voice_or_none(q.voice)
    if not voice:
        raise HTTPException(404, "ไม่พบเสียงที่เลือก")
    other = _voice_or_none(q.other) if q.other else None
    return voice, other, q.num_step if q.num_step in (16, 24, 32) else 32


@app.post("/api/tag-samples/status")
def tag_samples_status(q: TagSampleQuery):
    voice = _voice_or_none(q.voice)
    if not voice:
        raise HTTPException(404, "ไม่พบเสียงที่เลือก")
    other = _voice_or_none(q.other) if q.other else None
    out = {}
    for key, t in _TAGS_BY_KEY.items():
        if t.get("sample"):
            out[key] = {v: _tag_sample_path(key, v, voice, other, q.num_step).is_file() for v in ("tagged", "plain")}
    return out


@app.post("/api/tag-samples/{key}/{variant}")
def tag_sample(key: str, variant: str, q: TagSampleQuery):
    voice, other, steps = _tag_sample_args(key, variant, q)
    path = _tag_sample_path(key, variant, voice, other, steps)
    if not path.is_file():
        try:
            audio = render_snippet(tag_sample_script(_TAGS_BY_KEY[key], variant, other), voice, steps)
        except EngineBusy as e:
            raise HTTPException(503, str(e))
        except Exception as e:
            log.exception("tag sample %s/%s failed", key, variant)
            raise HTTPException(400, str(e))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.wav")
        sf.write(str(tmp), audio, SAMPLE_RATE, subtype="PCM_16")
        _replace(tmp, path)
    return FileResponse(path, media_type="audio/wav")


def _mood_or_404(voice: dict, mood: str) -> dict:
    m = voice.get("moods", {}).get(mood)
    if not m:
        raise HTTPException(404, "ไม่พบอารมณ์นี้")
    return m


@app.post("/api/voices/{vid}/moods")
def add_mood(vid: str, mood: str = Form(...), ref_text: str = Form(""), file: UploadFile = File(...)):
    voice = load_voice(vid)
    mood = mood.strip().strip("[]").strip()

    if classify_tag(mood)[0] != "mood":
        raise HTTPException(400, f"ใช้ “{mood}” เป็นชื่ออารมณ์ไม่ได้ (ซ้ำกับแท็กอื่นหรือมีอักขระที่ไม่รองรับ)")
    moods = voice.setdefault("moods", {})
    old = moods.get(mood)
    sub = uuid.uuid4().hex[:8]
    d = voice_dir(vid) / "moods" / sub
    d.mkdir(parents=True)
    try:
        ref_path = _store_upload(file, d)
        text = engine.create_prompt(ref_path, ref_text.strip() or None, d / "prompt.pt", timeout=lock_timeout())
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    except EngineBusy as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(503, str(e))
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, f"สร้างเสียงไม่สำเร็จ: {e}")
    moods[mood] = {"dir": sub, "ref_file": ref_path.name, "ref_text": text, "auto_transcribed": not ref_text.strip(),
                   "ref_seconds": audio_utils.duration_of(ref_path), "created": time.time()}
    _write_json(voice_dir(vid) / "meta.json", voice)
    _invalidate_voice_index()
    if old:  # replaced: move the old clip to trash
        trash = DATA_DIR / "trash"
        trash.mkdir(exist_ok=True)
        shutil.move(str(voice_dir(vid) / "moods" / old["dir"]), str(trash / f"mood-{vid}-{old['dir']}"))
    return voice


@app.put("/api/voices/{vid}/moods/{mood}")
def update_mood(vid: str, mood: str, body: VoiceUpdate):
    voice = load_voice(vid)
    m = _mood_or_404(voice, mood)
    if body.ref_text is not None and body.ref_text.strip() != m["ref_text"]:
        d = voice_dir(vid) / "moods" / m["dir"]
        try:
            m["ref_text"] = engine.create_prompt(d / m["ref_file"], body.ref_text.strip(), d / "prompt.pt")
        except Exception as e:
            raise HTTPException(400, f"สร้างเสียงไม่สำเร็จ: {e}")
        m["auto_transcribed"] = False
        _write_json(voice_dir(vid) / "meta.json", voice)
        _invalidate_voice_index()
    return voice


@app.delete("/api/voices/{vid}/moods/{mood}")
def delete_mood(vid: str, mood: str):
    voice = load_voice(vid)
    m = _mood_or_404(voice, mood)
    trash = DATA_DIR / "trash"
    trash.mkdir(exist_ok=True)
    shutil.move(str(voice_dir(vid) / "moods" / m["dir"]), str(trash / f"mood-{vid}-{m['dir']}"))
    del voice["moods"][mood]
    _write_json(voice_dir(vid) / "meta.json", voice)
    _invalidate_voice_index()
    return voice


@app.get("/api/voices/{vid}/moods/{mood}/reference")
def mood_reference(vid: str, mood: str):
    m = _mood_or_404(load_voice(vid), mood)
    return FileResponse(voice_dir(vid) / "moods" / m["dir"] / m["ref_file"])


# ---- sound-effect library ---------------------------------------------------


def _has_stale_tags(p: dict) -> bool:
    """A sentence still holding a tag that should have split it ([long pause],
    [sad], [voice ...], a sound effect ...): the episode was split by an older
    version of the app that did not know that tag."""
    from thai_text import INLINE_KINDS, classify_parts

    for seg in p.get("segments") or []:
        for m in TAG_RE.finditer(seg.get("text", "")):
            if any(k not in INLINE_KINDS for k, _ in classify_parts(m.group(1))):
                return True
    return False


def _resplit_stale_projects() -> int:
    """Re-split such episodes once (sentences whose text stays the same keep their audio)."""
    count = 0
    with _io_lock:
        for p in _all_projects():
            if not _has_stale_tags(p):
                continue
            p["segments"] = make_segments(p["script"], p["settings"], [dict(x) for x in p["segments"]])
            save_project(p)
            count += 1
    return count


def _sfx_changed() -> None:
    """New names/aliases: re-read every script so [name] tags become (or stop being) effects."""
    set_sfx_names(sfx.names())
    with _io_lock:
        for p in _all_projects():
            if "[" not in p.get("script", ""):
                continue
            before = json.dumps(p["segments"], sort_keys=True)
            segs = make_segments(p["script"], p["settings"], [dict(x) for x in p["segments"]])
            if json.dumps(segs, sort_keys=True) != before:
                p["segments"] = segs
                save_project(p)


def _sfx_fields(name: str, aliases: str, sid: Optional[str] = None) -> tuple:
    name = sfx.norm_name(name)
    alias_list = [sfx.norm_name(a) for a in re.split(r"[,\n]", aliases or "") if sfx.norm_name(a)]
    taken = {n: i for n, i in sfx.names().items() if i != sid}
    for n in [name, *alias_list]:
        if not sfx.NAME_RE.fullmatch(n):
            raise HTTPException(400, f"ชื่อ “{n}” ใช้ไม่ได้: ใช้ตัวอักษรไทย/อังกฤษ ตัวเลข ช่องว่าง หรือ - ยาว 2–40 ตัว")
        problem = sfx_name_problem(n)
        if problem:
            raise HTTPException(400, problem)
        if n in taken:
            raise HTTPException(400, f"ชื่อ “{n}” มีเสียงประกอบอื่นใช้อยู่แล้ว")
    return name, list(dict.fromkeys(a for a in alias_list if a != name))


@app.get("/api/sfx")
def list_sfx():
    return sfx.list_all()


@app.post("/api/sfx")
def add_sfx(name: str = Form(...), aliases: str = Form(""), volume_db: float = Form(0.0),
            max_seconds: float = Form(0.0), desc: str = Form(""), file: UploadFile = File(...)):
    name, alias_list = _sfx_fields(name, aliases)
    ext = Path(file.filename or "").suffix.lower()
    if ext not in (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aiff", ".aif"):
        raise HTTPException(400, "รองรับไฟล์ WAV, MP3, FLAC, OGG, M4A, AIFF")
    data = file.file.read(max_ref_bytes() * 4 + 1)
    if len(data) > max_ref_bytes() * 4:
        raise HTTPException(413, f"ไฟล์ใหญ่เกิน {max_ref_bytes() * 4 // 1048576} MB")
    if not data:
        raise HTTPException(400, "ไฟล์เสียงว่างเปล่า")
    try:
        meta = sfx.create(data, file.filename or "sfx.wav", name, alias_list, _clamp(volume_db, -24, 12),
                          _clamp(max_seconds, 0, sfx.MAX_UPLOAD_SECONDS), SAMPLE_RATE)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        log.exception("sfx upload failed")
        raise HTTPException(400, f"อ่านไฟล์เสียงไม่ได้: {e}")
    if desc.strip():
        meta = sfx.set_desc(meta["id"], desc)
    _sfx_changed()
    return meta


class SfxUpdate(BaseModel):
    name: Optional[str] = None
    aliases: Optional[str] = None
    volume_db: Optional[float] = None
    max_seconds: Optional[float] = None
    desc: Optional[str] = None  # when to use this sound, for the Prompt Master


def _clamp(v: float, lo: float, hi: float) -> float:
    return float(min(hi, max(lo, v)))


@app.put("/api/sfx/{sid}")
def update_sfx(sid: str, body: SfxUpdate):
    try:
        meta = sfx.load(sid)
    except KeyError:
        raise HTTPException(404, "ไม่พบเสียงประกอบนี้")
    name, aliases = _sfx_fields(body.name if body.name is not None else meta["name"],
                                body.aliases if body.aliases is not None else ", ".join(meta.get("aliases", [])), sid)
    changes = {"name": name, "aliases": aliases}
    if body.volume_db is not None:
        changes["volume_db"] = _clamp(body.volume_db, -24, 12)
    if body.max_seconds is not None:
        changes["max_seconds"] = _clamp(body.max_seconds, 0, sfx.MAX_UPLOAD_SECONDS)
    if body.desc is not None:
        changes["desc"] = body.desc.strip()[:300]
    audio_same = all(changes.get(k, meta.get(k)) == meta.get(k) for k in ("volume_db", "max_seconds"))
    meta = sfx.set_fields(sid, changes) if audio_same else sfx.update(sid, changes, SAMPLE_RATE)
    _sfx_changed()
    return meta


@app.delete("/api/sfx/{sid}")
def delete_sfx(sid: str):
    try:
        sfx.remove(sid, DATA_DIR / "trash")
    except KeyError:
        raise HTTPException(404, "ไม่พบเสียงประกอบนี้")
    _sfx_changed()
    return {"ok": True}


@app.get("/api/sfx/{sid}/audio")
def sfx_audio(sid: str):
    try:
        return FileResponse(sfx.clip_path(sid), media_type="audio/wav", headers={"Cache-Control": "no-store"})
    except KeyError:
        raise HTTPException(404, "ไม่พบเสียงประกอบนี้")


@app.get("/api/presets")
def presets():
    return {
        "genres": GENRES,
        "suggested_moods": SUGGESTED_MOODS,
        "sounds": NONVERBAL_ALIASES,
        "speeds": SPEED_TAGS,
        "tags": tag_catalog.guide_payload(),
        "world_available": stretch.world_available(),
    }


# ---- prompt master -----------------------------------------------------------
# One prompt for an AI script writer: a style template + the TAG CATALOG built
# from what the app has right now (tags, voices and their mood clips, sound
# effects) + the story. Nothing in a skill has to change when the library does.


def _pm_inputs():
    voices = list_voices()
    return sorted(voices, key=lambda v: v.get("name", "")), sfx.list_all()


@app.get("/api/prompt-master/catalog")
def pm_catalog(narrator: str = ""):
    voices, fx = _pm_inputs()
    return prompt_master.catalog(voices, fx, narrator or None)


@app.get("/api/prompt-master/templates")
def pm_templates():
    return {"templates": prompt_master.list_templates(), "lengths": prompt_master.LENGTH_LABELS}


class PmTemplate(BaseModel):
    title: str = ""
    text: str


@app.post("/api/prompt-master/templates")
def pm_template_add(body: PmTemplate):
    try:
        return prompt_master.save_template(None, body.title, body.text)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.put("/api/prompt-master/templates/{tid}")
def pm_template_save(tid: str, body: PmTemplate):
    try:
        return prompt_master.save_template(tid, body.title, body.text)
    except KeyError:
        raise HTTPException(404, "ไม่พบแม่แบบนี้")
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.delete("/api/prompt-master/templates/{tid}")
def pm_template_delete(tid: str):
    """Built-in template -> back to its default. Own template -> removed."""
    try:
        return {"ok": True, "template": prompt_master.delete_template(tid)}
    except KeyError:
        raise HTTPException(404, "ไม่พบแม่แบบนี้")


class PmBuild(BaseModel):
    template_id: str = "viral"
    template_text: Optional[str] = None  # unsaved edits in the browser
    narrator: str = ""
    story: str = ""
    length: str = "medium"
    notes: str = ""


def _pm_build(body: PmBuild) -> dict:
    voices, fx = _pm_inputs()
    if body.template_text is not None and body.template_text.strip():
        text = body.template_text
    else:
        try:
            text = prompt_master.get_template(body.template_id)["text"]
        except KeyError:
            raise HTTPException(404, "ไม่พบแม่แบบนี้")
    cat = prompt_master.catalog(voices, fx, body.narrator or None)
    out = prompt_master.build(text, cat, body.story, prompt_master.narrator_text(voices, body.narrator or None),
                              body.length, body.notes)
    return {"text": out, "version": cat["version"], "chars": len(out), "counts": cat["counts"]}


@app.post("/api/prompt-master/build")
def pm_build(body: PmBuild):
    return _pm_build(body)


@app.get("/api/prompt-master.txt")
def pm_text(template: str = "viral", narrator: str = "", length: str = "medium"):
    """Plain text, for curl / n8n: the prompt with a placeholder where the story goes."""
    r = _pm_build(PmBuild(template_id=template, narrator=narrator, length=length))
    return Response(r["text"], media_type="text/plain; charset=utf-8")


class LintBody(BaseModel):
    text: str
    narrator: str = ""


@app.post("/api/script/lint")
def lint_script(body: LintBody):
    voices, fx = _pm_inputs()
    out = prompt_master.lint(body.text, voices, fx, body.narrator or None)
    out["version"] = prompt_master.catalog(voices, fx, body.narrator or None)["version"]
    return out


# ---- dictionary --------------------------------------------------------------


@app.get("/api/dictionary")
def get_dictionary():
    return {"user": user_dictionary(), "defaults": DEFAULT_DICTIONARY}


class DictBody(BaseModel):
    entries: Dict[str, str]


@app.put("/api/dictionary")
def put_dictionary(body: DictBody):
    clean = {k.strip(): v.strip() for k, v in body.entries.items() if k.strip()}
    _write_json(DICT_FILE, clean)
    _refresh_all_tts(clean)  # so edits take effect in every project
    return {"user": clean}


class DictUsageBody(BaseModel):
    entries: Dict[str, str]


@app.post("/api/dictionary/usage")
def dictionary_usage(body: DictUsageBody):
    """How many saved sentences each entry actually changes (so a misspelt key,
    e.g. เชลยศีก for เชลยศึก, shows up as 'not found in any script').
    hits = sentences where the entry changes the model text; seen = sentences
    that contain the word at all (it may sit inside a longer word and be skipped)."""
    entries = {k.strip(): v.strip() for k, v in body.entries.items() if k.strip()}
    texts = [s.get("text") or "" for p in _all_projects() for s in p.get("segments", [])]
    out: Dict[str, dict] = {}
    for word, reading in entries.items():
        seen = [t for t in texts if word in t]
        hits = 0
        if reading:
            for t in seen:
                if normalize_for_tts(t, {word: reading}) != normalize_for_tts(t, {}):
                    hits += 1
        out[word] = {"hits": hits, "seen": len(seen)}
    return {"usage": out, "sentences": len(texts)}


def _refresh_all_tts(dictionary: Dict[str, str]) -> None:
    """Re-make the model text of every saved sentence; changed ones need new audio."""
    for p in _all_projects():
        changed = False
        for s in p["segments"]:
            new = normalize_for_tts(s["text"], dictionary)
            if new != s["tts_text"]:
                s["tts_text"], changed = new, True
        if changed:
            save_project(p)


class TextBody(BaseModel):
    text: str
    target_chars: int = 150
    entries: Optional[Dict[str, str]] = None  # unsaved dictionary from the page, for trying spellings


@app.post("/api/text/normalize")
def text_normalize(body: TextBody):
    d = body.entries if body.entries is not None else user_dictionary()
    return {"text": normalize_for_tts(body.text, {k.strip(): v.strip() for k, v in d.items() if k.strip()})}


# ---- draft read-through (PyThaiTTS) and word check ---------------------------
#
# draft_tts: a tiny CPU model (makham_paradee) reads the whole episode in
# seconds so the script can be checked before the slow OmniVoice render.
# word_check: lists words outside the Thai lexicons (names, loanwords, typos)
# that are worth a listen or a dictionary entry. Both need pythaitts
# (setup_draft.command / setup_draft.bat / podcast.py setup draft); without it they answer 400 with the hint.

import draft_tts  # noqa: E402
import name_scan  # noqa: E402
import word_check  # noqa: E402
from thai_text import is_ipa_reading  # noqa: E402

DRAFT_FILE = "_draft.mp3"


def _clean_dict(d: Dict[str, str]) -> Dict[str, str]:
    return {k.strip(): v.strip() for k, v in d.items() if k.strip()}


def _draft_ready() -> None:
    ok, why = draft_tts.availability()
    if not ok:
        raise HTTPException(400, why)


@app.get("/api/draft/status")
def draft_status():
    ok, why = draft_tts.availability()
    return {"available": ok, "reason": why, "model": draft_tts.MODEL_NAME, "version": draft_tts.version(),
            "loaded": draft_tts.draft_engine.loaded()}


class DraftSpeakBody(BaseModel):
    text: str
    entries: Optional[Dict[str, str]] = None  # unsaved dictionary from the page
    speed: float = 1.0


@app.post("/api/draft/speak")
def draft_speak(body: DraftSpeakBody):
    """Read a short text with the draft voice (dictionary page)."""
    _draft_ready()
    d = body.entries if body.entries is not None else user_dictionary()
    text = normalize_for_tts(body.text[:1000], _clean_dict(d))
    t0 = time.time()
    try:
        audio = draft_tts.draft_engine.speak(text, min(1.4, max(0.6, body.speed)))
    except Exception as e:
        log.exception("draft speak failed")
        raise HTTPException(500, f"อ่านร่างไม่สำเร็จ: {e}")
    buf = io.BytesIO()
    sf.write(buf, audio, draft_tts.SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return Response(buf.getvalue(), media_type="audio/wav",
                    headers={"Cache-Control": "no-store", "X-Draft-Seconds": f"{time.time() - t0:.2f}"})


@app.post("/api/projects/{pid}/draft")
def project_draft(pid: str):
    """The whole episode read by the draft voice, with the project's pauses,
    speed, tempo, sound effects and loudness, as one MP3."""
    _draft_ready()
    p = load_project(pid)
    if not p["segments"]:
        raise HTTPException(400, "ยังไม่มีบท กด “บันทึกและแบ่งประโยค” ก่อน")
    voice = _voice_or_none(p.get("voice_id"))
    views = [segment_view(s, p, voice) for s in p["segments"]]
    settings = p["settings"]
    tempo = float(settings.get("tempo") or 1.0)
    sr = draft_tts.SAMPLE_RATE
    t0 = time.time()
    chunks, pauses = [], []
    try:
        for s in views:
            x = draft_tts.draft_engine.speak(s["tts_text"], segment_speed(s, settings))
            if len(x):
                x = audio_utils._gain_to(audio_utils.stretch(x, sr, tempo), sr, audio_utils.SEGMENT_LUFS)
            chunks.append(x.astype(np.float32))
            pauses.append(settings["pauses"].get(s["pause"], 0.5) + float(s.get("extra_pause") or 0))
    except Exception as e:
        log.exception("draft render failed")
        raise HTTPException(500, f"อ่านร่างไม่สำเร็จ: {e}")
    gen_seconds = time.time() - t0
    chunks = _add_sfx(views, chunks)
    audio = audio_utils.join_episode(chunks, pauses, sr, settings["target_lufs"])
    # where each sentence starts and ends in the file (same layout as join_episode)
    timeline, t = [], audio_utils.LEAD_SECONDS
    for n, (s, x, pause) in enumerate(zip(views, chunks, pauses), start=1):
        dur = len(x) / sr
        timeline.append({"n": n, "id": s["id"], "start": round(t, 2), "end": round(t + dur, 2)})
        t += dur + (pause if n < len(views) else 0)
    out_dir = project_dir(pid) / "exports"
    out_dir.mkdir(exist_ok=True)
    audio_utils.write_mp3(audio, sr, out_dir / DRAFT_FILE)
    seconds = len(audio) / sr
    return {"url": f"/api/projects/{pid}/exports/{DRAFT_FILE}", "seconds": round(seconds, 1),
            "gen_seconds": round(gen_seconds, 2), "count": len(views),
            "realtime_x": round(seconds / gen_seconds, 1) if gen_seconds > 0 else None,
            "model": draft_tts.MODEL_NAME, "timeline": timeline}


@app.post("/api/projects/{pid}/word-check")
def project_word_check(pid: str):
    """Unknown words (word_check, needs pythaitts) and proper names (name_scan,
    needs iapp-ai[nlp]). Either one alone is enough; with both, a name replaces
    the fragments of it that word_check found."""
    ok, why = word_check.availability()
    names_ok, names_why = name_scan.availability()
    if not ok and not names_ok:
        raise HTTPException(400, why)
    p = load_project(pid)
    d = user_dictionary()
    items = word_check.check(p["segments"], d) if ok else []
    names: List[dict] = []
    if names_ok:
        try:
            names = name_scan.scan(p["segments"], d)
        except Exception as e:  # the word check still answers without the names
            log.exception("name scan failed")
            names_ok, names_why = False, f"สแกนชื่อเฉพาะไม่สำเร็จ: {e}"
        if ok:
            for it in names:
                it.update(word_check.guess_reading(it["word"]))
    return {"items": name_scan.merge(items, names), "segments": len(p["segments"]),
            "words": {"available": ok, "reason": why},
            "names": {"available": names_ok, "reason": names_why}}


class DictAddBody(BaseModel):
    word: str
    reading: str


@app.post("/api/dictionary/add")
def dictionary_add(body: DictAddBody):
    word, reading = body.word.strip(), body.reading.strip()
    if not word or not reading:
        raise HTTPException(400, "ใส่ทั้งคำและคำอ่าน")
    with _io_lock:
        d = user_dictionary()
        d[word] = reading
        _write_json(DICT_FILE, d)
        _refresh_all_tts(d)
    return {"user": d}


def parse_dictionary_file(raw: bytes, filename: str = "") -> Dict[str, str]:
    """PyThaiTTS custom_dict formats: a JSON object, or one entry per line as
    word<TAB>reading, word,reading or word: reading (# = comment)."""
    text = raw.decode("utf-8-sig")
    stripped = text.lstrip()
    if filename.lower().endswith(".json") or stripped.startswith("{"):
        try:
            data = json.loads(text)
        except ValueError as e:
            raise HTTPException(400, f"ไฟล์ JSON อ่านไม่ได้: {e}")
        if not isinstance(data, dict):
            raise HTTPException(400, "ไฟล์ JSON ต้องเป็น {\"คำ\": \"คำอ่าน\", ...}")
        return _clean_dict({str(k): str(v) for k, v in data.items()})
    out: Dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for sep in ("\t", ",", ":"):
            if sep in line:
                k, v = line.split(sep, 1)
                if k.strip():
                    out[k.strip()] = v.strip()
                break
    return out


@app.post("/api/dictionary/import")
def dictionary_import(file: UploadFile = File(...)):
    raw = file.file.read(2_000_000 + 1)
    if len(raw) > 2_000_000:
        raise HTTPException(400, "ไฟล์ใหญ่เกิน 2 MB")
    entries = parse_dictionary_file(raw, file.filename or "")
    usable = {k: v for k, v in entries.items() if v and not is_ipa_reading(v)}
    ipa = sorted(k for k, v in entries.items() if v and is_ipa_reading(v))
    with _io_lock:
        d = user_dictionary()
        added = sum(1 for k in usable if k not in d)
        updated = sum(1 for k, v in usable.items() if k in d and d[k] != v)
        d.update(usable)
        _write_json(DICT_FILE, d)
        _refresh_all_tts(d)
    return {"user": d, "added": added, "updated": updated, "skipped_ipa": ipa}


@app.get("/api/dictionary/export")
def dictionary_export(fmt: str = "json"):
    d = user_dictionary()
    if fmt == "tsv":
        body = "# podcast_app dictionary (PyThaiTTS custom_dict TSV)\n" + "".join(f"{k}\t{v}\n" for k, v in d.items())
        return Response(body.encode("utf-8"), media_type="text/tab-separated-values; charset=utf-8",
                        headers={"Content-Disposition": "attachment; filename=dictionary.tsv"})
    return Response(json.dumps(d, ensure_ascii=False, indent=2).encode("utf-8"), media_type="application/json",
                    headers={"Content-Disposition": "attachment; filename=dictionary.json"})


# ---- projects ------------------------------------------------------------------


def _all_projects() -> List[dict]:
    out = []
    for d in PROJECTS_DIR.iterdir():
        p = _read_json(d / "project.json")
        if p:
            out.append(p)
    return out


def _series_of(p: dict) -> str:
    sid = p.get("series_id")
    return sid if sid and (SERIES_DIR / f"{sid}.json").exists() else UNASSIGNED


def _episodes(series_id: str) -> List[dict]:
    eps = [p for p in _all_projects() if _series_of(p) == series_id]
    return sorted(eps, key=lambda x: (x.get("order", x.get("created", 0)), x.get("created", 0)))


def episode_summary(p: dict) -> dict:
    v = project_view(p, with_series=False)
    out = {k: v[k] for k in ("id", "title", "voice_id", "updated", "counts", "est_total_seconds", "audio_seconds", "job")}
    total = sum(v["counts"].values())
    out["segments"] = total
    out["complete"] = total > 0 and v["counts"]["done"] == total
    out["series_id"] = _series_of(p)
    out["sections"] = len({s["section"] for s in p["segments"]})
    return out


@app.get("/api/projects")
def list_projects(series_id: Optional[str] = None):
    items = _episodes(series_id) if series_id else sorted(_all_projects(), key=lambda x: x.get("updated", 0), reverse=True)
    return [episode_summary(p) for p in items]


class ProjectCreate(BaseModel):
    title: str = ""
    voice_id: Optional[str] = None
    script: str = ""
    series_id: Optional[str] = None


def _next_order(series_id: str) -> float:
    eps = _episodes(series_id)
    return (max((e.get("order", e.get("created", 0)) for e in eps), default=0) + 1) if eps else 1


@app.post("/api/projects")
def create_project(body: ProjectCreate):
    series = load_series(body.series_id) if body.series_id and body.series_id != UNASSIGNED else None
    sid = series["id"] if series else UNASSIGNED
    settings = json.loads(json.dumps(DEFAULT_SETTINGS))
    if series and series.get("settings"):
        settings.update(json.loads(json.dumps(series["settings"])))
    number = len(_episodes(sid)) + 1
    pid = _new_id()
    project_dir(pid).mkdir(parents=True)
    p = {"id": pid, "title": body.title.strip() or f"ตอนที่ {number}",
         "voice_id": body.voice_id or (series or {}).get("voice_id"), "script": body.script,
         "settings": settings, "created": time.time(), "segments": [],
         "series_id": series["id"] if series else None, "order": _next_order(sid)}
    p["segments"] = make_segments(p["script"], p["settings"], [])
    save_project(p)
    return project_view(p)


@app.post("/api/projects/{pid}/duplicate")
def duplicate_project(pid: str):
    """Copy an episode (script, settings and the audio already made)."""
    src = load_project(pid)
    new_id = _new_id()
    shutil.copytree(project_dir(pid), project_dir(new_id), ignore=shutil.ignore_patterns("exports"))
    p = json.loads(json.dumps(src))
    p.update(id=new_id, title=f'{src["title"]} (สำเนา)', created=time.time())
    sid = _series_of(src)
    # place right after the original
    eps = _episodes(sid)
    idx = next((i for i, e in enumerate(eps) if e["id"] == pid), len(eps) - 1)
    nxt = eps[idx + 1].get("order", 0) if idx + 1 < len(eps) else src.get("order", 0) + 2
    p["order"] = (src.get("order", 0) + nxt) / 2
    save_project(p)
    return episode_summary(p)


# ---- series (เรื่อง) -------------------------------------------------------------


def load_series(series_id: str) -> dict:
    s = _read_json(SERIES_DIR / f"{_safe_id(series_id)}.json")
    if not s:
        raise HTTPException(404, "ไม่พบเรื่องนี้")
    return s


def save_series(s: dict) -> None:
    s["updated"] = time.time()
    _write_json(SERIES_DIR / f'{s["id"]}.json', s)


def series_summary(s: dict) -> dict:
    eps = [episode_summary(p) for p in _episodes(s["id"])]
    return {**s, "episodes": len(eps), "complete": sum(1 for e in eps if e["complete"]),
            "est_total_seconds": round(sum(e["est_total_seconds"] for e in eps), 1),
            "audio_seconds": round(sum(e["audio_seconds"] for e in eps), 1),
            "running": any(e["job"] and e["job"]["state"] in ("queued", "running") for e in eps),
            "last_updated": max([s.get("updated", 0)] + [e["updated"] for e in eps])}


def _unassigned_series() -> dict:
    return {"id": UNASSIGNED, "title": "ยังไม่จัดเรื่อง", "description": "ตอนที่ยังไม่ได้อยู่ในเรื่องใด",
            "voice_id": None, "settings": None, "virtual": True, "created": 0, "updated": 0}


@app.get("/api/series")
def list_series():
    items = [series_summary(_read_json(f)) for f in SERIES_DIR.glob("*.json")]
    items.sort(key=lambda x: x["last_updated"], reverse=True)
    if _episodes(UNASSIGNED):
        items.append(series_summary(_unassigned_series()))
    return items


class SeriesBody(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    voice_id: Optional[str] = None
    settings: Optional[dict] = None


def _clean_series_settings(raw: dict) -> dict:
    s = json.loads(json.dumps(DEFAULT_SETTINGS))
    for key in ("speed", "tempo", "num_step", "target_chars", "target_lufs"):
        if key in raw:
            s[key] = type(DEFAULT_SETTINGS[key])(raw[key])
    for key in ("genre", "default_mood"):
        if key in raw:
            s[key] = str(raw[key] or "")
    if raw.get("stretch_method") in stretch.METHODS:
        s["stretch_method"] = raw["stretch_method"]
    if raw.get("verify") in VERIFY_MODES:
        s["verify"] = raw["verify"]
    if isinstance(raw.get("pauses"), dict):
        s["pauses"].update({k: float(v) for k, v in raw["pauses"].items() if k in s["pauses"]})
    return s


@app.post("/api/series")
def create_series(body: SeriesBody):
    s = {"id": _new_id(), "title": (body.title or "").strip() or "เรื่องใหม่", "description": (body.description or "").strip(),
         "voice_id": body.voice_id or None, "settings": _clean_series_settings(body.settings or {}), "created": time.time()}
    save_series(s)
    return series_summary(s)


@app.get("/api/series/{sid}")
def get_series(sid: str):
    s = _unassigned_series() if sid == UNASSIGNED else load_series(sid)
    out = series_summary(s)
    out["episode_list"] = [episode_summary(p) for p in _episodes(sid)]
    return out


@app.put("/api/series/{sid}")
def update_series(sid: str, body: SeriesBody):
    s = load_series(sid)
    if body.title is not None:
        s["title"] = body.title.strip() or s["title"]
    if body.description is not None:
        s["description"] = body.description.strip()
    if body.voice_id is not None:
        if body.voice_id:
            load_voice(body.voice_id)
        s["voice_id"] = body.voice_id or None
    if body.settings is not None:
        s["settings"] = _clean_series_settings({**(s.get("settings") or {}), **body.settings})
    save_series(s)
    return get_series(sid)


@app.delete("/api/series/{sid}")
def delete_series(sid: str):
    """Delete a story. Its episodes are kept and moved to 'ยังไม่จัดเรื่อง'."""
    s = load_series(sid)
    moved = 0
    for p in _episodes(sid):
        p["series_id"] = None
        p["order"] = _next_order(UNASSIGNED)
        save_project(p)
        moved += 1
    trash = DATA_DIR / "trash"
    trash.mkdir(exist_ok=True)
    shutil.move(str(SERIES_DIR / f'{s["id"]}.json'), str(trash / f'series-{s["id"]}.json'))
    return {"ok": True, "moved": moved}


class ReorderBody(BaseModel):
    ids: List[str]


@app.post("/api/series/{sid}/reorder")
def reorder_series(sid: str, body: ReorderBody):
    current = {p["id"]: p for p in _episodes(sid)}
    ordered = [i for i in body.ids if i in current] + [i for i in current if i not in body.ids]
    with _io_lock:
        for n, pid in enumerate(ordered, start=1):
            p = load_project(pid)
            if p.get("order") != n:
                p["order"] = n
                save_project(p)
    return get_series(sid)


@app.post("/api/series/{sid}/export-zip")
def export_series_zip(sid: str):
    import zipfile

    s = _unassigned_series() if sid == UNASSIGNED else load_series(sid)
    eps = _episodes(sid)
    included, skipped = [], []
    for n, p in enumerate(eps, start=1):
        try:
            path = _export_project(p, "mp3", reuse=True)
            included.append((n, p, path))
        except HTTPException as e:
            skipped.append({"number": n, "title": p["title"], "reason": e.detail})
    if not included:
        raise HTTPException(400, "ยังไม่มีตอนที่สร้างเสียงครบ จึงยังรวมเป็น zip ไม่ได้")
    out_dir = DATA_DIR / "series_exports" / sid
    out_dir.mkdir(parents=True, exist_ok=True)
    name = _safe_name(s["title"]) + ".zip"
    out = out_dir / name
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        width = max(2, len(str(len(eps))))
        for n, p, path in included:
            z.write(path, f"{str(n).zfill(width)} - {_safe_name(p['title'])}.mp3")
            z.writestr(f"{str(n).zfill(width)} - {_safe_name(p['title'])}.txt", p["script"])
    return {"file": name, "size": out.stat().st_size, "included": len(included), "skipped": skipped,
            "url": f"/api/series/{sid}/exports/{name}"}


@app.get("/api/series/{sid}/exports/{name}")
def download_series_export(sid: str, name: str):
    path = DATA_DIR / "series_exports" / _safe_id(sid) / Path(name).name
    if not path.exists():
        raise HTTPException(404, "ไม่พบไฟล์")
    return FileResponse(path, filename=path.name)


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    return project_view(load_project(pid))


class ProjectUpdate(BaseModel):
    title: Optional[str] = None
    voice_id: Optional[str] = None
    script: Optional[str] = None
    settings: Optional[dict] = None
    series_id: Optional[str] = None


@app.put("/api/projects/{pid}")
def update_project(pid: str, body: ProjectUpdate):
    with _io_lock:
        p = load_project(pid)
        if body.title is not None:
            p["title"] = body.title.strip() or p["title"]
        if body.voice_id is not None:
            load_voice(body.voice_id)
            p["voice_id"] = body.voice_id
        if body.series_id is not None and body.series_id != _series_of(p):
            target = UNASSIGNED if body.series_id in ("", UNASSIGNED) else load_series(body.series_id)["id"]
            p["series_id"] = None if target == UNASSIGNED else target
            p["order"] = _next_order(target)
        resplit = False
        if body.settings:
            s = p["settings"]
            for key in ("speed", "tempo", "num_step", "target_chars", "target_lufs"):
                if key in body.settings:
                    s[key] = type(DEFAULT_SETTINGS[key])(body.settings[key])
            for key in ("genre", "default_mood"):
                if key in body.settings:
                    s[key] = str(body.settings[key] or "")
            if "verify" in body.settings:
                if body.settings["verify"] not in VERIFY_MODES:
                    raise HTTPException(400, "โหมดตรวจเสียงต้องเป็น " + ", ".join(VERIFY_MODES))
                s["verify"] = body.settings["verify"]
            if "stretch_method" in body.settings:
                if body.settings["stretch_method"] not in stretch.METHODS:
                    raise HTTPException(400, "วิธีลากเสียงต้องเป็น psola หรือ world")
                s["stretch_method"] = body.settings["stretch_method"]
            if "pauses" in body.settings:
                s["pauses"].update({k: float(v) for k, v in body.settings["pauses"].items()})
            s["speed"] = min(1.4, max(0.6, s["speed"]))
            s["tempo"] = min(1.0, max(0.6, s.get("tempo", 1.0)))
            resplit = "target_chars" in body.settings
        if body.script is not None:  # "บันทึกและแบ่งประโยค" always re-splits (sentences that stay the same keep their audio)
            p["script"], resplit = body.script, True
        if resplit:
            p["segments"] = make_segments(p["script"], p["settings"], p["segments"])
        save_project(p)
    return project_view(p)


@app.delete("/api/projects/{pid}")
def delete_project(pid: str):
    load_project(pid)
    jobs.cancel(pid)
    trash = DATA_DIR / "trash"
    trash.mkdir(exist_ok=True)
    shutil.move(str(project_dir(pid)), str(trash / f"project-{pid}-{int(time.time())}"))
    return {"ok": True}


class SegmentUpdate(BaseModel):
    text: Optional[str] = None
    pause: Optional[str] = None
    mood: Optional[str] = None  # "__script__" = follow the script tags, "" = project default
    voice: Optional[str] = None  # "__script__" = follow [เสียง ...] tags, "" = episode voice, else a voice id


@app.patch("/api/projects/{pid}/segments/{sid}")
def update_segment(pid: str, sid: str, body: SegmentUpdate):
    with _io_lock:
        p = load_project(pid)
        seg = next((s for s in p["segments"] if s["id"] == sid), None)
        if not seg:
            raise HTTPException(404, "ไม่พบประโยค")
        if body.text is not None and body.text.strip() and body.text.strip() != seg["text"]:
            old = seg["text"]
            seg["text"] = body.text.strip()
            seg["tts_text"] = normalize_for_tts(seg["text"], user_dictionary())
            seg["status"] = "pending"
            # keep the script in sync with the edited sentence
            if old in p["script"]:
                p["script"] = p["script"].replace(old, seg["text"], 1)
        if body.pause in ("clause", "sentence", "paragraph", "section"):
            seg["pause"] = body.pause
        if body.mood is not None:
            seg["mood_override"] = None if body.mood == "__script__" else body.mood.strip()
        if body.voice is not None:
            v = body.voice.strip()
            if v and v != "__script__":
                load_voice(v)  # 404 if it does not exist
            seg["voice_override"] = None if v == "__script__" else v
        save_project(p)
    return segment_view(seg, p, _voice_or_none(p.get("voice_id")))


class GenerateBody(BaseModel):
    mode: str = "missing"  # missing | all | ids
    ids: List[str] = []


@app.post("/api/projects/{pid}/generate")
def generate(pid: str, body: GenerateBody):
    p = load_project(pid)
    if not p.get("voice_id"):
        raise HTTPException(400, "ยังไม่ได้เลือกเสียง")
    voice = load_voice(p["voice_id"])
    views = [segment_view(s, p, voice) for s in p["segments"]]
    if body.mode == "all":
        ids = [s["id"] for s in views]
    elif body.mode == "ids":
        ids = [s["id"] for s in views if s["id"] in set(body.ids)]
    else:
        ids = [s["id"] for s in views if s["state"] != "done"]
    if not ids:
        return {"job": None, "message": "ทุกประโยคสร้างเสร็จแล้ว"}
    return {"job": jobs.submit(pid, ids)}


class IdsBody(BaseModel):
    mode: str = "ids"  # ids | unchecked | flagged | risky | all
    ids: List[str] = []


def _pick_done(p: dict, body: IdsBody) -> List[str]:
    voice = _voice_or_none(p.get("voice_id"))
    views = [segment_view(s, p, voice) for s in p["segments"]]
    done = [v for v in views if v["state"] == "done"]
    if body.mode == "all":
        return [v["id"] for v in done]
    if body.mode == "unchecked":
        return [v["id"] for v in done if not v.get("check")]
    if body.mode == "flagged":
        return [v["id"] for v in done if (v.get("check") or {}).get("verdict") in ("warn", "bad")
                and not (v.get("check") or {}).get("approved")]
    if body.mode == "risky":  # risky words not confirmed yet, not heard by Whisper yet
        return [v["id"] for v in done if not v.get("check") and _open_risks(v, p["id"])]
    want = set(body.ids)
    return [v["id"] for v in done if v["id"] in want]


ACCEPT_FILE = DATA_DIR / "verify_accepted.json"  # [[expected, heard], ...] confirmed as Whisper's mistake


def _load_accepted() -> None:
    verify.set_accepted([tuple(x) for x in (_read_json(ACCEPT_FILE, []) or []) if len(x) == 2])


def _rejudge_all() -> int:
    """Re-score saved checks with the current rules and learned word pairs (no ASR)."""
    changed_projects = 0
    with _io_lock:
        for p in _all_projects():
            changed = False
            for seg in p["segments"]:
                chk = seg.get("check")
                if chk and chk.get("heard") is not None and chk.get("verdict") not in ("error",):
                    new = verify.rejudge(chk, seg["tts_text"])
                    if new != chk:
                        seg["check"], changed = new, True
                for t in seg.get("takes") or []:
                    if t.get("heard") is not None:
                        nt = verify.judge(seg["tts_text"], t["heard"])
                        for k in ("verdict", "cer", "ratio", "note", "heard_words", "ref_words", "issues"):
                            if t.get(k) != nt.get(k):
                                t[k], changed = nt.get(k), True
            if changed:
                save_project(p)
                changed_projects += 1
    return changed_projects


def _backfill_quick() -> int:
    """Quick-check measurements for finished sentences that have none (a few ms each)."""
    n = 0
    try:
        for p in _all_projects():
            todo = {}
            seg_dir = project_dir(p["id"]) / "segments"
            for seg in p["segments"]:
                path = seg_dir / f'{seg["id"]}.wav'
                if seg.get("status") != "done" or _quick_rec(seg) or not path.exists():
                    continue
                x, sr = sf.read(str(path), dtype="float32")
                x = np.asarray(x).reshape(-1) if np.ndim(x) == 1 else np.asarray(x).mean(1)
                q = quick_check.analyze(x, sr, seg["tts_text"])
                todo[seg["id"]] = (seg.get("audio_key"), dict(q, audio_key=seg.get("audio_key")))
            if not todo:
                continue
            with _io_lock:  # re-read: keep edits made meanwhile
                p = load_project(p["id"])
                for seg in p["segments"]:
                    key, q = todo.get(seg["id"], (None, None))
                    if q and seg.get("audio_key") == key and not _quick_rec(seg):
                        seg["quick"] = q
                        n += 1
                _write_json(project_dir(p["id"]) / "project.json", p)  # not an edit: keep "updated"
    except Exception:
        log.exception("quick-check backfill failed")
    if n:
        log.info("quick check: measured %d older sentence(s)", n)
    return n


class ApproveBody(BaseModel):
    approved: bool = True
    learn: bool = True  # remember the misheard word pairs so later checks ignore them


def _approve(seg: dict, approved: bool, learn: bool) -> List[list]:
    chk = seg.get("check")
    if not chk or chk.get("audio_key") != seg.get("audio_key"):
        raise HTTPException(400, "ประโยคนี้ยังไม่มีผลตรวจของเสียงปัจจุบัน")
    chk["approved"] = bool(approved)
    if not approved or not learn:
        return []
    return [[i["expected"], i["heard"]] for i in chk.get("issues") or []
            if i.get("significant") and i.get("type") == "changed" and i["expected"] and i["heard"]]


def _remember_pairs(pairs: List[list]) -> int:
    if not pairs:
        return 0
    with _io_lock:
        have = [list(x) for x in (_read_json(ACCEPT_FILE, []) or [])]
        new = [x for x in pairs if x not in have]
        if new:
            _write_json(ACCEPT_FILE, have + new)
    _load_accepted()
    return len(new)


@app.post("/api/projects/{pid}/segments/{sid}/approve")
def approve_segment(pid: str, sid: str, body: ApproveBody):
    """The user listened: the audio is right (Whisper misheard) — or undo that."""
    with _io_lock:
        p = load_project(pid)
        seg = _seg_or_404(p, sid)
        pairs = _approve(seg, body.approved, body.learn)
        save_project(p)
    learned = _remember_pairs(pairs)
    if learned:
        _rejudge_all()  # the same mishearing elsewhere stops being flagged
        p = load_project(pid)
        seg = _seg_or_404(p, sid)
    out = segment_view(seg, p, _voice_or_none(p.get("voice_id")))
    out["learned"] = learned
    return out


class ApproveManyBody(BaseModel):
    verdict: str = "warn"  # approve every sentence with this verdict
    learn: bool = True


@app.post("/api/projects/{pid}/approve")
def approve_many(pid: str, body: ApproveManyBody):
    if body.verdict not in ("warn", "bad"):
        raise HTTPException(400, "เลือกได้เฉพาะ warn หรือ bad")
    pairs, n = [], 0
    with _io_lock:
        p = load_project(pid)
        voice = _voice_or_none(p.get("voice_id"))
        for seg in p["segments"]:
            v = segment_view(seg, p, voice)
            c = v.get("check")
            if c and c.get("verdict") == body.verdict and not c.get("approved"):
                pairs += _approve(seg, True, body.learn)
                n += 1
        save_project(p)
    learned = _remember_pairs(pairs)
    if learned:
        _rejudge_all()
    return {"approved": n, "learned": learned, "project": project_view(load_project(pid))}


@app.get("/api/verify/accepted")
def accepted_pairs():
    return {"pairs": _read_json(ACCEPT_FILE, []) or []}


class PairsBody(BaseModel):
    pairs: List[List[str]]


@app.put("/api/verify/accepted")
def put_accepted(body: PairsBody):
    clean = [[a.strip(), b.strip()] for a, b in (x[:2] for x in body.pairs if len(x) >= 2) if a.strip() and b.strip()]
    _write_json(ACCEPT_FILE, clean)
    _load_accepted()
    _rejudge_all()
    return {"pairs": clean}


@app.get("/api/verify/status")
def verify_status():
    return verifier.status()


@app.post("/api/projects/{pid}/verify")
def verify_project(pid: str, body: IdsBody):
    """Listen back to sentences that already have audio (no new audio is made)."""
    p = load_project(pid)
    ids = _pick_done(p, body)
    if not ids:
        return {"job": None, "message": "ไม่มีประโยคที่ต้องตรวจ (ต้องสร้างเสียงก่อน)"}
    return {"job": jobs.submit(pid, ids, kind="verify")}


# ---- risk-word review (ข้อ 5, 6) -----------------------------------------------
#   After rendering, the words most likely to be misread are listed with a
#   short clip of each place they are spoken, so the user listens to words,
#   not whole sentences. ✓ is remembered per episode (and the word stops being
#   listed after CONFIRM_EPISODES episodes); ✗ marks it as a known trouble word
#   and can save a reading to the dictionary at once.


@app.get("/api/projects/{pid}/risk-review")
def risk_review(pid: str):
    p = load_project(pid)
    voice = _voice_or_none(p.get("voice_id"))
    ref = episode_rate(p)
    items: Dict[str, dict] = {}
    for n, seg in enumerate(p["segments"], start=1):
        v = segment_view(seg, p, voice, ref)
        if v["state"] != "done":
            continue
        chk = seg.get("check") if (seg.get("check") or {}).get("audio_key") == seg.get("audio_key") else None
        for r in v["risks"]:
            it = items.setdefault(r["word"], {"word": r["word"], "reason": r["reason"],
                                              "reason_label": risk_words.REASON_LABEL.get(r["reason"], ""),
                                              "ok_here": risk_words.ok_here(r["word"], pid),
                                              "places": []})
            at = verify.locate(r["word"], seg["tts_text"], seg["text"], chk, _quick_rec(seg),
                               float(seg.get("duration") or 0))
            if at and len(it["places"]) < 6:
                it["places"].append({"id": seg["id"], "n": n, **at})
    out = [it for it in items.values() if it["places"]]
    out.sort(key=lambda it: (it["ok_here"], it["places"][0]["n"]))
    store = risk_words.store()
    for it in out:
        it["dictionary"] = user_dictionary().get(it["word"])
        it["ok_episodes"] = len((store.get(it["word"]) or {}).get("ok") or [])
    return {"items": out, "confirm_episodes": risk_words.CONFIRM_EPISODES}


class RiskMarkBody(BaseModel):
    word: str
    ok: bool
    reading: Optional[str] = None  # with ok=False: save this reading to the dictionary


@app.post("/api/projects/{pid}/risk-review")
def risk_mark(pid: str, body: RiskMarkBody):
    p = load_project(pid)
    word = body.word.strip()
    if not word:
        raise HTTPException(400, "ไม่มีคำ")
    rec = risk_words.mark(word, pid, body.ok)
    affected: List[str] = []
    if not body.ok:
        reading = (body.reading or "").strip()
        if reading:
            if is_ipa_reading(reading):
                raise HTTPException(400, "คำอ่านต้องเขียนเป็นตัวไทย ไม่ใช่ IPA")
            with _io_lock:
                d = user_dictionary()
                d[word] = reading
                _write_json(DICT_FILE, d)
                _refresh_all_tts(d)
            p = load_project(pid)
        affected = [s["id"] for s in p["segments"] if word in s["text"] or word in s["tts_text"]]
    return {"word": word, "record": rec, "affected": affected,
            "project": project_view(load_project(pid))}


@app.get("/api/projects/{pid}/segments/{sid}/clip")
def segment_clip(pid: str, sid: str, start: float = 0.0, end: float = 0.0):
    """A short piece of a sentence (one word) for the risk-word review."""
    p = load_project(pid)
    _seg_or_404(p, sid)
    path = project_dir(pid) / "segments" / f"{_safe_id(sid)}.wav"
    if not path.exists():
        raise HTTPException(404, "ยังไม่มีเสียง")
    x, sr = sf.read(str(path), dtype="float32")
    x = np.asarray(x).reshape(-1) if np.ndim(x) == 1 else np.asarray(x).mean(1)
    a = max(0, int(max(0.0, start) * sr))
    b = min(len(x), int(end * sr))
    if end <= start or b - a < int(0.05 * sr):
        raise HTTPException(400, "ช่วงเวลาไม่ถูกต้อง")
    piece = x[a:b].copy()
    fade = min(len(piece) // 4, int(0.03 * sr))
    if fade:
        piece[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        piece[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    piece = audio_utils.stretch(piece, sr, float(p["settings"].get("tempo") or 1.0))
    buf = io.BytesIO()
    sf.write(buf, piece, sr, format="WAV", subtype="PCM_16")
    return Response(buf.getvalue(), media_type="audio/wav", headers={"Cache-Control": "no-store"})


@app.post("/api/projects/{pid}/retake")
def retake(pid: str, body: IdsBody):
    """Make extra takes of finished sentences and keep the one Whisper hears best."""
    p = load_project(pid)
    if not p.get("voice_id"):
        raise HTTPException(400, "ยังไม่ได้เลือกเสียง")
    ids = _pick_done(p, body)
    if not ids:
        return {"job": None, "message": "ไม่มีประโยคที่เลือก"}
    return {"job": jobs.submit(pid, ids, kind="retake")}


def _seg_or_404(p: dict, sid: str) -> dict:
    seg = next((s for s in p["segments"] if s["id"] == sid), None)
    if not seg:
        raise HTTPException(404, "ไม่พบประโยค")
    return seg


@app.get("/api/projects/{pid}/segments/{sid}/takes/{n}/audio")
def take_audio(pid: str, sid: str, n: int):
    p = load_project(pid)
    _seg_or_404(p, sid)
    path = take_path(project_dir(pid) / "segments", _safe_id(sid), n)
    if not path.exists():
        raise HTTPException(404, "ไม่พบเสียงรอบนี้")
    speech = audio_utils.stretched_copy(path, float(p["settings"].get("tempo") or 1.0))
    return FileResponse(speech, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@app.post("/api/projects/{pid}/segments/{sid}/takes/{n}/use")
def use_take(pid: str, sid: str, n: int):
    """Use another take of the sentence (the user's own choice beats the score)."""
    with _io_lock:
        p = load_project(pid)
        seg = _seg_or_404(p, sid)
        seg_dir = project_dir(pid) / "segments"
        src = take_path(seg_dir, _safe_id(sid), n)
        info = next((t for t in seg.get("takes") or [] if int(t.get("n", -1)) == int(n)), None)
        if not src.exists() or info is None:
            raise HTTPException(404, "ไม่พบเสียงรอบนี้")
        shutil.copyfile(src, seg_dir / f"{_safe_id(sid)}.wav")
        seg["take"] = int(n)
        seg["duration"] = info.get("duration", seg.get("duration"))
        keep = {k: v for k, v in info.items() if k not in ("n", "duration")}
        seg["check"] = dict(keep, audio_key=seg.get("audio_key"), take=int(n), chosen_by_user=True)
        save_project(p)
    return segment_view(seg, p, _voice_or_none(p.get("voice_id")))


@app.post("/api/projects/{pid}/cancel")
def cancel(pid: str):
    jobs.cancel(pid)
    return {"ok": True}


@app.get("/api/projects/{pid}/segments/{sid}/audio")
def segment_audio(pid: str, sid: str):
    path = project_dir(pid) / "segments" / f"{_safe_id(sid)}.wav"
    if not path.exists():
        raise HTTPException(404, "ยังไม่มีเสียง")
    p = load_project(pid)
    tempo = float(p["settings"].get("tempo") or 1.0)
    speech = audio_utils.stretched_copy(path, tempo)
    seg = next((s for s in p["segments"] if s["id"] == sid), {})
    before, after = seg.get("sfx_before") or [], seg.get("sfx_after") or []
    if before or after:  # sound effects around the sentence
        speech = _with_sfx_file(speech, before, after)
    return FileResponse(speech, media_type="audio/wav", headers={"Cache-Control": "no-store"})


def _with_sfx_file(speech_path: Path, before: List[str], after: List[str]) -> Path:
    stamps = [str(speech_path.stat().st_mtime_ns)]
    for i in before + after:
        try:
            stamps.append(f"{i}:{sfx.clip_path(i).stat().st_mtime_ns}")
        except (KeyError, OSError):
            stamps.append(f"{i}:gone")
    key = hashlib.sha1("|".join([speech_path.name, *before, "/", *after, *stamps]).encode()).hexdigest()[:12]
    out = speech_path.parent / "_sfx" / f"{speech_path.stem}_{key}.wav"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        x, sr = sfx.read_any(speech_path)
        if sr != SAMPLE_RATE:
            x = audio_utils.resample(x, sr, SAMPLE_RATE)
        x = audio_utils._gain_to(x, SAMPLE_RATE, audio_utils.SEGMENT_LUFS)
        sf.write(str(out), sfx.compose(x, before, after, SAMPLE_RATE), SAMPLE_RATE, subtype="PCM_16")
    return out


class ExportBody(BaseModel):
    format: str = "mp3"
    mode: str = "single"  # single = one file | split = one file per sentence in a .zip


def _safe_name(title: str) -> str:
    # Windows: no \\ / : * ? " < > | or control characters, and no trailing dot or space
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", title).strip().rstrip(". ")
    return name or "podcast"


@app.post("/api/projects/{pid}/export")
def export(pid: str, body: ExportBody):
    p = load_project(pid)
    fmt = "wav" if body.format == "wav" else "mp3"
    if body.mode == "split":
        out, count = _export_split(p, fmt)
        return {"file": out.name, "size": out.stat().st_size, "count": count, "zip": True,
                "url": f"/api/projects/{pid}/exports/{out.name}"}
    out = _export_project(p, fmt)
    seconds = (_read_json(out.parent / "last_export.json", {}) or {}).get("seconds", 0)
    return {"file": out.name, "seconds": seconds, "size": out.stat().st_size,
            "url": f"/api/projects/{pid}/exports/{out.name}"}


def _export_parts(p: dict):
    pid = p["id"]
    voice = _voice_or_none(p.get("voice_id"))
    views = [segment_view(s, p, voice) for s in p["segments"]]
    missing = [i + 1 for i, s in enumerate(views) if s["state"] != "done"]
    if not views:
        raise HTTPException(400, "ยังไม่มีบท")
    if missing:
        preview = ", ".join(map(str, missing[:10])) + (" …" if len(missing) > 10 else "")
        raise HTTPException(400, f"ยังมี {len(missing)} ประโยคที่ยังไม่ได้สร้างเสียงหรือต้องสร้างใหม่ (ลำดับ {preview})")
    pauses = p["settings"]["pauses"]
    seg_dir = project_dir(pid) / "segments"
    parts = [(seg_dir / f'{s["id"]}.wav', pauses.get(s["pause"], 0.5) + float(s.get("extra_pause") or 0)) for s in views]
    return views, parts


def _add_sfx(views: List[dict], chunks: List[np.ndarray]) -> List[np.ndarray]:
    """Put each sentence's sound effects before/after its speech."""
    return [sfx.compose(x, v.get("sfx_before") or [], v.get("sfx_after") or [], SAMPLE_RATE)
            if (v.get("sfx_before") or v.get("sfx_after")) else x for v, x in zip(views, chunks)]


def _export_split(p: dict, fmt: str):
    """Every sentence as its own file (same loudness and speed as the full
    episode), plus a list of the texts and a timeline for editing elsewhere."""
    import csv
    import io
    import zipfile

    views, parts = _export_parts(p)
    sr = SAMPLE_RATE
    chunks = audio_utils.prepare_segments([path for path, _ in parts], sr, float(p["settings"].get("tempo") or 1.0))
    chunks = _add_sfx(views, chunks)
    pauses = [pause for _, pause in parts]
    gain = audio_utils.episode_gain(chunks, pauses, sr, p["settings"]["target_lufs"])
    out_dir = project_dir(p["id"]) / "exports"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{_safe_name(p['title'])} - แยกประโยค ({fmt.upper()}).zip"
    width = max(3, len(str(len(views))))
    rows, labels = [], []
    t = audio_utils.LEAD_SECONDS  # positions match the single-file export
    tmp = out_dir / f".part.{fmt}"
    last = len(views)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED if fmt == "wav" else zipfile.ZIP_STORED) as z:
        for n, (seg, x, pause) in enumerate(zip(views, chunks, pauses), start=1):
            slug = re.sub(r"\[[^\]]*\]", "", seg["text"])
            slug = _safe_name(re.sub(r"\s+", " ", slug).strip()[:28]).replace(".", "")
            name = f"{str(n).zfill(width)} {slug}.{fmt}"
            if fmt == "mp3":
                audio_utils.write_mp3(x * gain, sr, tmp)
            else:
                audio_utils.write_wav(x * gain, sr, tmp)
            z.write(tmp, name)
            dur = round(len(x) / sr, 3)
            gap = pause if n < last else 0
            title = seg.get("section_title") or f"ช่วงที่ {seg['section'] + 1}"
            rows.append([n, name, title, seg["text"], seg["tts_text"], seg.get("mood_used") or "", seg.get("voice_used") or "", dur,
                         round(gap, 2), round(t, 3)])
            labels.append(f"{t:.3f}\t{t + dur:.3f}\t{n} {seg['text']}")
            t += dur + gap
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["ลำดับ", "ไฟล์", "หัวข้อ", "ข้อความ", "ข้อความที่โมเดลอ่าน", "อารมณ์", "เสียงตัวละคร", "ความยาว (วินาที)",
                    "หยุดหลังประโยค (วินาที)", "เริ่มที่วินาที (ในไฟล์รวม)"])
        w.writerows(rows)
        z.writestr("รายการประโยค.csv", "﻿" + buf.getvalue())  # BOM so Excel shows Thai
        z.writestr("timeline (Audacity labels).txt", "\n".join(labels) + "\n")
        z.writestr("อ่านก่อน.txt", (
            f"{p['title']}\n\n"
            f"ไฟล์เสียงทีละประโยค {last} ไฟล์ เรียงตามเลขที่ขึ้นต้นชื่อไฟล์\n"
            "ความดังและความเร็วเท่ากับไฟล์รวม แต่ไม่มีช่วงเงียบระหว่างประโยค\n"
            "ระยะหยุดหลังแต่ละประโยค ดูได้ใน รายการประโยค.csv\n\n"
            "timeline (Audacity labels).txt = ตำแหน่งเริ่มและจบของแต่ละประโยคในไฟล์รวม\n"
            "ใน Audacity: เปิดไฟล์รวม แล้วเลือก File > Import > Labels… แล้วเลือกไฟล์นี้\n"))
    tmp.unlink(missing_ok=True)
    return out, last


def _export_project(p: dict, fmt: str, reuse: bool = False) -> Path:
    pid = p["id"]
    views, parts = _export_parts(p)
    out_dir = project_dir(pid) / "exports"
    out_dir.mkdir(exist_ok=True)
    safe_title = _safe_name(p["title"])
    out = out_dir / f"{safe_title}.{fmt}"
    if reuse and out.exists():  # nothing changed since the last export?
        clips = [sfx.clip_path(i) for v in views for i in (v.get("sfx_before") or []) + (v.get("sfx_after") or [])
                 if sfx.seconds(i)]
        newest = max([(project_dir(pid) / "project.json").stat().st_mtime] + [path.stat().st_mtime for path, _ in parts]
                     + [c.stat().st_mtime for c in clips if c.exists()])
        if out.stat().st_mtime >= newest:
            return out
    chunks = audio_utils.prepare_segments([path for path, _ in parts], SAMPLE_RATE, float(p["settings"].get("tempo") or 1.0))
    audio = audio_utils.join_episode(_add_sfx(views, chunks), [pause for _, pause in parts], SAMPLE_RATE,
                                     p["settings"]["target_lufs"])
    if fmt == "mp3":
        audio_utils.write_mp3(audio, SAMPLE_RATE, out)
    else:
        audio_utils.write_wav(audio, SAMPLE_RATE, out)
    (out_dir / f"{safe_title}.txt").write_text(p["script"], encoding="utf-8")
    _write_json(out_dir / "last_export.json", {"seconds": round(len(audio) / SAMPLE_RATE, 1)})
    return out


@app.get("/api/projects/{pid}/exports/{name}")
def download_export(pid: str, name: str):
    path = project_dir(pid) / "exports" / Path(name).name
    if not path.exists():
        raise HTTPException(404, "ไม่พบไฟล์")
    return FileResponse(path, filename=path.name)


# ---- frontend -------------------------------------------------------------------

STATIC = APP_DIR / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    # version stamp so the browser never mixes an old app.js with a new page
    v = int(max((STATIC / f).stat().st_mtime for f in ("app.js", "style.css", "index.html")))
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    return html.replace("/static/app.js", f"/static/app.js?v={v}").replace("/static/style.css", f"/static/style.css?v={v}")


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "7860"))
    problem = check_bind(host, auth_token())
    if problem:
        print("\n  " + problem + "\n")
        sys.exit(2)
    if auth_token():
        print("  ใช้รหัสแล้ว: เครื่องอื่นเปิด http://<ที่อยู่เครื่องนี้>:%d/?token=<รหัส> หนึ่งครั้ง" % port)
    print(f"\n  เปิดเบราว์เซอร์ที่  http://localhost:{port}\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")
