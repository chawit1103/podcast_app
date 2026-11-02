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

import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))

import audio_utils  # noqa: E402
from engine import SAMPLE_RATE, EngineBusy, engine, lock_timeout, max_ref_bytes  # noqa: E402
from thai_text import (  # noqa: E402
    DEFAULT_DICTIONARY,
    NONVERBAL_ALIASES,
    SPEED_TAGS,
    SUGGESTED_MOODS,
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
    tmp.replace(path)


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
    if wanted and wanted in moods:
        return VOICES_DIR / voice["id"] / "moods" / moods[wanted]["dir"] / "prompt.pt", wanted, None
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
    raw = f'{seg["tts_text"]}|{vid}|{mood}|{stamp}|{segment_speed(seg, s)}|{s["num_step"]}'
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _legacy_key(seg: dict, p: dict, voice: Optional[dict]) -> Optional[str]:
    """Audio made by the first app version (no moods) stays valid if nothing changed."""
    _, mood, _ = resolve_prompt(voice, seg, p["settings"])
    if mood or seg.get("voice") or seg.get("voice_override") or float(seg.get("speed") or 1.0) != 1.0:
        return None
    s = p["settings"]
    raw = f'{seg["tts_text"]}|{p.get("voice_id")}|{s["speed"]}|{s["num_step"]}'
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def segment_view(seg: dict, p: dict, voice: Optional[dict] = None) -> dict:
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
    has_audio = bool(seg.get("audio_key")) and (project_dir(p["id"]) / "segments" / f'{seg["id"]}.wav').exists()
    if seg.get("status") == "error":
        out["state"] = "error"
    elif not has_audio:
        out["state"] = "pending"
    elif seg.get("audio_key") != render_key(seg, p, voice) and seg.get("audio_key") != _legacy_key(seg, p, voice):
        out["state"] = "stale"
    else:
        out["state"] = "done"
    out["est_seconds"] = estimate_seconds(seg["text"])
    return out


def project_view(p: dict, with_series: bool = True) -> dict:
    out = {k: v for k, v in p.items() if k != "segments"}
    voice = _voice_or_none(p.get("voice_id"))
    segs = [segment_view(s, p, voice) for s in p["segments"]]
    out["segments"] = segs
    counts = {"done": 0, "pending": 0, "stale": 0, "error": 0}
    for s in segs:
        counts[s["state"]] += 1
    out["counts"] = counts
    out["est_total_seconds"] = round(sum(s["est_seconds"] / segment_speed(s, p["settings"]) / (p["settings"].get("tempo") or 1.0) for s in segs)
                                     + sum(p["settings"]["pauses"].get(s["pause"], 0.5) + s.get("extra_pause", 0) for s in segs), 1)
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
        )
        out.append(base)
    return out


# ---------------------------------------------------------------------------
# Background generation (one sentence at a time, saved after each)
# ---------------------------------------------------------------------------


class Jobs:
    def __init__(self) -> None:
        self.q: "queue.Queue[tuple]" = queue.Queue()
        self.state: Dict[str, dict] = {}
        threading.Thread(target=self._worker, daemon=True).start()

    def status(self, pid: str) -> Optional[dict]:
        return self.state.get(pid)

    def submit(self, pid: str, seg_ids: List[str]) -> dict:
        cur = self.state.get(pid)
        if cur and cur["state"] in ("queued", "running"):
            raise HTTPException(409, "โปรเจกต์นี้กำลังสร้างเสียงอยู่")
        st = {"state": "queued", "total": len(seg_ids), "done": 0, "failed": 0, "current": None,
              "started": time.time(), "cancel": False, "message": ""}
        self.state[pid] = st
        self.q.put((pid, seg_ids))
        return st

    def cancel(self, pid: str) -> None:
        st = self.state.get(pid)
        if st:
            st["cancel"] = True

    def _worker(self) -> None:
        while True:
            pid, seg_ids = self.q.get()
            st = self.state[pid]
            st["state"] = "running"
            try:
                self._run(pid, seg_ids, st)
                st["state"] = "cancelled" if st["cancel"] else "finished"
            except Exception as e:  # pragma: no cover
                log.exception("job failed")
                st["state"], st["message"] = "error", str(e)
            st["current"] = None
            st["finished"] = time.time()

    def _run(self, pid: str, seg_ids: List[str], st: dict) -> None:
        while engine.state == "loading":
            st["message"] = "กำลังโหลดโมเดล…"
            time.sleep(1)
        st["message"] = ""
        seg_dir = project_dir(pid) / "segments"
        seg_dir.mkdir(exist_ok=True)
        for sid in seg_ids:
            if st["cancel"]:
                return
            p = load_project(pid)
            seg = next((s for s in p["segments"] if s["id"] == sid), None)
            if seg is None:
                st["done"] += 1
                continue
            st["current"] = sid
            voice = _voice_or_none(p["voice_id"])
            prompt, _, _ = resolve_prompt(segment_voice(seg, voice)[0], seg, p["settings"])
            t0 = time.time()
            try:
                if prompt is None:
                    raise RuntimeError("ยังไม่ได้เลือกเสียง")
                audio = engine.synthesize(seg["tts_text"], prompt, segment_speed(seg, p["settings"]), p["settings"]["num_step"])
                sf.write(str(seg_dir / f"{sid}.wav"), audio, SAMPLE_RATE, subtype="PCM_16")
                result = {"status": "done", "audio_key": render_key(seg, p, voice), "engine": engine.backend,
                          "duration": round(len(audio) / SAMPLE_RATE, 2),
                          "render_seconds": round(time.time() - t0, 2), "error": None}
            except Exception as e:
                log.exception("segment %s failed", sid)
                result = {"status": "error", "error": str(e)}
                st["failed"] += 1
            with _io_lock:  # re-read so edits made meanwhile are kept
                p = load_project(pid)
                for s in p["segments"]:
                    if s["id"] == sid:
                        if (s["tts_text"], s.get("mood"), s.get("speed"), s.get("voice"), s.get("voice_override")) == (seg["tts_text"], seg.get("mood"), seg.get("speed"), seg.get("voice"), seg.get("voice_override")):
                            s.update(result)
                        break
                save_project(p)
            st["done"] += 1


jobs = Jobs()


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

from contextlib import asynccontextmanager  # noqa: E402


@asynccontextmanager
async def _lifespan(_app):
    saved = (_read_json(APP_SETTINGS, {}) or {}).get("backend")
    if saved in ("torch", "mlx") and not engine.mock and not os.environ.get("OMNIVOICE_BACKEND"):
        if saved == "mlx" and not engine.backends()["mlx"]:
            log.warning("MLX was selected but is not installed; using PyTorch")
        else:
            engine.backend = saved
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
    """Switch between PyTorch (original) and MLX (faster on Apple Silicon)."""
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


@app.put("/api/voices/{vid}")
def update_voice(vid: str, body: VoiceUpdate):
    meta = load_voice(vid)
    d = voice_dir(vid)
    if body.name is not None:
        meta["name"] = body.name.strip() or meta["name"]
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
        audio = engine.synthesize(text, prompt, body.speed, timeout=lock_timeout())
    except EngineBusy as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(400, str(e))
    buf = io.BytesIO()  # in memory: no leftover file, no clash between two previews
    sf.write(buf, audio, SAMPLE_RATE, subtype="PCM_16", format="WAV")
    return Response(buf.getvalue(), media_type="audio/wav")


def _mood_or_404(voice: dict, mood: str) -> dict:
    m = voice.get("moods", {}).get(mood)
    if not m:
        raise HTTPException(404, "ไม่พบอารมณ์นี้")
    return m


@app.post("/api/voices/{vid}/moods")
def add_mood(vid: str, mood: str = Form(...), ref_text: str = Form(""), file: UploadFile = File(...)):
    voice = load_voice(vid)
    mood = mood.strip().strip("[]").strip()
    from thai_text import classify_tag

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


@app.get("/api/presets")
def presets():
    return {
        "genres": GENRES,
        "suggested_moods": SUGGESTED_MOODS,
        "sounds": NONVERBAL_ALIASES,
        "speeds": SPEED_TAGS,
    }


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
    # refresh the model text of every project so edits take effect
    for p in _all_projects():
        changed = False
        for s in p["segments"]:
            new = normalize_for_tts(s["text"], clean)
            if new != s["tts_text"]:
                s["tts_text"], changed = new, True
        if changed:
            save_project(p)
    return {"user": clean}


class TextBody(BaseModel):
    text: str
    target_chars: int = 150
    entries: Optional[Dict[str, str]] = None  # unsaved dictionary from the page, for trying spellings


@app.post("/api/text/normalize")
def text_normalize(body: TextBody):
    d = body.entries if body.entries is not None else user_dictionary()
    return {"text": normalize_for_tts(body.text, {k.strip(): v.strip() for k, v in d.items() if k.strip()})}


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


@app.post("/api/projects/{pid}/cancel")
def cancel(pid: str):
    jobs.cancel(pid)
    return {"ok": True}


@app.get("/api/projects/{pid}/segments/{sid}/audio")
def segment_audio(pid: str, sid: str):
    path = project_dir(pid) / "segments" / f"{_safe_id(sid)}.wav"
    if not path.exists():
        raise HTTPException(404, "ยังไม่มีเสียง")
    tempo = float(load_project(pid)["settings"].get("tempo") or 1.0)
    return FileResponse(audio_utils.stretched_copy(path, tempo), media_type="audio/wav", headers={"Cache-Control": "no-store"})


class ExportBody(BaseModel):
    format: str = "mp3"
    mode: str = "single"  # single = one file | split = one file per sentence in a .zip


def _safe_name(title: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "_", title).strip() or "podcast"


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


def _export_split(p: dict, fmt: str):
    """Every sentence as its own file (same loudness and speed as the full
    episode), plus a list of the texts and a timeline for editing elsewhere."""
    import csv
    import io
    import zipfile

    views, parts = _export_parts(p)
    sr = SAMPLE_RATE
    chunks = audio_utils.prepare_segments([path for path, _ in parts], sr, float(p["settings"].get("tempo") or 1.0))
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
        newest = max([(project_dir(pid) / "project.json").stat().st_mtime] + [path.stat().st_mtime for path, _ in parts])
        if out.stat().st_mtime >= newest:
            return out
    audio = audio_utils.build_episode(parts, SAMPLE_RATE, p["settings"]["target_lufs"], float(p["settings"].get("tempo") or 1.0))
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
        print("  ใช้รหัสแล้ว: เครื่องอื่นเปิด http://<ที่อยู่ Mac>:%d/?token=<รหัส> หนึ่งครั้ง" % port)
    print(f"\n  เปิดเบราว์เซอร์ที่  http://localhost:{port}\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")
