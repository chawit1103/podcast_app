#!/usr/bin/env python3
"""Start the app and install its optional parts, the same way on macOS, Windows and Linux.

    python podcast.py start [--port 7860] [--no-browser]
    python podcast.py setup voxcpm2     # VoxCPM2 voice model in podcast_app/.vox-venv (about 5 GB)
    python podcast.py setup draft       # PyThaiTTS: fast draft read-through + word check
    python podcast.py setup names       # OpenThai NLP Core: proper-name scan
    python podcast.py check             # which parts are installed

Run it with the Python where OmniVoice is installed (the .venv of the OmniVoice folder).
On Windows the .bat files next to this one do that for you; on macOS the .command files.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
CORE_DIR = APP_DIR.parent
sys.path.insert(0, str(APP_DIR / "server"))

from platform_util import IS_MAC, venv_python  # noqa: E402

VOXCPM_VERSION = "2.0.3"  # the version vox_pt_worker.py was written and tested against
VOX_DEPS = ["torchaudio", "transformers>=4.36.2", "einops", "soundfile", "librosa", "huggingface_hub",
            "safetensors", "pydantic", "tqdm", "inflect", "numpy"]
CUDA_INDEX = "https://download.pytorch.org/whl/cu128"  # Windows: PyPI's torch is CPU-only


def _utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def has_nvidia() -> bool:
    return shutil.which("nvidia-smi") is not None


def torch_install_args(system: str = sys.platform, nvidia: bool = None) -> list:
    """pip arguments for torch in the VoxCPM2 environment."""
    nvidia = has_nvidia() if nvidia is None else nvidia
    if system.startswith("win") and nvidia:
        return ["torch", "torchaudio", "--index-url", CUDA_INDEX]
    return ["torch", "torchaudio"]  # macOS: MPS build; Linux: PyPI's torch already has CUDA


def run(cmd: list, **kw) -> None:
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def app_env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(CORE_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


# ---------------------------------------------------------------- start
def can_import(*mods: str) -> list:
    missing = []
    for m in mods:
        r = subprocess.run([sys.executable, "-c", f"import {m}"], env=app_env(),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode:
            missing.append(m)
    return missing


def cmd_start(a) -> int:
    missing = can_import("omnivoice", "fastapi")
    if missing:
        print(f"Python นี้ ({sys.executable}) ยังไม่มี {', '.join(missing)}\n"
              "เปิดใช้ venv ที่ติดตั้ง OmniVoice ไว้ก่อน แล้วรันใหม่ (ดูหัวข้อ ติดตั้ง ใน README.md)")
        return 1
    env = app_env()
    env["PORT"] = str(a.port)
    if not a.no_browser:
        def _open():
            time.sleep(4)
            webbrowser.open(f"http://localhost:{a.port}")
        threading.Thread(target=_open, daemon=True).start()
    try:
        return subprocess.call([sys.executable, str(APP_DIR / "server" / "main.py")], env=env, cwd=str(CORE_DIR))
    except KeyboardInterrupt:
        return 0


# ---------------------------------------------------------------- setup
def pip(*args: str, python: Path = None) -> None:
    run([python or sys.executable, "-m", "pip", "install", "-q", *args])


def setup_draft(_a) -> int:
    pip("pythaitts>=1.0,<2")
    from pythaitts import TTS

    t = time.time()
    w = TTS(pretrained="makham_paradee").tts("ทดสอบเสียงร่าง", return_type="waveform", preprocess=False)
    print(f"OK: เสียงร่าง {len(w) / 24000:.1f} วินาที ใช้เวลา {time.time() - t:.1f} วินาที")
    return 0


def setup_names(_a) -> int:
    pip("iapp-ai[nlp]>=2.1,<3")
    out = subprocess.run([sys.executable, "-c",
                          "from iapp_ai.nlp import core;"
                          "print([(e.text, e.label) for e in core.ner('สมเด็จพระนารายณ์ประทับที่เมืองลพบุรี')])"],
                         capture_output=True, text=True, encoding="utf-8", env=app_env())
    print(out.stdout.strip() or out.stderr.strip())
    return out.returncode


def first_voice(data: Path, want: str = "") -> tuple:
    """(name, clip, transcript) of the first library voice with both, or the one named `want`."""
    pick = None
    for meta in sorted((data / "voices").glob("*/meta.json")):
        m = json.loads(meta.read_text(encoding="utf-8"))
        clip = meta.parent / (m.get("ref_file") or "ref.wav")
        text = (m.get("ref_text") or "").strip()
        if not (clip.is_file() and text):
            continue
        if pick is None:
            pick = (m.get("name") or meta.parent.name, clip, text)
        if want and str(m.get("name", "")).lower() == want.lower():
            return (m.get("name"), clip, text)
    return pick


def setup_voxcpm2(a) -> int:
    venv = APP_DIR / ".vox-venv"
    py = venv_python(venv)
    if py is None:
        run([sys.executable, "-m", "venv", str(venv)])
        py = venv_python(venv)
    if py is None:
        print(f"สร้าง {venv} ไม่สำเร็จ")
        return 1
    run([py, "-m", "pip", "install", "-q", "--upgrade", "pip"])
    targs = torch_install_args()
    print("ติดตั้ง PyTorch" + (" (CUDA)" if "--index-url" in targs else "") + " ...")
    run([py, "-m", "pip", "install", "-q", *targs])
    # --no-deps: voxcpm pulls in gradio / funasr / modelscope, which generation does not need
    run([py, "-m", "pip", "install", "-q", "--no-deps", f"voxcpm=={VOXCPM_VERSION}"])
    run([py, "-m", "pip", "install", "-q", *VOX_DEPS])
    if a.skip_test:
        print("ติดตั้งเสร็จ (ข้ามการทดสอบ)")
        return 0
    voice = first_voice(APP_DIR / "data", os.environ.get("PODCAST_TEST_VOICE", ""))
    if voice is None:
        print("ติดตั้งเสร็จ · ยังไม่มีเสียงในคลังเสียงให้ทดสอบ: เปิดแอป เพิ่มเสียง แล้วเลือก VoxCPM2 ที่มุมขวาบน")
        return 0
    return test_voxcpm2(py, voice)


def test_voxcpm2(py: Path, voice: tuple) -> int:
    """Two sentences through the same worker the app uses, timed."""
    name, clip, text = voice
    out_dir = APP_DIR / "data" / "setup_check" / "voxcpm2_pt"
    out_dir.mkdir(parents=True, exist_ok=True)
    env = app_env()
    env.setdefault("VOXCPM_MPS_DTYPE", "float16")
    print(f"ทดสอบด้วยเสียง: {name} (ครั้งแรกดาวน์โหลดโมเดลราว 5 GB)")
    p = subprocess.Popen([str(py), "-u", str(APP_DIR / "server" / "vox_pt_worker.py")], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, encoding="utf-8", env=env)

    def ask(req=None):
        if req is not None:
            p.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("worker หยุดทำงาน ดูข้อความด้านบน")
        msg = json.loads(line)
        if not msg.get("ok"):
            raise RuntimeError(msg.get("error"))
        return msg

    try:
        ask()
        t = time.time()
        info = ask({"id": 1, "cmd": "load", "model": "openbmb/VoxCPM2"})
        print(f"โหลดโมเดลบน {info.get('device')} ใน {time.time() - t:.0f} วินาที")
        import numpy as np
        import soundfile as sf

        texts = ["สวัสดีครับ", "ท่านผู้ฟังเชื่อไหมครับ ตะเกียงดวงเดียวในคืนนั้น เปลี่ยนชีวิตคนทั้งหมู่บ้าน",
                 "เสือใหญ่ไล่ม้าใกล้ไร่ข้าว ไก่ขันเช้าแล้ว แต่เขาก็ยังไม่ยอมตื่น"]
        tot_a = tot_t = 0.0
        for i, s in enumerate(texts):
            npy = out_dir / f"test_{i}.npy"
            m = ask({"id": 10 + i, "cmd": "synth_vox", "text": s, "ref_audio": str(clip), "prompt_audio": str(clip),
                     "prompt_text": text, "inference_timesteps": 10, "cfg_value": 2.0, "seed": 0, "out": str(npy)})
            audio = np.load(npy)
            npy.unlink()
            if i == 0:
                continue  # warm-up, not timed
            sec = len(audio) / m["sample_rate"]
            sf.write(str(out_dir / f"test_{i}.wav"), audio, m["sample_rate"])
            tot_a, tot_t = tot_a + sec, tot_t + m["seconds"]
            print(f"  ประโยค {i}: เสียง {sec:.1f} วิ ใช้ {m['seconds']:.1f} วิ")
        ask({"id": 99, "cmd": "quit"})
    except Exception as e:
        p.kill()
        print(f"ทดสอบไม่สำเร็จ: {e}")
        return 1
    print(f"\nOK: ช้ากว่าเวลาจริง {tot_t / tot_a:.1f} เท่า → ตอน 25 นาทีใช้ราว {25 * tot_t / tot_a:.0f} นาที")
    print(f"ฟังไฟล์ที่ {out_dir} ถ้าเสียงดี เปิดแอปแล้วเลือก VoxCPM2 ที่มุมขวาบน")
    return 0


# ---------------------------------------------------------------- check
def cmd_check(_a) -> int:
    print(f"ระบบ: {platform.system()} {platform.machine()} · Python {platform.python_version()} ({sys.executable})")
    print(f"การ์ดจอ NVIDIA: {'มี' if has_nvidia() else 'ไม่พบ'}")
    rows = [("OmniVoice + แอป", not can_import("omnivoice", "fastapi")),
            ("ฟังร่างด่วน / ตรวจคำอ่าน (PyThaiTTS)", not can_import("pythaitts")),
            ("สแกนชื่อเฉพาะ (OpenThai)", not can_import("iapp_ai.nlp")),
            ("VoxCPM2 (.vox-venv)", venv_python(APP_DIR / ".vox-venv") is not None)]
    if IS_MAC:
        rows.append(("MLX (.mlx-venv)", venv_python(APP_DIR / ".mlx-venv") is not None))
    for label, ok in rows:
        print(f"  {'✓' if ok else '–'} {label}")
    return 0


def main(argv=None) -> int:
    _utf8()
    ap = argparse.ArgumentParser(prog="podcast.py", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="เปิดแอป")
    s.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    s.add_argument("--no-browser", action="store_true")
    s.set_defaults(fn=cmd_start)
    st = sub.add_parser("setup", help="ติดตั้งส่วนเสริม")
    st.add_argument("part", choices=["voxcpm2", "draft", "names"])
    st.add_argument("--skip-test", action="store_true", help="voxcpm2: ติดตั้งอย่างเดียว ไม่ทดสอบ")
    st.set_defaults(fn=lambda a: {"voxcpm2": setup_voxcpm2, "draft": setup_draft, "names": setup_names}[a.part](a))
    sub.add_parser("check", help="ดูว่าติดตั้งอะไรแล้วบ้าง").set_defaults(fn=cmd_check)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except subprocess.CalledProcessError as e:
        print(f"\nคำสั่งล้มเหลว (รหัส {e.returncode}) ดูข้อความด้านบน")
        return e.returncode or 1


if __name__ == "__main__":
    sys.exit(main())
