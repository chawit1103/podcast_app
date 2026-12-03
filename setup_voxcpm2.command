#!/bin/bash
# ดับเบิลคลิกครั้งเดียวเพื่อเตรียม VoxCPM2 (โมเดลเสียงตัวที่สอง, Apache-2.0)
# - ใช้สภาพแวดล้อม MLX เดิม (podcast_app/.mlx-venv) ไม่ติดตั้งอะไรใน Python ของแอป
# - ดาวน์โหลดโมเดล mlx-community/VoxCPM2-8bit (~3.2 GB ครั้งแรก, ข้ามถ้ามีแล้ว)
# - ทดลองอ่านภาษาไทย 3 ประโยคด้วยเสียงแรกในคลังเสียง หรือเสียงที่ตั้งใน PODCAST_TEST_VOICE (คลิป + ข้อความในคลิป เหมือนในแอป)
#   แล้วบอกความเร็ว · ไฟล์ผลลัพธ์: podcast_app/data/setup_check/voxcpm2/  (ไม่ขึ้น git)
# ปิดแอปก่อนรัน (restart.command เปิดใหม่ทีหลัง) เพื่อไม่ให้สองโมเดลแย่ง RAM
cd "$(dirname "$0")"
set -e
if [ "$(uname -m)" != "arm64" ]; then echo "VoxCPM2 แบบ MLX ต้องใช้ Mac ชิป Apple Silicon"; exit 1; fi
if [ ! -x .mlx-venv/bin/python ]; then
  echo "ยังไม่มีสภาพแวดล้อม MLX — ดับเบิลคลิก setup_mlx.command ก่อน"; exit 1
fi
if [ ! -d "$(ls -d .mlx-venv/lib/python*/site-packages/mlx_audio/tts/models/voxcpm2 2>/dev/null | head -1)" ]; then
  echo "mlx-audio ยังไม่มี VoxCPM2 — อัปเดต ..."
  .mlx-venv/bin/python -m pip install -q -r requirements-mlx.txt
fi
mkdir -p data/setup_check/voxcpm2
echo "ดาวน์โหลด/โหลดโมเดล VoxCPM2 (ครั้งแรกราว 3.2 GB อาจใช้เวลาหลายนาที) ..."
.mlx-venv/bin/python - <<'PY'
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, soundfile as sf

voices = Path("data/voices")
pick = None
want = os.environ.get("PODCAST_TEST_VOICE", "").strip().lower()
for meta in sorted(voices.glob("*/meta.json")):
    m = json.loads(meta.read_text(encoding="utf-8"))
    if pick is None or (want and str(m.get("name", "")).lower() == want):
        pick = (m.get("name"), meta.parent / (m.get("ref_file") or "ref.wav"), (m.get("ref_text") or "").strip())
if pick is None:
    sys.exit("ไม่พบเสียงในคลังเสียง (data/voices)")
name, ref, ref_text = pick
print(f"เสียงที่ใช้ทดสอบ: {name} ({ref})")
out_dir = Path("data/setup_check/voxcpm2")
tests = [
    ("1_tone", "เสือใหญ่ไล่ม้าใกล้ไร่ข้าว ไก่ขันเช้าแล้ว แต่เขาก็ยังไม่ยอมตื่น"),
    ("2_royal", "พระเจ้าปราสาททองทรงโปรดให้สร้างพระที่นั่งองค์ใหม่ขึ้นในกรุงศรีอยุธยา"),
    ("3_long", "เรื่องราวมันเริ่มจากจดหมายฉบับหนึ่งที่ถูกส่งมาถึงวังโดยไม่มีชื่อผู้ส่ง "
               "ข้างในเขียนไว้เพียงไม่กี่บรรทัด แต่ทำให้ทุกคนในราชสำนักต้องหยุดหายใจไปชั่วขณะ"),
]
w = subprocess.Popen([sys.executable, "-u", "server/mlx_worker.py"], stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
def ask(req):
    w.stdin.write(json.dumps(req, ensure_ascii=False) + "\n"); w.stdin.flush()
    while True:
        msg = json.loads(w.stdout.readline())
        if msg.get("id") == req["id"]:
            if not msg.get("ok"):
                sys.exit(f"❌ {msg.get('error')}")
            return msg
hello = json.loads(w.stdout.readline())
if not hello.get("ok"):
    sys.exit(f"❌ MLX เริ่มไม่ได้: {hello.get('error')}")
info = ask({"id": 1, "cmd": "load", "model": "mlx-community/VoxCPM2-8bit"})
print(f"โหลดโมเดลเสร็จใน {info['seconds']} วินาที")
total_gen = total_audio = 0.0
for i, (tid, text) in enumerate(tests, start=2):
    npy = out_dir / f"{tid}.npy"
    t = time.time()
    msg = ask({"id": i, "cmd": "synth_vox", "text": text, "ref_audio": str(ref),
               "prompt_audio": str(ref) if ref_text else None, "prompt_text": ref_text or None,
               "inference_timesteps": 10, "cfg_value": 2.0, "seed": 0, "out": str(npy)})
    took = time.time() - t
    audio = np.load(npy); npy.unlink()
    secs = len(audio) / msg["sample_rate"]
    sf.write(str(out_dir / f"{tid}.wav"), audio, msg["sample_rate"])
    total_gen += took; total_audio += secs
    print(f"  {tid}: เสียง {secs:.1f} วิ ใช้เวลาสร้าง {took:.1f} วิ (RTF {took / max(secs, 0.01):.2f})")
ask({"id": 99, "cmd": "quit"})
rtf = total_gen / max(total_audio, 0.01)
print(f"\nเฉลี่ย RTF {rtf:.2f} → ตอนยาว 25 นาทีจะใช้เวลาสร้างราว {25 * rtf:.0f} นาที (ไม่รวมประโยคแรกที่ warm-up)")
PY
echo
echo "✅ ฟังไฟล์ได้ที่ podcast_app/data/setup_check/voxcpm2/ แล้วเปิดแอป เลือก 'VoxCPM2' ที่มุมขวาบน"
open data/setup_check/voxcpm2 2>/dev/null || true
