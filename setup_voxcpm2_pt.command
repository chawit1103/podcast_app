#!/bin/bash
# ดับเบิลคลิกครั้งเดียวเพื่อติดตั้ง VoxCPM2 "ตัวต้นฉบับ" (PyTorch ตัวเดียวกับ Playground) ให้แอปใช้แทนตัว MLX
# ที่เสียงเป็นคลื่น · ติดตั้งใน podcast_app/.vox-venv แยกจาก Python ของแอป · ปิดแอปก่อนรัน
# โมเดล openbmb/VoxCPM2 ราว 5 GB (ดาวน์โหลดครั้งเดียว เก็บใน ~/.cache/huggingface)
cd "$(dirname "$0")"
set -e
PY=""
for c in python3.12 python3.11 python3.10 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 \
         /Library/Frameworks/Python.framework/Versions/Current/bin/python3 python3; do
  if command -v "$c" >/dev/null 2>&1; then PY="$(command -v "$c")"; break; fi
done
[ -n "$PY" ] || { echo "ไม่พบ python3"; exit 1; }
echo "ใช้ Python: $PY ($("$PY" -V 2>&1))"
if [ ! -x .vox-venv/bin/python ]; then "$PY" -m venv .vox-venv; fi
.vox-venv/bin/python -m pip install -q --upgrade pip
# --no-deps: voxcpm ดึง gradio/funasr/modelscope ที่ไม่จำเป็นต่อการสร้างเสียง (ชุดเดียวกับที่ทดสอบ 15 พ.ย. 2569)
.vox-venv/bin/python -m pip install -q --no-deps "voxcpm==2.0.3"
.vox-venv/bin/python -m pip install -q torch torchaudio "transformers>=4.36.2" einops soundfile librosa \
  huggingface_hub safetensors pydantic tqdm inflect numpy
echo "ทดสอบผ่าน worker ตัวเดียวกับที่แอปใช้ (float16) ..."
VOXCPM_MPS_DTYPE=float16 .vox-venv/bin/python - <<'PYEOF'
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, soundfile as sf

want = os.environ.get("PODCAST_TEST_VOICE", "").strip().lower()  # default: the first voice with a clip and its text
voice = None
for meta in sorted(Path("data/voices").glob("*/meta.json")):
    m = json.loads(meta.read_text(encoding="utf-8"))
    clip = meta.parent / (m.get("ref_file") or "ref.wav")
    if clip.is_file() and (m.get("ref_text") or "").strip():
        voice = (m.get("name") or meta.parent.name, clip, m["ref_text"].strip())
        if want and str(m.get("name", "")).lower() == want:
            break
assert voice, "ไม่พบเสียงในคลังเสียง (data/voices) ที่มีคลิปและข้อความ"
print("เสียงที่ใช้ทดสอบ:", voice[0])
out_dir = Path("data/setup_check/voxcpm2_pt"); out_dir.mkdir(parents=True, exist_ok=True)
p = subprocess.Popen([sys.executable, "-u", "server/vox_pt_worker.py"], stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, text=True, encoding="utf-8")
def ask(req=None):
    if req is not None:
        p.stdin.write(json.dumps(req, ensure_ascii=False) + "\n"); p.stdin.flush()
    line = p.stdout.readline()
    assert line, "worker หยุดทำงาน ดูข้อความด้านบน"
    msg = json.loads(line)
    assert msg.get("ok"), msg.get("error")
    return msg
ask()
t = time.time(); info = ask({"id": 1, "cmd": "load", "model": "openbmb/VoxCPM2"})
print(f"โหลดโมเดลบน {info['device']} ใน {time.time() - t:.0f} วินาที")
texts = ["สวัสดีครับ", "ท่านผู้ฟังเชื่อไหมครับ ตะเกียงดวงเดียวในคืนนั้น เปลี่ยนชีวิตคนทั้งหมู่บ้าน",
         "เสือใหญ่ไล่ม้าใกล้ไร่ข้าว ไก่ขันเช้าแล้ว แต่เขาก็ยังไม่ยอมตื่น"]
tot_a = tot_t = 0.0
for i, text in enumerate(texts):
    npy = out_dir / f"app_float16_{i}.npy"
    m = ask({"id": 10 + i, "cmd": "synth_vox", "text": text, "ref_audio": str(voice[1]), "prompt_audio": str(voice[1]),
             "prompt_text": voice[2], "inference_timesteps": 10, "cfg_value": 2.0, "seed": 0, "out": str(npy)})
    a = np.load(npy); npy.unlink()
    if i == 0:
        continue  # ประโยคแรกเป็นการอุ่นเครื่อง ไม่นับเวลา
    sf.write(out_dir / f"app_float16_{i}.wav", a, m["sample_rate"])
    tot_a += len(a) / m["sample_rate"]; tot_t += m["seconds"]
    print(f"  ประโยค {i}: เสียง {len(a) / m['sample_rate']:.1f} วิ ใช้ {m['seconds']:.1f} วิ")
ask({"id": 99, "cmd": "quit"})
print(f"\nOK: ช้ากว่าเวลาจริง {tot_t / tot_a:.1f} เท่า → ตอน 25 นาทีใช้ราว {25 * tot_t / tot_a:.0f} นาที")
print("ฟังไฟล์ใน data/setup_check/voxcpm2_pt/ ถ้าเสียงดี ดับเบิลคลิก restart.command แล้วเลือก VoxCPM2")
PYEOF
open data/setup_check/voxcpm2_pt 2>/dev/null || true
echo; echo "✅ ติดตั้งเสร็จ"
