#!/bin/bash
# ดับเบิลคลิกครั้งเดียวเพื่อติดตั้ง "ฟังร่างด่วน" และ "ตรวจคำอ่าน" (PyThaiTTS 1.0 + โมเดล MakHam paradee 8 MB)
# Installs pythaitts into the app's Python (the same ../.venv start.command uses).
# The makham_paradee model ships inside the package: no extra download.
cd "$(dirname "$0")"
set -e
source ./find_python.sh
PY="$(pick_app_python)" || { echo "ไม่พบ Python ที่ติดตั้ง OmniVoice ไว้ (ลองตั้ง PODCAST_APP_PYTHON=/path/to/python3)"; exit 1; }
echo "Python ของแอป: $PY ($("$PY" -V 2>&1))"
"$PY" -m pip install -q "pythaitts>=1.0,<2"
echo "ทดสอบเสียงร่าง ..."
"$PY" - <<'PYEOF'
import time
from pythaitts import TTS
t0 = time.time()
tts = TTS(pretrained="makham_paradee")
w = tts.tts("ทดสอบเสียงร่าง สำหรับฟังบทก่อนสร้างเสียงจริง", return_type="waveform", preprocess=False)
sec = len(w) / 24000
print(f"OK: ได้เสียง {sec:.1f} วินาที ใช้เวลา {time.time() - t0:.1f} วินาที (รวมโหลดโมเดล)")
PYEOF
echo; echo "✅ ติดตั้งเสร็จ ปิดหน้าต่าง Terminal ของแอป แล้วดับเบิลคลิก start.command ใหม่"
