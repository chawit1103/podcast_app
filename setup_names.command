#!/bin/bash
# ดับเบิลคลิกครั้งเดียวเพื่อติดตั้ง "สแกนชื่อเฉพาะ" ในปุ่ม ตรวจคำอ่าน
# (OpenThai 2.0 NLP Core Lite ของ OpenThai / iApp: โมเดล 31 MB รันบน CPU ไม่ต้องต่อเน็ตตอนใช้งาน)
# Installs iapp-ai[nlp] (ONNX Runtime + the model, which ships inside the pip
# package) into the app's Python, the same one start.command uses.
cd "$(dirname "$0")"
set -e
source ./find_python.sh
PY="$(pick_app_python)" || { echo "ไม่พบ Python ที่ติดตั้ง OmniVoice ไว้ (ลองตั้ง PODCAST_APP_PYTHON=/path/to/python3)"; exit 1; }
echo "Python ของแอป: $PY ($("$PY" -V 2>&1))"
"$PY" -m pip install -q "iapp-ai[nlp]>=2.1,<3"
echo "ทดสอบสแกนชื่อเฉพาะ ..."
"$PY" - <<'PYEOF'
import time
t0 = time.time()
from iapp_ai.nlp import core
found = [(e.text, e.label) for e in core.ner("สมเด็จพระนารายณ์ประทับอยู่ที่เมืองลพบุรี กับเจ้าพระยาวิชเยนทร์")]
assert found, "โมเดลไม่คืนชื่อเฉพาะ"
print("OK:", found, f"ใช้เวลา {time.time() - t0:.1f} วินาที (รวมโหลดโมเดล)")
PYEOF
echo; echo "✅ ติดตั้งเสร็จ ดับเบิลคลิก restart.command เพื่อเปิดแอปใหม่ แล้วกด “ตรวจคำอ่าน”"
