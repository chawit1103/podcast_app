#!/bin/bash
# ดับเบิลคลิกเพื่อปิดแอปตัวที่เปิดค้างอยู่ (พอร์ต 7860) แล้วเปิดตัวใหม่
# (ติดตั้ง PyThaiTTS ให้ก่อนถ้ายังไม่มี) — ใช้แทนการปิด Terminal เองแล้วเปิด start.command
cd "$(dirname "$0")"
source ./find_python.sh
PY="$(pick_app_python)" || { echo "ไม่พบ Python ที่ติดตั้ง OmniVoice ไว้"; exit 1; }
LOG="$(pwd)/data/logs/restart.log"; mkdir -p "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1
echo "=== restart $(date) · Python: $PY"
if ! "$PY" -c "import pythaitts" 2>/dev/null; then
  echo "ติดตั้ง PyThaiTTS ..."; "$PY" -m pip install -q "pythaitts>=1.0,<2" || echo "ติดตั้ง PyThaiTTS ไม่สำเร็จ (ข้ามได้)"
fi
OLD="$(lsof -ti tcp:7860 -sTCP:LISTEN 2>/dev/null)"
for pid in $OLD; do
  if ps -o command= -p "$pid" | grep -q "podcast_app/server/main.py"; then
    echo "ปิดแอปตัวเก่า (pid $pid)"; kill "$pid"
  else
    echo "พอร์ต 7860 ถูกโปรแกรมอื่นใช้อยู่ (pid $pid) ไม่ปิดให้"; exit 1
  fi
done
for i in $(seq 1 20); do lsof -ti tcp:7860 -sTCP:LISTEN >/dev/null 2>&1 || break; sleep 0.5; done
cd ..
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "เปิดแอปตัวใหม่ ..."
"$PY" podcast_app/server/main.py
