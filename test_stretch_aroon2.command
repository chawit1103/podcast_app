#!/bin/bash
# ดับเบิลคลิกเพื่อทดสอบแท็ก [ลาก ...] ด้วยเสียง Aroon2 (ใช้เวลาราว 2–5 นาที)
# ผลลัพธ์อยู่ที่ podcast_app/_validation/stretch_aroon2/
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
PY=python; command -v python >/dev/null 2>&1 || PY=python3
"$PY" podcast_app/_validation/stretch_aroon2.py 2>&1 | tee podcast_app/_validation/stretch_aroon2_log.txt
echo
read -n 1 -s -r -p "กดปุ่มใดก็ได้เพื่อปิดหน้าต่าง"
