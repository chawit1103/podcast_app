#!/bin/bash
# ดับเบิลคลิกไฟล์นี้ใน Finder เพื่อเปิดสตูดิโอเสียง Podcast
cd "$(dirname "$0")"
source ./find_python.sh
PY="$(pick_app_python)" || { echo "ไม่พบ Python ที่ติดตั้ง OmniVoice ไว้ (ลองตั้ง PODCAST_APP_PYTHON=/path/to/python3)"; read -n 1 -s -r -p "กดปุ่มใดก็ได้เพื่อปิด"; exit 1; }
echo "ใช้ Python: $PY ($("$PY" -V 2>&1))"
cd ..
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ENABLE_MPS_FALLBACK=1
(sleep 4 && open "http://localhost:7860") &
"$PY" podcast_app/server/main.py
