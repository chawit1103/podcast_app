#!/bin/bash
# ดับเบิลคลิกไฟล์นี้ใน Finder เพื่อเปิดสตูดิโอเสียง Podcast
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
(sleep 4 && open "http://localhost:7860") &
python podcast_app/server/main.py
