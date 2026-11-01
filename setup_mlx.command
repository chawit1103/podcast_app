#!/bin/bash
# ดับเบิลคลิกครั้งเดียวเพื่อติดตั้งตัวประมวลผล MLX (เร็วขึ้นราว 2.4 เท่าบน Mac ชิป M)
# Installs the MLX backend into podcast_app/.mlx-venv (separate from the app's Python)
# and downloads the MLX weights (~1.6 GB, skipped if already cached).
cd "$(dirname "$0")"
set -e
if [ -f ../.venv/bin/activate ]; then source ../.venv/bin/activate; fi
PY="${PODCAST_APP_PYTHON:-$(command -v python3)}"
echo "Python ของแอป: $PY ($("$PY" -V 2>&1))"
if [ "$(uname -m)" != "arm64" ]; then echo "MLX ต้องใช้ Mac ชิป Apple Silicon (M1–M4)"; exit 1; fi
if [ ! -x .mlx-venv/bin/python ]; then
  echo "สร้างสภาพแวดล้อม MLX ที่ podcast_app/.mlx-venv ..."
  "$PY" -m venv .mlx-venv
fi
.mlx-venv/bin/python -m pip install -q --upgrade pip
.mlx-venv/bin/python -m pip install -q -r requirements-mlx.txt
echo "ทดสอบตัวประมวลผล MLX และดาวน์โหลดโมเดล (ครั้งแรกราว 1.6 GB) ..."
printf '%s\n' '{"id":1,"cmd":"load","model":"mlx-community/OmniVoice-bf16"}' '{"id":2,"cmd":"quit"}' \
  | .mlx-venv/bin/python -u server/mlx_worker.py | tee /tmp/mlx_setup_check.txt
if grep -q '"id": 1, "ok": true' /tmp/mlx_setup_check.txt; then
  echo; echo "✅ ติดตั้งเสร็จ เปิดแอปแล้วเลือก 'MLX' ที่มุมขวาบน"
else
  echo; echo "❌ MLX ยังใช้ไม่ได้ ดูข้อความด้านบน"; exit 1
fi
