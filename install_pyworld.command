#!/bin/bash
# ดับเบิลคลิกเพื่อติดตั้ง pyworld (ตัวลากเสียงแบบ WORLD) ให้ Python ที่แอปใช้
# ใช้เวอร์ชันจาก GitHub ที่แก้ปัญหา pkg_resources แล้ว (ล็อก commit ไว้ ติดตั้งซ้ำได้ผลเหมือนเดิม)
# ผลบันทึกไว้ที่ podcast_app/data/logs/pyworld_install.txt
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
PY=python; command -v python >/dev/null 2>&1 || PY=python3
REPO="git+https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder.git@f31ad88d543fdaebbda2d0c9a5e4d4f991ae0b6c"
OUT=podcast_app/data/logs/pyworld_install.txt
mkdir -p podcast_app/data/logs
{
  echo "=== $(date)"
  echo "Python ของแอป: $("$PY" -c 'import sys;print(sys.executable, sys.version.split()[0])')"
  echo "--- ติดตั้ง pyworld 0.3.6 จาก GitHub (คอมไพล์ราว 1 นาที)…"
  "$PY" -m pip install --upgrade "$REPO"
  echo "pip exit code: $?"
  echo "--- ตรวจผล"
  "$PY" - <<'EOF'
import sys
sys.path.insert(0, "podcast_app/server")
import numpy as np
import pyworld
import stretch
print("pyworld", pyworld.__version__, pyworld.__file__)
x = np.sin(np.arange(24000) / 24000 * 2 * np.pi * 120)
f0, _ = pyworld.harvest(x, 24000)
print("ทดสอบวัดระดับเสียง 120 Hz ได้", round(float(np.median(f0[f0 > 0]))), "Hz")
print("แอปใช้ WORLD ได้:", stretch.world_available())
EOF
} 2>&1 | tee "$OUT"
echo
if grep -q "แอปใช้ WORLD ได้: True" "$OUT"; then
  echo "✅ ติดตั้งเสร็จ ปิดแล้วเปิดแอปใหม่ (start.command) แล้วเลือก WORLD ได้ที่ ⚙ ตั้งค่าเสียง > วิธีลากเสียง"
else
  echo "❌ ยังใช้ไม่ได้ ดูข้อความด้านบน (แอปยังใช้ PSOLA ได้ตามปกติ)"
fi
read -n 1 -s -r -p "กดปุ่มใดก็ได้เพื่อปิดหน้าต่าง"
