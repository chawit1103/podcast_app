#!/bin/bash
# ตรวจว่าทำไม pyworld ติดตั้งไม่ได้ (ไม่ติดตั้งหรือเปลี่ยนอะไรในเครื่อง)
# ลองคอมไพล์ในโฟลเดอร์ชั่วคราวเท่านั้น แล้วบันทึกผลไว้ที่ podcast_app/_validation/pyworld_check.txt
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
PY=python; command -v python >/dev/null 2>&1 || PY=python3
OUT=podcast_app/_validation/pyworld_check.txt
TMP=$(mktemp -d /tmp/pyworld_check.XXXX)
{
  echo "=== $(date)"
  echo "--- python";            "$PY" -c "import sys,platform;print(sys.executable);print(sys.version);print(platform.platform(), platform.machine())"
  echo "--- venv active";        echo "${VIRTUAL_ENV:-(none)}"
  echo "--- pip";                "$PY" -m pip --version
  echo "--- numpy / setuptools / cython in app env"
  "$PY" -c "import numpy;print('numpy',numpy.__version__)" 2>&1
  "$PY" -c "import setuptools;print('setuptools',setuptools.__version__)" 2>&1
  "$PY" -c "import pkg_resources;print('pkg_resources ok')" 2>&1 | tail -1
  "$PY" -c "import Cython;print('cython',Cython.__version__)" 2>&1 | tail -1
  echo "--- Xcode command line tools"; xcode-select -p 2>&1
  echo "--- compiler";           (clang++ --version 2>&1 | head -2) || echo "no clang++"
  echo "--- macOS";              sw_vers 2>&1
  echo "--- try: build pyworld wheel into $TMP (not installed)"
  "$PY" -m pip wheel --no-deps --no-cache-dir -v pyworld==0.3.5 -w "$TMP" > "$TMP/build.log" 2>&1
  echo "build exit code: $?"
  ls "$TMP"/*.whl 2>/dev/null || { echo "--- last 60 lines of build log"; tail -60 "$TMP/build.log"; }
  WHL=$(ls "$TMP"/*.whl 2>/dev/null | head -1)
  if [ -n "$WHL" ]; then
    echo "--- try: import the built wheel (from temp folder)"
    mkdir -p "$TMP/x" && (cd "$TMP/x" && unzip -q "$WHL")
    "$PY" -c "import sys; sys.path.insert(0, '$TMP/x'); import pyworld; print('import ok', pyworld.__file__)" 2>&1 | tail -5
  fi
} 2>&1 | tee "$OUT"
echo
echo "บันทึกผลไว้ที่ $OUT แล้ว"
read -n 1 -s -r -p "กดปุ่มใดก็ได้เพื่อปิดหน้าต่าง"
