@echo off
rem Double-click once to install the VoxCPM2 voice model (podcast_app\.vox-venv, about 5 GB; NVIDIA GPU recommended).
rem Uses the Python of the OmniVoice folder (..\.venv) when it exists. Override with PODCAST_APP_PYTHON.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PY=%PODCAST_APP_PYTHON%"
if not defined PY if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if not defined PY (where py >nul 2>nul && set "PY=py -3")
if not defined PY set "PY=python"
%PY% podcast.py setup voxcpm2
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo ไม่สำเร็จ (รหัส %RC%^) ดูข้อความด้านบน
)
pause
exit /b %RC%
