@echo off
rem Double-click to open the podcast studio at http://localhost:7860 (close this window to stop it).
rem Uses the Python of the OmniVoice folder (..\.venv) when it exists. Override with PODCAST_APP_PYTHON.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PY=%PODCAST_APP_PYTHON%"
if not defined PY if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if not defined PY (where py >nul 2>nul && set "PY=py -3")
if not defined PY set "PY=python"
%PY% podcast.py start
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo ไม่สำเร็จ (รหัส %RC%^) ดูข้อความด้านบน
)
pause
exit /b %RC%
