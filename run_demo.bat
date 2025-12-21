@echo off
REM One-click launcher for the real-time demo using the project venv
SETLOCAL
set SCRIPT_DIR=%~dp0

set VENV_PY=%SCRIPT_DIR%venv\Scripts\python.exe
set DEMO=%SCRIPT_DIR%realtime_demo.py

if not exist "%VENV_PY%" (
  echo [ERROR] Virtual environment Python not found at: %VENV_PY%
  echo Create venv and install deps, then retry.
  exit /b 1
)

"%VENV_PY%" "%DEMO%"
ENDLOCAL
