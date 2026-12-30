@echo off
title PhoneControlLM - Interactive Phone Agent
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [WARN] .venv lokal tidak ditemukan, mencoba SuaraLLM\.venv...
    set "PY=%~dp0..\SuaraLLM\.venv\Scripts\python.exe"
)
if not exist "%PY%" (
    echo [ERROR] Python venv tidak ditemukan. Jalankan setup_venv.ps1 terlebih dahulu.
    pause
    exit /b 1
)
"%PY%" -m phone_control.agent --checkpoint checkpoints\phone_control_1m.pt --mode interactive
pause
