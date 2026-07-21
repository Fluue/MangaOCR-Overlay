@echo off
REM =============================================================================
REM setup-cpu.bat -- one-time setup of the CPU OCR environment (.venv).
REM
REM Creates a local Python virtual environment and installs the Python
REM dependencies (Flask, mokuro, manga-ocr, torch CPU build, etc.) that are NOT
REM bundled in this repository. Run this once; then start the server any time
REM with run-cpu.bat.
REM
REM Uses Python 3.12 from PATH when available; otherwise downloads a local copy
REM into .python312. The model weights download on the first server start.
REM =============================================================================
setlocal
cd /d "%~dp0"

REM --- Locate Python 3.12 or install it locally ------------------------------
set "PY="
if exist ".python312\python.exe" set "PY=.python312\python.exe"
if not defined PY (
    py -3.12 --version >nul 2>&1 && set "PY=py -3.12"
)
if not defined PY (
    echo Python 3.12 was not found. Installing a local copy in .python312 ...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup-python312.ps1"
    if errorlevel 1 (
        echo ERROR: local Python installation failed.
        pause
        exit /b 1
    )
    set "PY=.python312\python.exe"
)

echo Using interpreter: %PY%
%PY% --version

REM --- Create the venv (skip if it already exists) ---------------------------
if exist ".venv\Scripts\python.exe" (
    findstr /C:"%CD%\.venv" ".venv\pyvenv.cfg" >nul 2>&1
    if errorlevel 1 (
        echo .venv belongs to a previous folder location -- rebuilding it here.
        rmdir /s /q ".venv"
    ) else (
        echo .venv already exists -- reusing it.
    )
)
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv ...
    %PY% -m venv .venv || (echo ERROR: failed to create venv & pause & exit /b 1)
)

REM --- Install dependencies --------------------------------------------------
echo Upgrading pip ...
".venv\Scripts\python.exe" -m pip install --upgrade pip wheel || (echo ERROR: pip upgrade failed & pause & exit /b 1)
echo Installing requirements.txt ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo ERROR: pip install failed & pause & exit /b 1)

echo.
echo =============================================================================
echo  Done. Start the server with:  run-cpu.bat
echo  (The first server launch downloads the OCR model weights -- a few hundred MB.)
echo =============================================================================
pause
