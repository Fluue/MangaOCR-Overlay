@echo off
REM =============================================================================
REM run.bat: installs the OCR environment on the first run, then starts the
REM server. Leave this window open while you read. The first start also downloads
REM the OCR model weights, a few hundred MB.
REM =============================================================================
setlocal
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"

for %%F in ("requirements.txt") do set "REQ_STAMP=%%~tF %%~zF"
set "STAMPED="
if exist ".venv\.setup-complete" set /p STAMPED=<".venv\.setup-complete"

REM A venv records the absolute path of the interpreter it was built from, so
REM after a move it may not run at all. Ask it, rather than trust it.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import os, sys; sys.exit(os.path.normcase(sys.prefix) != os.path.normcase(os.path.abspath('.venv')))" >nul 2>&1
    if errorlevel 1 (
        echo The .venv here was built in another folder, rebuilding it.
        rmdir /s /q ".venv"
        set "STAMPED="
    )
)

if not exist ".venv\Scripts\python.exe" goto :setup
if not "%STAMPED%"=="%REQ_STAMP%" goto :setup
goto :run

:setup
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

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv ...
    %PY% -m venv .venv || (echo ERROR: failed to create venv & pause & exit /b 1)
)

echo Installing dependencies, this takes a few minutes the first time ...
".venv\Scripts\python.exe" -m pip install --upgrade pip wheel || (echo ERROR: pip upgrade failed & pause & exit /b 1)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo ERROR: pip install failed & pause & exit /b 1)
".venv\Scripts\python.exe" -m pip install onnxruntime-directml || echo WARNING: onnxruntime-directml failed to install, the server will fall back to CPU.
> ".venv\.setup-complete" echo %REQ_STAMP%
echo Setup done.
echo.

:run
echo Starting the OCR server. Leave this window open while you read.
".venv\Scripts\python.exe" server\ocr_server.py
pause
