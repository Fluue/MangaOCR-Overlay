@echo off
REM Start the OCR server on a GPU. Auto-detects whichever GPU environment you
REM set up: .venv-cuda (NVIDIA/CUDA) or .venv-rocm (AMD/ROCm). Run the matching
REM setup script first: setup-cuda.bat (NVIDIA) or setup-rocm-windows.ps1 (AMD).
REM
REM The server code is identical for both (device "cuda"); only the venv differs.
REM Uses port 8766 (what both userscripts target); set PORT to run elsewhere.
REM Don't run this and run-cpu.bat at once -- they both bind 8766.
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
if "%OCR_BATCH_SIZE%"=="" set "OCR_BATCH_SIZE=48"

set "GPU_PY="
set "GPU_ENV_FOUND="
if exist ".venv-cuda\Scripts\python.exe" (
    set "GPU_ENV_FOUND=1"
    ".venv-cuda\Scripts\python.exe" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
    if not errorlevel 1 set "GPU_PY=.venv-cuda\Scripts\python.exe"
)
if not defined GPU_PY if exist ".venv-rocm\Scripts\python.exe" (
    set "GPU_ENV_FOUND=1"
    ".venv-rocm\Scripts\python.exe" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
    if not errorlevel 1 set "GPU_PY=.venv-rocm\Scripts\python.exe"
)
if not defined GPU_PY (
    if defined GPU_ENV_FOUND (
        echo ERROR: A GPU environment was found, but PyTorch cannot see a GPU.
        echo        If this release folder was moved, rerun its matching installer
        echo        so it can rebuild the path-bound virtual environment.
    ) else (
        echo ERROR: No GPU environment found. Run setup-cuda.bat ^(NVIDIA^) or
        echo        setup-rocm-windows.ps1 ^(AMD^) first.
    )
    pause & exit /b 1
)

echo Starting server on %GPU_PY%  ^(OCR_BATCH_SIZE=%OCR_BATCH_SIZE%^)
"%GPU_PY%" server\ocr_server.py
pause
