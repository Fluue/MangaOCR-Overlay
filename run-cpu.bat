@echo off
REM =============================================================================
REM run-cpu.bat -- start the OCR server on CPU (~10s/page, batched).
REM
REM Prefers the dedicated CPU environment (.venv, from setup-cpu.bat). If .venv
REM doesn't exist but a GPU environment does (.venv-cuda or .venv-rocm), it
REM reuses that venv and forces CPU via FORCE_CPU=1 -- every torch build
REM (CPU/CUDA/ROCm) ships full CPU support, so a separate CPU install isn't
REM required once a GPU env exists. That means: if you already ran setup-cuda.bat
REM or setup-rocm-windows.ps1, you can run CPU mode without also running
REM setup-cpu.bat.
REM
REM Use run-gpu.bat instead to run on the GPU. Don't run both at once -- they
REM both bind port 8766.
REM =============================================================================
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
set "FORCE_CPU="
set "CPU_PY="

REM 1) Dedicated CPU env (preferred -- plain CPU torch, no GPU/driver needed).
if exist ".venv\Scripts\python.exe" (
    set "CPU_PY=.venv\Scripts\python.exe"
    goto :run
)
REM 2) Fall back to a GPU env and force CPU on it.
if exist ".venv-cuda\Scripts\python.exe" (
    set "CPU_PY=.venv-cuda\Scripts\python.exe"
    set "FORCE_CPU=1"
    goto :run
)
if exist ".venv-rocm\Scripts\python.exe" (
    set "CPU_PY=.venv-rocm\Scripts\python.exe"
    set "FORCE_CPU=1"
    set "ROCM_CPU_WARN=1"
    goto :run
)

echo ERROR: No environment found. Run setup-cpu.bat once ^(the CPU build^), or
echo        setup-cuda.bat / setup-rocm-windows.ps1 -- this script will reuse a
echo        GPU env with FORCE_CPU=1 if no dedicated .venv exists.
pause
exit /b 1

:run
if defined ROCM_CPU_WARN (
    echo.
    echo ***************************************************************************
    echo  WARNING: running CPU mode on the ROCm env ^(.venv-rocm^). AMD's ROCm torch
    echo  build uses OpenBLAS for CPU math, which is ~10-18x SLOWER at the matmuls
    echo  that dominate OCR than the MKL-backed CPU wheel. Fine for a quick test,
    echo  but for real CPU use run setup-cpu.bat once ^(builds .venv with fast MKL
    echo  torch^); run-cpu.bat then prefers it automatically.
    echo ***************************************************************************
    echo.
)
if defined FORCE_CPU (
    echo Starting server on %CPU_PY%  ^(reusing GPU env, forced CPU^)
) else (
    echo Starting server on %CPU_PY%
)
"%CPU_PY%" server\ocr_server.py
pause
