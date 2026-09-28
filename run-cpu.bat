@echo off
REM =============================================================================
REM run-cpu.bat: same as run.bat, but the OCR runs on the CPU only. Use it when
REM the GPU is busy (a game, a training run) or its driver gives trouble.
REM Slower than the GPU, but it leaves the graphics card alone.
REM =============================================================================
set "BABERU_PROVIDER=cpu"
set "FORCE_CPU=1"
call "%~dp0run.bat"
