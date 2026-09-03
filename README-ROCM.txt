===============================================================================
RUNNING THE OCR SERVER ON AN AMD GPU (ROCm)
===============================================================================

Optional. The CPU build (setup-cpu.bat + run-cpu.bat) is the default and needs
none of this. This is the ~5x-faster AMD-GPU path.

To install and run:
    1. powershell -ExecutionPolicy Bypass -File .\setup-rocm-windows.ps1   (once)
    2. run-gpu.bat

The installer leaves its window open when finished so errors are readable. Add
`-NoPause` when running it from an existing terminal and you do not want that
prompt.

If you move this release folder, rerun the installer once. Python virtual
environments contain absolute paths; the installer detects the old path and
rebuilds `.venv-rocm` at the new location. Model weights are cached separately.

Representative timings (batched pipeline, one busy test page; hardware: Radeon
RX 7900 XTX + Core i7-10700K)
    CPU stock mokuro     ~14,200 ms/page
    CPU batched          ~10,150 ms/page
    GPU batched (ROCm)    ~1,807 ms/page     (~5.6x vs batched CPU)
    + one-time ~31s warmup at server start (ROCm compiles kernels, then caches)

-------------------------------------------------------------------------------
IF THE DRIVER REQUIREMENT BLOCKS YOU: BABERU + DIRECTML
-------------------------------------------------------------------------------
The Adrenalin floor below is the single biggest barrier to this path. If you
cannot or will not meet it, there is a lighter AMD-GPU option that has nothing to
do with ROCm: the optional Baberu OCR model runs on DirectML (DX12), which needs
only a normal display driver.

    setup-cpu.bat   (once)      then   run-cpu.bat      then pick Model: Baberu OCR

The server no longer needs the ROCm env just to notice your card: when torch
reports no GPU it reads the display adapter from the registry and installs
onnxruntime-directml anyway. Measured on an RX 7900 XTX, per page: the Baberu
recognizer takes ~525 ms on DirectML against ~2,030 ms on the CPU runtime
(~3.9x). Caveat: only the recognizer moves. The text DETECTOR is PyTorch, so
without ROCm it stays on the CPU (~0.1 s/page with ROCm, ~0.3-0.9 s/page without,
depending on the torch build), and the default Manga OCR model is pure PyTorch
and still needs this ROCm path for GPU work.

-------------------------------------------------------------------------------
PREREQUISITES
-------------------------------------------------------------------------------
- A ROCm-supported AMD GPU. Developed/tested on the Radeon RX 7900 XTX (gfx1100);
  other RDNA3-class cards on AMD's Windows-ROCm support list should work.
- AMD Adrenalin driver new enough for the ROCm release you install (>= 26.2.2 for
  ROCm 7.2.1 on Windows).
- Python 3.12 for the GPU env (AMD's ROCm wheels are cp312-only). You do NOT need
  to install it system-wide: setup-rocm-windows.ps1 downloads a standalone
  CPython 3.12 into .python312\, so your system Python can stay whatever it is.

-------------------------------------------------------------------------------
HOW TO USE
-------------------------------------------------------------------------------
1. Double-click run-gpu.bat (or run it from a terminal).
2. Wait for "BatchedMangaPageOcr ready (device=cuda:0, ...)". The FIRST start
   after a reboot/driver update pauses ~30s compiling ROCm kernels.
3. Don't run run-gpu.bat and run-cpu.bat at once — they both bind 8766.
   To check which build is live: open http://127.0.0.1:8766/health ->
   "device":"cuda:0" (GPU) or "cpu".

Fallback: run-cpu.bat runs on CPU. It prefers the dedicated CPU env (.venv), but
if you only built the ROCm env it reuses .venv-rocm with FORCE_CPU=1 -- so you can
force CPU without a second install. (You can also do it by hand:
In Command Prompt: set FORCE_CPU=1 & .venv-rocm\Scripts\python.exe server/ocr_server.py
In PowerShell: $env:FORCE_CPU = "1"; & .\.venv-rocm\Scripts\python.exe server/ocr_server.py)

  PERFORMANCE WARNING: CPU mode on the ROCm env is ~10-18x SLOWER than a proper
  CPU install. AMD's ROCm torch wheel does CPU math with OpenBLAS (BLAS_INFO=open),
  whereas the PyPI CPU wheel uses Intel MKL. OCR is matmul-bound (ViT + transformer
  decoder), so on the ROCm build's CPU path a page that takes ~10s on the MKL CPU
  wheel can take a few minutes. Measured on this repo: a 1024x1024 matmul was
  ~1470ms on the ROCm-CPU path vs ~82ms on the MKL CPU wheel (same 8-core CPU);
  it's a kernel-quality gap, not threads, so no OPENBLAS_NUM_THREADS setting closes
  it. The ROCm env exists for the GPU (run-gpu.bat); if you actually want CPU,
  run setup-cpu.bat once to build .venv with the fast MKL torch -- run-cpu.bat then
  prefers it automatically. run-cpu.bat prints this same warning when it falls back
  to .venv-rocm.

-------------------------------------------------------------------------------
WHAT setup-rocm-windows.ps1 DOES (and how to update versions)
-------------------------------------------------------------------------------
The installer automates the steps below. You normally just run it. The details
matter only if a download 404s (AMD's wheel filenames change every ROCm release)
or you want to upgrade ROCm — in which case edit the version variables at the TOP
of setup-rocm-windows.ps1. Get current URLs from AMD's "PyTorch via PIP
(Windows)" page:
  https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html

The steps it performs:
  1. Download a standalone "install_only" CPython 3.12 build (from
     github.com/astral-sh/python-build-standalone) and extract to .python312\.
  2. Create the venv:            .python312\python.exe -m venv .venv-rocm
  3. Install the ROCm SDK + PyTorch wheels into .venv-rocm, from
     repo.radeon.com/rocm/windows/rocm-rel-<ver>/ :
         rocm_sdk_core-*.whl rocm_sdk_devel-*.whl rocm_sdk_libraries_custom-*.whl
         rocm-<ver>.tar.gz   (the 'rocm' meta-package torch depends on; sdist,
                              not a wheel -- torch's Requires-Dist is
                              rocm[libraries]==<ver>, so this must be present or
                              pip errors with "No matching distribution found for
                              rocm==<ver>")
         torch-<ver>+rocm<ver>-cp312-cp312-win_amd64.whl
         torchvision-<ver>+rocm<ver>-cp312-cp312-win_amd64.whl
  4. Install the app deps (requirements.txt), pinning torch so pip can't
     replace the ROCm build with a CPU one from PyPI.
  5. Verify torch sees the GPU:
         python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
         -> True  <your AMD GPU>

If a wheel URL fails, you can also download the .whl files by hand and drop them
in a folder named rocm-wheels\ next to the script — it will use local files if
present (see the header comment in setup-rocm-windows.ps1).

-------------------------------------------------------------------------------
TROUBLESHOOTING
-------------------------------------------------------------------------------
- torch.cuda.is_available() False: confirm the Adrenalin driver is new enough,
  reboot after a driver update, and that the venv Python is 3.12 (wheels are
  cp312).
- "not a supported wheel" / wrong arch: the cpXYZ tag must match the venv Python
  (cp312), and the wheel must be win_amd64.
- Download 404s: AMD moved/renamed the wheels for a new ROCm release — update the
  URLs at the top of setup-rocm-windows.ps1 (see section above).
- "No matching distribution found for rocm==<ver>": the 'rocm' meta-package
  (rocm-<ver>.tar.gz) wasn't installed before torch, so pip tried PyPI and found
  an unrelated 'rocm' package. Make sure rocm-<ver>.tar.gz is in the $RocmSdk list
  at the top of setup-rocm-windows.ps1 (it is by default).
- First OCR very slow then fast: expected — ROCm/MIOpen JIT-compiles kernels on
  first use, then caches them to disk.
- Perf inconsistent / lower than expected: recent Windows-ROCm builds have some
  reported variance; make sure OCR_BATCH_SIZE is high (48) and nothing else is
  hammering the GPU (rocm-smi to check load).
- Weird OCR text: unrelated to the GPU — the batched pipeline is byte-identical
  to CPU. Check detection/orientation, not the device.

-------------------------------------------------------------------------------
ALTERNATIVE: WSL2 + ROCm
-------------------------------------------------------------------------------
Before AMD shipped native-Windows ROCm PyTorch, the only real-GPU path was
WSL2 + ROCm (Linux in a lightweight VM). It still works and the code is identical
(ROCm = device "cuda"), but it needs an admin `wsl --install` + reboot and a
Linux ROCm install, so the native-Windows path above is simpler. If you want it:
setup-rocm-wsl.sh + requirements.txt automate the in-WSL install; run
server/ocr_server.py inside WSL (localhost is forwarded, so 127.0.0.1:8766 still works
in the browser). Read the comments at the top of setup-rocm-wsl.sh first — it
also has editable version URLs.
===============================================================================
