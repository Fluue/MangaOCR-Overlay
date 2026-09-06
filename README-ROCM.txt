===============================================================================
RUNNING THE OCR SERVER ON AN AMD GPU (ROCm)
===============================================================================

READ THIS FIRST: ON AN AMD CARD YOU PROBABLY DO NOT WANT THIS ANY MORE.

Since the default pipeline moved to ONNX Runtime end to end, covering the
detector in server/onnx_detector.py and the Baberu recognizer in
server/baberu_ocr.py, an AMD GPU is reached through DirectML, which needs only a
normal DX12 display driver. That path is FASTER overall (502 vs ~572 ms/page)
and skips every prerequisite below:

    run.bat      (that is the whole install and launch)

ROCm now buys exactly one thing: it puts the MANGA OCR alternate on the GPU.
Manga OCR is pure PyTorch, and on Manga109-v2026 it scores below the default
Baberu recognizer anyway, so this is worth installing only if you specifically
want that model accelerated. Everything below still works and is still
maintained, and it is simply no longer the recommended AMD setup.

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
THE ROCm-FREE PATH, IN FULL
-------------------------------------------------------------------------------
    run.bat    (that is the whole install and launch)

run.bat installs onnxruntime-directml, and the server puts BOTH stages on
the GPU with no further configuration. Confirm it at 127.0.0.1:8766/health:
"detector" should read onnx:DmlExecutionProvider, and models."baberu-ocr".
active_provider should read DmlExecutionProvider.

Measured on an RX 7900 XTX over 27 real pages:
    detector, ONNX + DirectML         129 ms/page   (torch + ROCm: 104)
    Baberu recognizer, DirectML       353 ms/page
    end to end, no ROCm               502 ms/page   (old ROCm default: ~572)

The caveat this section used to carry, "only the recognizer moves, the detector
stays on the CPU", NO LONGER APPLIES. The detector's ONNX export is the same
weights from the same upstream release as the .pt mokuro downloads, and returns
identical blocks (verified 110/110 at IoU>0.7), so it runs on DirectML too. The
only component still tied to torch is the Manga OCR alternate.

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
3. Don't run run-gpu.bat and run.bat at once, since they both bind 8766.
   To check which build is live: open http://127.0.0.1:8766/health ->
   "device":"cuda:0" (GPU) or "cpu".

Fallback: run.bat builds and runs its own env (.venv), which is the ONNX
pipeline and needs none of this. To force plain CPU on the ROCm env instead,
without a second install:
In Command Prompt: set FORCE_CPU=1 & .venv-rocm\Scripts\python.exe server/ocr_server.py
In PowerShell: $env:FORCE_CPU = "1"; & .\.venv-rocm\Scripts\python.exe server/ocr_server.py

  PERFORMANCE WARNING: CPU mode on the ROCm env is ~10-18x SLOWER than a proper
  CPU install. AMD's ROCm torch wheel does CPU math with OpenBLAS (BLAS_INFO=open),
  whereas the PyPI CPU wheel uses Intel MKL. OCR is matmul-bound (ViT + transformer
  decoder), so on the ROCm build's CPU path a page that takes ~10s on the MKL CPU
  wheel can take a few minutes. Measured on this repo: a 1024x1024 matmul was
  ~1470ms on the ROCm-CPU path vs ~82ms on the MKL CPU wheel (same 8-core CPU);
  the gap is in kernel quality, so no OPENBLAS_NUM_THREADS setting closes
  it. The ROCm env exists for the GPU (run-gpu.bat); if you actually want CPU,
  run run.bat, which builds .venv with the fast MKL torch.

-------------------------------------------------------------------------------
WHAT setup-rocm-windows.ps1 DOES (and how to update versions)
-------------------------------------------------------------------------------
The installer automates the steps below. You normally just run it. The details
matter only if a download 404s (AMD's wheel filenames change every ROCm release)
or you want to upgrade ROCm, in which case edit the version variables at the TOP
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
                              not a wheel, and torch's Requires-Dist is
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
in a folder named rocm-wheels\ next to the script. It will use local files if
present (see the header comment in setup-rocm-windows.ps1).

-------------------------------------------------------------------------------
TROUBLESHOOTING
-------------------------------------------------------------------------------
- torch.cuda.is_available() False: confirm the Adrenalin driver is new enough,
  reboot after a driver update, and that the venv Python is 3.12 (wheels are
  cp312).
- "not a supported wheel" / wrong arch: the cpXYZ tag must match the venv Python
  (cp312), and the wheel must be win_amd64.
- Download 404s: AMD moved/renamed the wheels for a new ROCm release. Update the
  URLs at the top of setup-rocm-windows.ps1 (see section above).
- "No matching distribution found for rocm==<ver>": the 'rocm' meta-package
  (rocm-<ver>.tar.gz) wasn't installed before torch, so pip tried PyPI and found
  an unrelated 'rocm' package. Make sure rocm-<ver>.tar.gz is in the $RocmSdk list
  at the top of setup-rocm-windows.ps1 (it is by default).
- First OCR very slow then fast: expected, because ROCm/MIOpen JIT-compiles on
  first use, then caches them to disk.
- Perf inconsistent / lower than expected: recent Windows-ROCm builds have some
  reported variance; make sure OCR_BATCH_SIZE is high (48) and nothing else is
  hammering the GPU (rocm-smi to check load).
- Weird OCR text: unrelated to the GPU, since the batched pipeline is identical
  to CPU. Check detection and orientation before suspecting the device.

-------------------------------------------------------------------------------
ALTERNATIVE: WSL2 + ROCm
-------------------------------------------------------------------------------
Before AMD shipped native-Windows ROCm PyTorch, the only real-GPU path was
WSL2 + ROCm (Linux in a lightweight VM). It still works and the code is identical
(ROCm = device "cuda"), but it needs an admin `wsl --install` + reboot and a
Linux ROCm install, so the native-Windows path above is simpler. If you want it:
setup-rocm-wsl.sh + requirements.txt automate the in-WSL install; run
server/ocr_server.py inside WSL (localhost is forwarded, so 127.0.0.1:8766 still works
in the browser). Read the comments at the top of setup-rocm-wsl.sh first, as it
also has editable version URLs.
===============================================================================
