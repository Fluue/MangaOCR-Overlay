<#
===============================================================================
 setup-rocm-windows.ps1 -- build the AMD GPU OCR environment (.venv-rocm) on
 NATIVE Windows (no WSL). Mirrors the manual steps in README-ROCM.txt.

 WHAT IT DOES
   1. Ensures a standalone CPython 3.12 exists in .python312\ (the ROCm wheels
      are cp312-only; your system Python can stay whatever it is).
   2. Creates .venv-rocm from it.
   3. Installs AMD's ROCm SDK + PyTorch wheels (from repo.radeon.com).
   4. Installs the app dependencies (requirements.txt), pinning torch so
      pip can't replace the ROCm build with a CPU one.
   5. Verifies the GPU is visible to torch.

 PREREQUISITES (see README-ROCM.txt)
   - AMD Radeon (gfx1100 / 7900 XTX class) + Adrenalin driver >= 26.2.2.
   - Internet access to github.com (standalone Python) and repo.radeon.com.

 IMPORTANT: AMD's exact wheel filenames CHANGE with every ROCm release. The
 defaults below match ROCm 7.2.1 as documented in README-ROCM.txt. If they
 404, get the current URLs from AMD's "PyTorch via PIP (Windows)" page and edit
 the variables at the top of this script:
   https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html

 RUN (from this folder, in PowerShell):
   powershell -ExecutionPolicy Bypass -File .\setup-rocm-windows.ps1
===============================================================================
#>

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

# ---- EDIT THESE to current versions if the download URLs 404 -----------------
# AMD ROCm Windows wheels. Either paste direct URLs here, OR download the .whl /
# .tar.gz files by hand from the repo below and drop them into a folder named
# 'rocm-wheels' next to this script -- the script will use local files if present.
$RocmRepo = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/"
$RocmWheels = @(
    "torch-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl",
    "torchvision-0.24.1+rocm7.2.1-cp312-cp312-win_amd64.whl"
)
# ROCm SDK packages that must be installed BEFORE torch (filenames vary -- if the
# direct URLs don't resolve, download them into .\rocm-wheels\ and re-run).
# NOTE: torch's wheel declares  Requires-Dist: rocm[libraries]==7.2.1 , so the
# 'rocm' meta-package MUST be installed too -- without it pip falls back to PyPI,
# finds an unrelated 'rocm 0.1.0', and torch install dies with
# "No matching distribution found for rocm==7.2.1". AMD ships 'rocm' only as an
# sdist (.tar.gz), not a .whl, so it's listed with its real extension here:
$RocmSdk = @(
    "rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
    "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
    "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
    "rocm-7.2.1.tar.gz"
)
$TorchPin = "torch==2.9.1+rocm7.2.1"
# -----------------------------------------------------------------------------

function Say($msg) { Write-Host "`n== $msg" -ForegroundColor Cyan }
function Assert-NativeSuccess($action) {
    if ($LASTEXITCODE -ne 0) { throw "$action failed with exit code $LASTEXITCODE." }
}

$PyDir     = Join-Path $PSScriptRoot ".python312"
$PyExe     = Join-Path $PyDir "python.exe"
$VenvDir   = Join-Path $PSScriptRoot ".venv-rocm"
$VenvPy    = Join-Path $VenvDir "Scripts\python.exe"
$WheelDir  = Join-Path $PSScriptRoot "rocm-wheels"

# --- 1. Standalone Python 3.12 ------------------------------------------------
if (Test-Path $PyExe) {
    Say "Standalone Python already present: $PyExe"
} else {
    Say "1/5  Installing standalone CPython 3.12"
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "setup-python312.ps1")
    Assert-NativeSuccess "Installing standalone Python"
}
& $PyExe --version
Assert-NativeSuccess "Checking standalone Python"

# --- 2. venv ------------------------------------------------------------------
if (Test-Path $VenvPy) {
    Say "2/5  .venv-rocm already exists -- reusing it."
} else {
    Say "2/5  Creating .venv-rocm"
    & $PyExe -m venv $VenvDir
    Assert-NativeSuccess "Creating .venv-rocm"
}
& $VenvPy -m pip install --upgrade pip wheel
Assert-NativeSuccess "Upgrading pip"

# --- helper: resolve a wheel to a local path or a repo URL --------------------
function Resolve-Pkg($name) {
    $local = Join-Path $WheelDir $name
    if (Test-Path $local) { return $local }
    return ($RocmRepo + $name)
}

# --- 3. ROCm SDK + torch wheels ----------------------------------------------
Say "3/5  Installing ROCm SDK + PyTorch wheels"
Write-Host "     (if these 404, download them into .\rocm-wheels\ and re-run -- see header)"
$sdkArgs = $RocmSdk | ForEach-Object { Resolve-Pkg $_ }
& $VenvPy -m pip install --no-cache-dir @sdkArgs
Assert-NativeSuccess "Installing the ROCm SDK"
$torchArgs = $RocmWheels | ForEach-Object { Resolve-Pkg $_ }
& $VenvPy -m pip install --no-cache-dir @torchArgs
Assert-NativeSuccess "Installing ROCm PyTorch"

# --- 4. App deps (pin torch so pip keeps the ROCm build) ----------------------
Say "4/5  Installing app dependencies (requirements.txt)"
$constraint = Join-Path $env:TEMP "rocm-torch-constraint.txt"
Set-Content -Path $constraint -Value $TorchPin -Encoding ascii
& $VenvPy -m pip install -c $constraint -r requirements.txt
Assert-NativeSuccess "Installing app dependencies"

# --- 5. Verify ----------------------------------------------------------------
Say "5/5  Verifying torch sees the GPU"
& $VenvPy -c "import torch; ok=torch.cuda.is_available(); print('torch', torch.__version__, '| cuda available:', ok); print('device 0:', torch.cuda.get_device_name(0)) if ok else exit('GPU NOT visible -- see TROUBLESHOOTING in README-ROCM.txt')"
Assert-NativeSuccess "Verifying the GPU"

Write-Host "`nSetup complete. Start the GPU server with:  run-gpu.bat" -ForegroundColor Green
