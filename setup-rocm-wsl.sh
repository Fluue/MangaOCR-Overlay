#!/usr/bin/env bash
# =============================================================================
# setup-rocm-wsl.sh — set up the MangaOCR server on an AMD GPU via WSL2 + ROCm.
#
# RUN THIS INSIDE your WSL Ubuntu distro (NOT in Windows PowerShell), after you
# have already done the Windows-side admin steps in README-ROCM.txt:
#     wsl --install -d Ubuntu-24.04   (admin) + reboot.
#
# It is idempotent-ish and stops on the first error. It will use `sudo` for the
# system ROCm install, so it will prompt for your WSL password.
#
# What it does:
#   1. installs OS prereqs
#   2. installs the AMD WSL driver stack + ROCm runtime (amdgpu-install)
#   3. creates a Python venv and installs AMD's ROCm PyTorch wheels
#   4. installs the app deps (requirements.txt)
#   5. verifies the GPU is visible to torch
# Then you start the server with the printed command.
# =============================================================================
set -euo pipefail

# ---- EDIT THESE to the current versions from the AMD docs --------------------
# "Install Radeon software for WSL with ROCm":
#   https://rocm.docs.amd.com/projects/radeon/en/latest/docs/install/wsl/install-radeon.html
# "Install PyTorch for ROCm (WSL)":
#   https://rocm.docs.amd.com/projects/radeon/en/latest/docs/install/wsl/install-pytorch.html
# The example below matches ROCm 6.4.2 + Ubuntu 24.04 (noble) + Python 3.12.
# IMPORTANT: the torch/vision wheel filenames carry a git hash and a cpXYZ tag
# that MUST match your venv's Python (Ubuntu 24.04 => cp312, 22.04 => cp310).
# Copy the exact current URLs from the install-pytorch page above.
AMDGPU_INSTALL_DEB_URL="https://repo.radeon.com/amdgpu-install/6.4.2.1/ubuntu/noble/amdgpu-install_6.4.60402-1_all.deb"
TORCH_WHL_URL="https://repo.radeon.com/rocm/manylinux/rocm-rel-6.4.2/torch-2.6.0+rocm6.4.2.git76481f7c-cp312-cp312-linux_x86_64.whl"
TORCHVISION_WHL_URL="https://repo.radeon.com/rocm/manylinux/rocm-rel-6.4.2/torchvision-0.21.0+rocm6.4.2.git4040d51f-cp312-cp312-linux_x86_64.whl"
# -----------------------------------------------------------------------------

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$SCRIPT_DIR}"
VENV_DIR="${VENV_DIR:-$HOME/mangaocr-rocm}"           # keep the venv on the Linux fs (fast)

say() { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }

[ -e /dev/dxg ] || { echo "ERROR: /dev/dxg missing — GPU passthrough not active. Update the AMD Adrenalin driver on Windows and make sure you're on WSL2 (wsl --version)."; exit 1; }
[ -d "$PROJECT_DIR" ] || { echo "ERROR: project not found at $PROJECT_DIR (set PROJECT_DIR=...)."; exit 1; }

say "1/5  OS prerequisites"
sudo apt update
sudo apt install -y python3-venv python3-pip wget libgl1 libglib2.0-0   # libgl1/glib: opencv runtime

say "2/5  AMD WSL driver stack + ROCm runtime"
if ! command -v rocminfo >/dev/null 2>&1; then
    tmp_deb="$(mktemp --suffix=.deb)"
    wget -O "$tmp_deb" "$AMDGPU_INSTALL_DEB_URL"
    sudo apt install -y "$tmp_deb"
    rm -f "$tmp_deb"
    # WSL usecase pulls the WSL-specific runtime; --no-dkms because WSL uses the
    # Windows kernel driver, not a Linux DKMS module.
    sudo amdgpu-install -y --usecase=wsl,rocm --no-dkms
else
    echo "rocminfo already present — skipping amdgpu-install."
fi
# add yourself to the render/video groups (needed to access the GPU)
sudo usermod -aG render,video "$USER" || true

say "GPU as seen by ROCm (expect gfx1100 for the 7900 XTX):"
rocminfo 2>/dev/null | grep -E "Name:|gfx" | head -n 20 || echo "(rocminfo produced no output — see troubleshooting in README-ROCM.txt)"

say "3/5  Python venv + AMD ROCm PyTorch wheels"
if [ ! -x "$VENV_DIR/bin/python" ]; then
    python3 -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip wheel
echo "venv python: $(python --version)  ->  wheels MUST be the matching cpXYZ tag"
pip install "$TORCH_WHL_URL" "$TORCHVISION_WHL_URL"

say "4/5  App dependencies (torch already satisfied by the ROCm wheels)"
# Pin the ROCm torch we just installed so a transitive dependency can't make pip
# pull a CPU torch from PyPI and clobber the GPU build.
torch_constraint="$(mktemp)"
printf 'torch==%s\n' "$(python -c 'import torch; print(torch.__version__)')" > "$torch_constraint"
pip install -c "$torch_constraint" -r "$PROJECT_DIR/requirements.txt"
rm -f "$torch_constraint"

say "5/5  Verify torch sees the GPU"
python - <<'PY'
import torch
print("torch:", torch.__version__)
ok = torch.cuda.is_available()           # ROCm reports through the CUDA API
print("torch.cuda.is_available():", ok)
if ok:
    print("device 0:", torch.cuda.get_device_name(0))
    x = torch.rand(2048, 2048, device="cuda"); print("matmul ok:", bool((x @ x).sum().isfinite()))
else:
    raise SystemExit("GPU NOT visible to torch — see troubleshooting in README-ROCM.txt")
PY

say "Setup complete — start the GPU server (from this WSL shell) with:"
cat <<EOF

    source "$VENV_DIR/bin/activate"
    cd "$PROJECT_DIR"
    OCR_BATCH_SIZE=48 python ocr_server.py        # 8766 = what the userscripts target

The log should read: BatchedMangaPageOcr ready (device=cuda, ...).
The browser still hits 127.0.0.1:8766 — WSL2 forwards localhost, so neither
userscript changes. Stop the Windows CPU server first so they don't both grab 8766
(or test side by side with PORT=8799 here).
EOF
