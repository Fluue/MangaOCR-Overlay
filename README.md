# MangaOCR-Overlay

> Read Japanese manga in your browser and look words up with
> [Yomitan](https://github.com/yomidevs/yomitan) as if the art were normal,
> selectable web text.

![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Platform: Windows](https://img.shields.io/badge/platform-Windows-0078D6)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB)
![Runs locally](https://img.shields.io/badge/network-127.0.0.1%20only-brightgreen)

A Tampermonkey userscript grabs the manga page image, sends it to a small local
Python OCR server, gets back text + bounding boxes, and draws invisible,
selectable text boxes on top of the page. Hover a box and Yomitan pops up just
like on any normal web page.

```
 browser page image  ->  userscript  ->  POST /ocr  ->  Python server
                                                          (detect + OCR)
      overlay boxes  <-  userscript  <-  JSON items  <-  back to browser
```

The default OCR uses [mokuro](https://github.com/kha-white/mokuro)'s trained
text-block detector with [manga-ocr](https://github.com/kha-white/manga-ocr) to
find and read Japanese text. An optional second OCR model; "Baberu" is selectable from the
panel.

Everything runs locally. Image bytes go only to `127.0.0.1:8766`; nothing is
uploaded anywhere.

---

##  Features

- **Selectable overlay** invisible text boxes so Yomitan (and normal
  text selection) work.
- **Two scripts** one tuned for `mangafire.to`, one universal script for any
  site that serves plain `<img>` pages.
- **CPU or GPU** should work on any PC on CPU; optionally ~5–6× faster on an NVIDIA
  (CUDA) or AMD (ROCm) GPU.
- **Two OCR models** use the default Manga OCR, or try optional Baberu OCR from
  the panel.
- **No manual Python setup** the setup script installs a project-local Python
  3.12 if you don't have one, and all dependencies. Model weights download
  themselves on first run.

---

## Examples:





https://github.com/user-attachments/assets/c56a3399-0562-49a8-817e-3100b7612f4d






Usable with Yomitan:

![Yomitan dictionary usage (お荷物 → luggage)](docs/example-yomitan.png)

OCR overlay:

![OCR overlay boxes drawn over a manga page](docs/example-overlay.png)

Outline toggle:

![Outlines disabled](docs/example-outlines-disabled.png)

---

## Before you start (one-time)

You need a Chromium or Firefox-based browser with two extensions:

1. **[Tampermonkey](https://www.tampermonkey.net/)** runs the userscript.
2. **[Yomitan](https://github.com/yomidevs/yomitan)** the pop-up dictionary.
   After installing it, import at least one Japanese→(your language) dictionary
   in Yomitan's settings, or pop-ups will be empty.

That's the only thing you install by hand. Everything on the Python side is
automated by the setup script in Step 2.

---

## Installation

### Step 1 Get the project

Click **`Code ▸ Download ZIP`** at the top of this page, then extract it to a
folder you'll keep (e.g. `C:\MangaOCR-Overlay`).

### Step 2 Download dependencies and run

From the extracted folder choose which .bat installer depending on your GPU, or lack thereof:

<details>
<summary><b>NVIDIA (CUDA)</b></summary>

```bat
setup-cuda.bat     ::  one-time: creates .venv-cuda with a CUDA build of PyTorch
run-gpu.bat        ::  start the server on the GPU
```

If PyTorch doesn't see your card, edit the `CUDA_INDEX` line at the top of
`setup-cuda.bat` to match your driver (e.g. `cu121`, `cu126`; options at
<https://pytorch.org/get-started/locally/>).

> The CUDA and AMD paths share the exact same device-detection code, and that
> path is exercised in testing via ROCm (which PyTorch also reports as `"cuda"`).
> The CUDA installer is a standard PyTorch CUDA install but hasn't been
> tested on real NVIDIA hardware. Reports/PRs welcome.

</details>

<details>
<summary><b>AMD (ROCm)</b></summary>

```powershell
powershell -ExecutionPolicy Bypass -File .\setup-rocm-windows.ps1
run-gpu.bat
```

Requires an AMD Adrenalin driver new enough for the ROCm release (26.2.2 or newer for
ROCm 7.2.1).

**Full runbook, benchmarks, and troubleshooting: [`README-ROCM.txt`](README-ROCM.txt).**

A Linux path for AMD GPUs also exists `setup-rocm-wsl.sh` (WSL2 + Ubuntu).
It's untested, so treat it as a starting point and expect to update the ROCm
version URLs inside it.

> ⚠️ Note: `run-cpu.bat` can reuse an AMD ROCm env for CPU mode, but AMD's ROCm
> torch build does CPU math with OpenBLAS and is **~10–18× slower** than a real
> CPU install. For fast CPU, run `setup-cpu.bat`. (`run-cpu.bat` warns you about
> this if it falls back to the ROCm env.)

</details>

<details>
<summary><b>AMD without ROCm (Baberu OCR only)</b></summary>

If the Adrenalin requirement above is a blocker, you can still put your AMD card
to work: **Baberu OCR** runs through DirectML, which needs nothing but a DX12
driver — no ROCm wheels, no driver floor.

```bat
setup-cpu.bat
run-cpu.bat
```

Then pick **Model: Baberu OCR** in the panel. The server finds the card by
reading the display adapter (not by asking PyTorch), installs
`onnxruntime-directml`, and runs the recognizer on the GPU. "Test server" in the
panel reports what it actually bound, e.g. `device cpu, Baberu GPU (DirectML)`.

Measured on an RX 7900 XTX, per page: the Baberu recognizer takes **~525 ms on
DirectML vs ~2,030 ms on the CPU runtime (~3.9×)**. The text *detector* is
PyTorch, so in this env it stays on the CPU (~0.3–0.9 s/page) — this speeds up
the recognizer only, and only for Baberu. The default Manga OCR model is pure
PyTorch and still needs CUDA/ROCm for the GPU.

</details>

<details>
<summary><b>CPU</b></summary>

```bat
setup-cpu.bat      ::  run once, builds the environment and installs everything
run-cpu.bat        ::  start the server on http://127.0.0.1:8766
```


Just double-click each `.bat` (or run it from a terminal).

- **`setup-cpu.bat`** is a one-time step. It finds Python 3.12 or downloads a
  project-local copy, creates `.venv`, and installs the Python packages.
- **`run-cpu.bat`** starts the server. The very first launch downloads the OCR
  model weights (a few hundred MB), so wait until you see a line like
  `BatchedMangaPageOcr ready (device=cpu, ...)`. Leave this window open while you
  read, it *is* the server.
  
</details>

---

### Step 3 Install the userscript

Pick the script for the site you read:

| Site | Script |
|------|--------|
| `mangafire.to` | `MangaFireOCR.user.js` |
| Any other site that serves plain `<img>` manga pages | `MangaOCR.user.js` |

To install one: open the Tampermonkey dashboard, then drag the `.user.js`
file from the extracted folder onto it and click **Install**. *(Alternative:
Tampermonkey ▸ Create a new script, delete the template, paste the file's
contents, and press Ctrl+S.)*

> **Don't run both scripts on the same site.** The universal `MangaOCR.user.js`
> ships with an empty whitelist and stays dormant until you add the current
> site: open its panel with **Ctrl+Shift+Y** and click **"Add current site"**.

### Step 4 Read and look up

1. Open a manga chapter.
2. Click **"OCR visible page(s) now"** (or press **Ctrl+Shift+O**), or enable
   auto-OCR from the panel.
3. Hover the dashed boxes → **Yomitan** pops up. Select text as normal.

---

### Optional: Baberu OCR

Choose **Model: Baberu OCR** beside the OCR button. The first selection
opens a confirmation dialog; accepting it downloads the ~121 MB model. 
It runs with no separate installer or server restart needed.

The server also picks its runtime automatically — CUDA on NVIDIA, DirectML on any
DX12 GPU (including AMD **without** ROCm), CPU otherwise — and falls back to CPU
if that runtime will not start. Override with the `BABERU_PROVIDER` environment
variable (`cpu` / `cuda` / `directml`).

---

## Responsible use

This is a personal reading aid. Respect each website's terms and copyright.

## License & credits

Released under the **MIT License** (see [`LICENSE`](LICENSE)).

The mangafire tile-descramble algorithm is derived from the Apache-2.0-licensed
Tachiyomi/Mihon MangaFire extension
([keiyoushi/extensions-source](https://github.com/keiyoushi/extensions-source))
attributed in [`NOTICE`](NOTICE). Detection/OCR is powered by
[mokuro](https://github.com/kha-white/mokuro),
[manga-ocr](https://github.com/kha-white/manga-ocr), or [Baberu OCR](https://huggingface.co/genshiai-daichi/baberu-ocr), and comic-text-detector
weights from
[manga-image-translator](https://github.com/zyddnys/manga-image-translator), each
installed/downloaded separately under its own license.
