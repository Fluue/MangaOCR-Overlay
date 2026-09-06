# MangaOCR-Overlay

Read Japanese manga in your browser and look words up with
[Yomitan](https://github.com/yomidevs/yomitan), as if the art were normal
selectable text.

![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Platform: Windows](https://img.shields.io/badge/platform-Windows-0078D6)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB)
![Runs locally](https://img.shields.io/badge/network-127.0.0.1%20only-brightgreen)

A browser add-on sends the manga page to a small program running on your own PC.
That program finds the Japanese text and sends back where each line sits. The
add-on then lays invisible, selectable text on top of the picture, so you can
hover a speech bubble and get a dictionary pop-up.

Everything stays on your computer. Nothing is uploaded anywhere.

## Examples

https://github.com/user-attachments/assets/c56a3399-0562-49a8-817e-3100b7612f4d

Looking a word up with Yomitan:

![Yomitan dictionary usage](docs/example-yomitan.png)

The text boxes drawn over a page:

![OCR overlay boxes drawn over a manga page](docs/example-overlay.png)

The same page with the outlines turned off:

![Outlines disabled](docs/example-outlines-disabled.png)

## What you need first

Two browser extensions, in Chrome, Edge, or Firefox:

1. **[Tampermonkey](https://www.tampermonkey.net/)**, which runs the add-on.
2. **[Yomitan](https://github.com/yomidevs/yomitan)**, the pop-up dictionary.
   Open its settings afterwards and import a Japanese dictionary, or the pop-ups
   will come up empty.

Those are the only things you install by hand. `run.bat` handles the rest,
including Python.

## Installing

### Step 1: get the files

Click **Code**, then **Download ZIP**, at the top of this page. Extract it
somewhere you plan to keep it, such as `C:\MangaOCR-Overlay`.

### Step 2: start the program

Double-click **`run.bat`** and leave that window open while you read,
because it is the program doing the work. The first launch installs what it
needs and downloads about 300 MB of language files, so give it a few minutes.
Later launches start straight away.

It uses your graphics card if you have one, which almost every PC does. Any
reasonably modern AMD, Intel, or NVIDIA card works with the display driver you
already have.

### Step 3: install the browser add-on

Pick the one for the site you read:

| Site | File |
|------|------|
| `mangafire.to` | `MangaFireOCR.user.js` |
| Any other site with plain manga page images | `MangaOCR.user.js` |

Open the Tampermonkey dashboard, drag that file onto it, and click **Install**.

Only install one of them per site. `MangaOCR.user.js` stays asleep until you
allow a site: press **Ctrl+Shift+Y** to open its panel and click
**Add current site**.

### Step 4: read

1. Open a manga chapter.
2. Press **Ctrl+Shift+O**, or click **OCR visible page(s) now**. You can also
   turn on automatic scanning in the panel.
3. Hover a speech bubble. Yomitan pops up, and you can select the text normally.

## Changing the OCR model

The default is **Baberu OCR**, which downloads itself the first time you start
the server. It reads manga more accurately than the older **manga-ocr**, and it
handles Chinese and English as well.

## Responsible use

This is a personal reading aid. Please respect each site's terms and copyright.

## License and credits

Released under the **MIT License**. See [`LICENSE`](LICENSE).

The mangafire tile-descramble code comes from the Apache-2.0 licensed
Tachiyomi/Mihon MangaFire extension
([keiyoushi/extensions-source](https://github.com/keiyoushi/extensions-source)),
credited in [`NOTICE`](NOTICE). Text finding and reading are powered by
[mokuro](https://github.com/kha-white/mokuro),
[manga-ocr](https://github.com/kha-white/manga-ocr),
[Baberu OCR](https://huggingface.co/genshiai-daichi/baberu-ocr), and
comic-text-detector weights from
[manga-image-translator](https://github.com/zyddnys/manga-image-translator).
Each is downloaded separately under its own license.
