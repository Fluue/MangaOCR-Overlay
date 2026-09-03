===============================================================================
MangaOCR-Overlay
Architecture & contributor notes
===============================================================================

This file is the deep-dive companion to README.md. README.md has the quick
setup; this file explains how the pieces fit together, why they are built the
way they are, and the non-obvious things worth knowing before changing the code.


WHAT THIS PROJECT IS
--------------------
A local pipeline that lets you read Japanese manga in the browser and look words
up with Yomitan. A Tampermonkey userscript grabs the manga page image, sends it
to a local Python OCR server, gets back text + bounding boxes, and draws
invisible, selectable text boxes on top of the page. You hover a box and Yomitan
pops up as if it were normal web text.

  browser page image  ->  userscript  ->  POST /ocr  ->  Python server
                                                            (detect + OCR)
       overlay boxes  <-  userscript  <-  JSON items  <-  back to browser

Everything runs locally: image bytes go only to 127.0.0.1:8766.


SETUP (short — see README.md for details)
-----------------------------------------
CPU:  run setup-cpu.bat once (creates .venv with Python 3.12, installs deps), then run-cpu.bat.
GPU:  NVIDIA — run setup-cuda.bat once, then run-gpu.bat.
      AMD    — run setup-rocm-windows.ps1 once, then run-gpu.bat (see README-ROCM.txt).
      AMD on Linux/WSL2 — setup-rocm-wsl.sh (Ubuntu only, untested; see README-ROCM.txt).
The OCR model weights (comic-text-detector ~ a few hundred MB + the manga-ocr
model) download automatically the FIRST time the server starts. Wait for the log
line "BatchedMangaPageOcr ready".

You may move the release folder, but Python virtual environments record absolute
paths. After moving it, rerun the matching setup script once; it detects the old
path and rebuilds only the local .venv/.venv-cuda/.venv-rocm environment. The
model-weight cache is separate and is not deleted.

Then install ONE userscript in Tampermonkey:
  - MangaOCR.user.js       for general sites that serve plain <img> pages
  - MangaFireOCR.user.js   for mangafire.to (needs special handling, see below)
Don't run both on the same site.

Manga OCR is the default model. Both panels also have a "Model" selector for
Baberu OCR. The first Baberu selection asks for confirmation, then the local
server downloads its model and matching runtime; no separate installer or server
restart is needed.


FILES
-----
server/ocr_server.py
    Flask server on 127.0.0.1:8766. Uses mokuro's MangaPageOcr (trained
    text-block detector) with Manga OCR by default, or optional Baberu OCR.
    Endpoints:
      GET  /health -> {"ok": true, "device": "cpu"/"cuda...", "ocr_batch_size",
                       model availability/install status, ...}
      POST /ocr    -> multipart form, field "image" (the page as PNG/JPEG bytes)
                       OR field "image_url" for the server to fetch itself, with
                       an optional "referer"; optional "model" is "manga-ocr"
                       (default) or "baberu-ocr"
                   -> {"ok": true, "ocr_width", "ocr_height",
                       "items":[{text,x,y,w,h,vertical,font_size,line_height,confidence}]}
      POST /models/baberu/install -> starts the one-time Baberu download/install.
    IMAGES THE BROWSER WILL NOT HAND OVER ("image_url"): rawlazy's CDN
    (p1.pubg-img.si:183) sends only its leaf certificate and omits the
    intermediate. A browser repairs that by fetching the issuer named in the
    certificate's Authority Information Access extension, so the page displays
    fine, but GM_xmlhttpRequest does not chase AIA and fails with a bare network
    error. The same host sends no CORS header either, so fetch() cannot read it
    and a canvas drawn from the <img> is tainted -- there is NO way to get those
    bytes in the page. So the userscript falls back to handing the server the
    URL, and fetch_image_url() downloads it here.
    On an SSL error that fetch retries once through repaired_ca_bundle(): connect
    unverified, read the leaf, pull the caIssuers URL straight out of the DER
    (ca_issuer_url -- a hand-rolled 10-byte OID scan, because "cryptography" is
    not a dependency), download the intermediate, and append it to certifi's
    roots. Hostname, expiry and signature checks all still apply to the retry.
    What is conceded is that the intermediate arrives over plain HTTP, exactly as
    it does for a browser, and is trusted on that basis; see todo.md.
    Downloads are capped at 64 MB and http(s) only. The endpoint will fetch any
    URL it is given, which is fine for a server bound to 127.0.0.1 but is the
    reason it should stay bound there.

    UNDECODABLE UPLOADS: mokuro reads pages with cv2.imread, which returns None
    for formats Pillow handles fine -- animated GIF above all. A loading spinner
    reaching /ocr therefore used to raise InvalidImage and answer HTTP 500. Now
    the first InvalidImage re-encodes the file through Pillow (flatten_for_opencv:
    first frame, RGB, PNG) and retries once, and only a file NO decoder can read
    is refused, as HTTP 415 with a plain message instead of a 500 traceback. The
    userscript's chrome filter should keep spinners away from here in the first
    place; this is the backstop for whatever it misses.
    Coordinates are in the *source image's* pixel space; x,y = top-left of the
    text block, w,h = its size, text uses "\n" between detected lines.
    confidence is currently null: mokuro/manga-ocr does not provide a calibrated
    per-block score, and the server never filters text by confidence.
    TALL IMAGES: some sites serve a whole chapter as ONE merged strip (rawlazy
    ships e.g. a single 1114x32000 JPEG holding 20 pages). The detector only ever
    sees a 1024px square, so such a strip would shrink to unreadable noise. Any
    image taller than 2.2x its width is therefore OCR'd in page-sized bands
    (band_bounds/ocr_in_bands) and each band's blocks are lifted back into strip
    coordinates. A cut is snapped to the flattest row near it -- on a merged
    strip that is the blank separator between two pages, so nothing is split. If
    no blank row exists (a webtoon-style continuous strip) the bands overlap
    ~6% instead and a block found twice in the seam is kept once, preferring the
    untruncated copy. The response shape is unchanged: one item list in
    source-image pixels.

server/baberu_ocr.py
    Local ONNX recognizer for the optional Baberu model. The first-use installer
    downloads it to .models/baberu-ocr and picks a runtime: CUDA on NVIDIA,
    DirectML on Windows, CPU otherwise.
    ROCm IS NEVER USED BY BABERU ON WINDOWS. DirectML is a separate DX12 stack,
    and it needs only a DX12 driver -- no ROCm wheels, no Adrenalin version
    floor. Runtime selection used to ask torch what hardware it saw, which meant
    an AMD card was invisible unless you had built the ROCm env; the ROCm install
    was acting purely as a GPU detector for a path that does not use it. Now,
    when torch reports no GPU, desired_baberu_runtime() falls back to
    dx12_gpu_adapter() (server/ocr_server.py), which reads the display adapter
    straight out of the registry and still picks DirectML. So Baberu runs on the
    GPU in the plain CPU env (.venv) too. If the session then fails to bind (no
    DX12 device, ancient driver) the server logs it and falls back to CPU.
    Set BABERU_PROVIDER to cpu/cuda/directml/migraphx/rocm to override the
    auto-choice. /health reports both what was requested ("provider") and what
    actually bound ("active_provider"); both panels show that in their
    "Test server" line. onnxruntime-migraphx and onnxruntime-rocm are Linux-only
    wheels, so those two branches are unreachable on Windows -- they are kept for
    the Linux/WSL path.

server/batched_ocr.py
    BatchedMangaPageOcr — a subclass of mokuro's MangaPageOcr that server/ocr_server.py
    uses instead of the stock class. Keeps mokuro's detector + line-splitting
    EXACTLY, but OCRs a page's line crops in batched manga-ocr generate() calls
    instead of one-at-a-time. Stock mokuro runs batch-size-1
    sequential decodes (dozens of tiny calls per page) which starve any backend;
    batching is ~2x faster on the OCR step (~1.35x end-to-end on CPU; detector
    time is unchanged) and produces byte-identical output. Device is auto-picked
    (cpu / CUDA / AMD-ROCm — see GPU NOTES). OCR_BATCH_SIZE env overrides the
    batch (default 16; raise it on a real GPU). Crops are width-bucketed before
    batching to reduce time short lines spend grouped with long ones.

MangaOCR.user.js
    The general-purpose userscript (@match *://*/*). Scans document.images on any
    site and overlays OCR. Works on sites that serve plain <img> pages. DOES NOT
    WORK on mangafire (see below) — use the dedicated script there.
    WHITELIST: with whitelist mode ON (default) the script is completely dormant
    on any non-whitelisted host — no panel, no scanning. The whitelist comes from
    two places, merged: a hardcoded GUI_WHITELIST array near the top of the script
    (edit + reload) and the GUI list ("Add current site" / the textarea). The
    shipped GUI_WHITELIST holds rawlazy.io. On a new site, use Tampermonkey's extension
    menu command "MangaOCR: open panel on this site" (or Ctrl+Shift+Y) to
    force-show the panel, then "Add current site". Turn whitelist mode OFF to
    run everywhere. Its Model selector chooses Manga OCR or Baberu OCR; cached
    results are kept separate for each model.
    Images are skipped as site chrome (logos, spinners, sidebar thumbnails, ad
    creatives) when they are small EITHER WAY: intrinsic size under 300px on an
    axis, or a laid-out box under minHostWidth/minHostHeight (240). Both tests are
    needed. rawlazy's loading spinner is a 512x512 GIF drawn at 30px, so intrinsic
    size alone passes it; its footer logo is 300x51, so the drawn size alone would
    pass that. The drawn-size test also has to close a hole in findHostElement:
    that function lets an image too small to host an overlay borrow a big
    ANCESTOR's box, which is exactly how a 30px spinner ended up looking like a
    page worth reading.
    EVERY AXIS IS JUDGED ALONE, and a zero means "not measured yet", not "small".
    This is the difference between the two things a first scan sees: <img
    width=30> whose GIF has not loaded measures 30x0 (chrome - the 30 is real),
    while a page image with no width/height attribute measures 0x0 (unknown, and
    the only case allowed on to the ancestor fallback). Testing width and height
    together instead sent rawlazy's spinner, summary art and footer logo to the
    server on every page load.
    Without this the whole OCR queue goes to decorations before it reaches the
    manga.
    IMAGE LOAD EVENTS RESCAN. A reader that appends <img>s carrying no width or
    height has no layout at all until they load: the pages measure 0x0 and their
    container has no height, so the first scan finds nothing to OCR (verified in
    headless Chrome against rawlazy's markup - 4 chrome images skipped, 4 page
    images "no visible host container"). "load" does not bubble, and an image
    finishing is not a DOM mutation, so the MutationObserver never sees it.
    activate() therefore also listens for "load" in the CAPTURE phase. Without it
    the page waits for an accidental rescan - which is what "it starts working
    again if I scroll to another page" was describing.

MangaFireOCR.user.js
    The mangafire.to-specific userscript. mangafire needs special handling
    (scrambled images + blocked devtools + JS-loaded pages, see below). Captures
    the reader's own page metadata, fetches the displayed image in page context
    (with a Tampermonkey-request fallback), descrambles it, then OCRs it via the
    same server.
    Has an on-page panel (bottom-right) that also acts as a page-URL "inspector".
    The panel can be dragged by its title bar and minimized (the ▁ button);
    position + collapsed state persist. It also has a "Cache:" dropdown — see
    OCR-RESULT CACHE below. Both userscripts share these panel features.
    "Show text-box outlines" is off by default. Turn it on only to inspect OCR
    regions; it does not alter OCR or the selectable text.
    MangaFire-only panel controls:
      - "Only Japanese (ja) chapters" (default ON): mangafire encodes the chapter
        language in the reader URL (/read/<slug>/<lang>/<chapter>, e.g. .../ja/...
        vs .../en/...). When on and the language isn't "ja", the whole pipeline
        stays dormant and the status reads "Idle — language is EN, not JA". OCRing
        an English scanlation with a Japanese-only model is pointless. Turn off to
        force-run on any language.
      - "Preload next N page(s)" (default 0/off): the /ajax/read response hands the
        script every page URL+offset for the whole chapter up front, so after
        OCRing the current page it warms the cache for the next N (fetch +
        descramble + OCR, no overlay) in the background. Flipping forward is then
        an instant cache hit. Needs Cache != off. This uses extra network and
        OCR capacity, so turn it on only when read-ahead is worth that cost.
        Queued preloads are cancelled when a visible page needs OCR; a preload
        already being processed by the local server is allowed to finish.
    It also has a hardcoded GUI_WHITELIST (= ["mangafire.to"]): the @match already
    limits it to mangafire, so this is just a safety net — nothing runs unless the
    host matches. Edit it only if mangafire moves domains.

server/descramble.py
    Standalone CLI to descramble one already-downloaded mangafire image:
        python server/descramble.py scrambled.jpg <offset> clean.jpg
    NOT part of the live pipeline — the userscript descrambles in-browser (in a
    canvas) automatically. This is a separate debugging/offline utility and the
    clearest reference implementation of the algorithm (see REFERENCE / NOTICE).

requirements.txt
    Shared app dependencies. GPU setup scripts install their matching PyTorch
    build first, then install this file.

setup-cpu.bat / run-cpu.bat
    setup-cpu.bat creates the CPU env (.venv, Python 3.12) and installs
    requirements.txt. run-cpu.bat starts the server on that env.
    You don't strictly need setup-cpu.bat if you already built a GPU env: every
    torch build (CPU/CUDA/ROCm) includes full CPU support, so run-cpu.bat falls
    back to .venv-cuda or .venv-rocm (with FORCE_CPU=1) when no dedicated .venv
    exists. setup-cpu.bat is still the right choice on a machine with no GPU — it
    installs the small CPU-only torch and needs no GPU hardware or driver.

run-gpu.bat
    The single GPU launcher for BOTH vendors. It auto-detects whichever GPU env
    you built — .venv-cuda (NVIDIA) or .venv-rocm (AMD) — and starts the server on
    it with OCR_BATCH_SIZE=48. Run the matching setup script first (below).

setup-cuda.bat  (NVIDIA)
    Creates .venv-cuda with a CUDA build of PyTorch (from PyTorch's official CUDA
    wheel index) plus the app deps. Needed because on Windows the PyPI torch wheel
    is CPU-only, so setup-cpu.bat would not use an NVIDIA card. The server code is
    identical (device "cuda") — only the env differs. Edit the CUDA_INDEX line in
    setup-cuda.bat if PyTorch doesn't see the card. Launch with run-gpu.bat.

setup-rocm-windows.ps1  (AMD) / README-ROCM.txt / setup-rocm-wsl.sh
    Builds the native-Windows ROCm env (.venv-rocm). setup-rocm-wsl.sh is the
    alternative WSL2 (Ubuntu) path, and is untested. Full details: README-ROCM.txt.
    Launch with run-gpu.bat. The CPU build is the default and needs none of this.


================================ HOW THINGS WORK ==============================

1. mangafire.to needs special handling in THREE ways (the whole reason the
   dedicated script exists):

   a) The reader page ships EMPTY. <div id="page-wrapper"></div> is filled by JS
      later. Page images come from an AJAX call to /ajax/read/volume (or
      /chapter) signed with a "vrf" token the site's obfuscated bundle generates.
      Calling that endpoint directly returns {"status":403,"Request is invalid"}.
      The script does NOT reverse or forge the vrf. It HOOKS fetch and
      XMLHttpRequest and reads the JSON response the page's OWN (already
      authenticated) call gets back. That JSON is: result.images = [[url, ?,
      offset], ...]. In other words it only ever sees what the logged-in browser
      already loaded for the user.

   b) The CDN images are TILE-SCRAMBLED when offset > 0. The userscript and
      server/descramble.py both reproduce the exact algorithm (verified to round-trip):
        PIECE_SIZE=200, MIN_SPLIT_COUNT=5
        pieceW = min(200, ceilDiv(width,5)); xMax = ceilDiv(width,pieceW)-1  (same for y)
        for each tile (x,y): copy from
          xSrc = pieceW * (x==xMax ? x : (xMax - x + offset) % xMax)
          ySrc = pieceH * (y==yMax ? y : (yMax - y + offset) % yMax)
      Edge tiles are not shuffled. NOTE: some volumes ship offset=0 (NOT
      scrambled). "It's not scrambled" does not mean the descrambler is broken —
      it means there was nothing to descramble. Keep the descramble code; other
      volumes DO use offset>0. This algorithm is derived from the open-source
      Tachiyomi/Mihon MangaFire extension (see REFERENCE / NOTICE).

   c) The site blocks F12/devtools (infinite reload). This only stops manual
      inspection; userscripts still run with full access. The MangaFire script's
      panel lists every captured page URL + offset precisely because devtools
      can't be opened to see them.

2. DETECTOR LIMITS. This release uses mokuro's trained detector because the
   earlier morphology-based detector was unreliable on art-heavy pages. Noisy
   art can still produce false positives. Tune mokuro parameters with sample
   pages before adding broad filters.

3. mokuro reads from a FILE PATH, not bytes/arrays (its imread(img_path)). The
   server writes each upload to a temp file and deletes it. That's intentional.

4. The /ocr response contract is shared by BOTH userscripts. If you change the
   JSON shape in server/ocr_server.py, update both userscripts' overlay parsers.

5. SERVER RESTARTS. An image that fails is marked "error" so a genuinely broken
   image is not retried on every scroll and mutation. The two userscripts tell a
   broken image apart from a missing server: a connection failure instead starts
   a /health poll every 4s, and the moment the server answers, every failed image
   is cleared and rescanned. Starting the .bat after the page is already open
   therefore works without reloading the tab.

6. WINDOWS CONSOLE + JAPANESE: printing Japanese to the terminal can throw
   UnicodeEncodeError (cp1252). That's a console artifact, NOT an OCR failure.
   The run-*.bat files set PYTHONIOENCODING=utf-8; set it yourself when testing
   from a bare shell, or write results to a UTF-8 file.


GPU NOTES (summary and full runbook in README-ROCM.txt)
-----------------------------------------------------
The device is auto-picked via torch.cuda.is_available(), so server/ocr_server.py +
server/batched_ocr.py run UNCHANGED on GPU. Two vendors:
  - NVIDIA: install a CUDA build of PyTorch (setup-cuda.bat / run-gpu.bat).
  - AMD: PyTorch exposes ROCm through the CUDA API too (device "cuda"), so the
    same code auto-picks the card on native Windows via ROCm, no WSL
    (setup-rocm-windows.ps1 / run-gpu.bat).
Both use the identical "cuda" device path — the AMD/ROCm path is the one
exercised in testing; the CUDA installer is standard but untested on real NVIDIA
hardware myself. The batching in server/batched_ocr.py is what makes any GPU pay
off (batch-size-1 starves it); run-gpu.bat sets OCR_BATCH_SIZE=48. It auto-picks
whichever GPU env you built (.venv-cuda or .venv-rocm), so the same launcher
serves both vendors. Set env FORCE_CPU=1 to force CPU even in a GPU env.

Representative timings (batched pipeline, one busy test page; hardware: Radeon
RX 7900 XTX + Core i7-10700K):
    CPU stock mokuro     ~14,200 ms/page
    CPU batched          ~10,150 ms/page
    GPU batched (ROCm)    ~1,807 ms/page   (~5.6x vs batched CPU)
Plus a one-time ~31s warmup at server start while ROCm compiles kernels (cached
to disk after). Your numbers will differ with hardware.

WHERE THE TIME ACTUALLY GOES (same hardware; 3 light pages, 35 line crops, so
the absolute numbers are lower than the busy page above -- the RATIOS are the
point). Both models share one detector and differ only in the recognizer:
    detector (shared)        ROCm GPU     ~104 ms/page
    detector (shared)        CPU          ~855 ms/page   (see caveat below)
    baberu recognizer        DirectML     ~525 ms/page   (~45 ms/crop)
    baberu recognizer        ORT CPU    ~2,032 ms/page   (~174 ms/crop)
    manga-ocr, whole page    ROCm GPU     ~468 ms/page   (~364 ms of it OCR)
So the shared detector is NOT the dominant cost -- for Baberu the recognizer is
~5x the detector on GPU. That is what makes the ROCm-free path worth having:
moving only the recognizer to DirectML is a ~3.9x win on the stage that matters,
even though the detector stays on the CPU there.
Caveat on the CPU rows: they were measured in the ROCm env, whose torch does CPU
math with OpenBLAS (~10-18x slower at these matmuls than the MKL CPU wheel), so
the CPU DETECTOR number is pessimistic and a real .venv will beat it. The two
Baberu rows are unaffected -- ONNX Runtime uses its own MLAS kernels, not torch.


OCR-RESULT CACHE (panel "Cache:" dropdown)
------------------------------------------
OCR is the slow step, so each page's result JSON can be cached and reused, keyed
by the image's source URL, selected OCR model, and an OCR-cache version (for
mangafire the URL is the scrambled CDN URL). A userscript update changes that
version, so persistent results from an older script are not reused. Three modes:
  off         - never cache; every view re-runs the full pipeline.
  session     - in-memory only (default). Flipping back/forward between pages in
                the same tab reuses results instantly; cleared on reload/close.
  persistent  - also written to Tampermonkey storage (GM_setValue), so re-reading
                a chapter later (even after a browser restart) skips fetch +
                descramble + OCR. Capped at 600 entries or 12 MiB; oldest writes
                are evicted. Changing the selected model automatically uses a
                separate cache; other server-side OCR changes still require a
                cache clear.
On a cache hit the overlay is rebuilt directly from the stored boxes (no server
call). "Clear OCR cache" empties both tiers. If you change how a page is OCR'd
you may want to Clear cache first. Stale overlays from a swapped-out or hidden
page are pruned automatically on the next scan / "OCR now".


HOW THE OVERLAY MATH WORKS (so boxes land in the right place)
-------------------------------------------------------------
The server returns boxes in source-image pixels (ocr_width x ocr_height). The
userscript figures out where the image is actually drawn on screen (letterboxed
inside the image element via displayRectFor) and scales boxes by
displayWidth/ocr_width. font_size from the server is in image pixels and is
scaled the same way, so revealed text now follows the detector's measured size
rather than a coarse box-width estimate. Vertical text uses CSS writing-mode:
vertical-rl so "\n" between lines becomes columns. The detector returns block
geometry, not character-level outlines, so exact per-glyph placement is not
available.

Overlapping boxes: the detector sometimes returns a small block inside a bigger
one (a tiny aside inside a wide bubble). The boxes are plain absolutely
positioned divs, so the LAST one appended wins the hover. Items are therefore
sorted biggest-area-first before they are appended, which puts the smallest box
on top; otherwise the outer box swallows every hover and the inner text can
never be read or sent to Yomitan.


RESPONSIBLE USE
---------------
This is a personal reading aid. Respect website's terms and copyright.


REFERENCE / CREDITS
-------------------
Full attributions and license notes are in NOTICE and LICENSE. In short:
  - Descramble algorithm + reader-API shape: derived from the Tachiyomi/Mihon
    MangaFire extension (github keiyoushi/extensions-source, MangaFire.kt and
    ImageInterceptor.kt), Apache-2.0.
  - Detection/OCR: mokuro (github kha-white/mokuro), manga-ocr
    (github kha-white/manga-ocr), and optional Baberu OCR
    (huggingface.co/genshiai-daichi/baberu-ocr). Detector weights:
    manga-image-translator (github zyddnys/manga-image-translator).
  - Yomitan: github yomidevs/yomitan (separate, unmodified extension).
===============================================================================
