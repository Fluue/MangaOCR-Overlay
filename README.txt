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


SETUP (short, see README.md for details)
-----------------------------------------
Default: double-click run.bat. On the first launch it creates .venv with Python 3.12
      and installs requirements.txt plus onnxruntime-directml; then, and on every
      later launch, it starts the server. That is the whole install.
CPU only: double-click run-cpu.bat. Same setup and server, with the GPU left alone.
The OCR model weights (comic-text-detector ~ a few hundred MB + the manga-ocr
model) download automatically the FIRST time the server starts. Wait for the log
line "BatchedMangaPageOcr ready".

You may move the release folder, but Python virtual environments record the
absolute path of the interpreter they were built from. run.bat runs .venv's
python before using it and rebuilds the env if it no longer starts here, so a
move costs one slower launch. The model-weight cache is separate and is not
deleted.

Then install ONE userscript in Tampermonkey:
  - MangaOCR.user.js       for general sites that serve plain <img> pages
  - MangaFireOCR.user.js   for mangafire.to (needs special handling, see below)
Don't run both on the same site.

Baberu OCR is the default model and downloads itself on first server start.
Both panels have a "Model" selector to switch to Manga OCR instead.

WHY BABERU IS THE DEFAULT. On Manga109-v2026 (2,000 pages, re-annotated
independently of the older Manga109-s that manga-ocr trained on) Baberu beats
manga-ocr on every metric at a comparable size, and it covers Chinese and English
as well, where manga-ocr is Japanese-only:
    model           size    lCER     nCER     perfect match
    Baberu OCR      115M    0.0345   0.0871   0.8305
    PaddleOCR-VL    0.9B    0.0368   0.0808   0.8525
    manga-ocr       110M    0.0422   0.0954   0.8230
(published by Baberu's author)

PaddleOCR-VL leads two of those columns, so it was measured head to head on 62
of these line crops. On manga speech bubbles it lost: of the 20 crops where the
two genuinely disagreed, Baberu was right on 17. PaddleOCR-VL drops small kana,
dakuten and long-vowel marks. Those are lexical errors, so Yomitan gets nothing
from the words it produces. It does win on dense prose such as an afterword page,
where Baberu collapses outright, though that was 3% of the crops. It is also 8x
the size and has no ONNX export, so adopting it would restore the torch/ROCm
dependency this release removed.

Baberu also runs on ONNX Runtime, so together with the ONNX detector below,
nothing in the default path needs ROCm or CUDA.


FILES
-----
server/ocr_server.py
    Flask server on 127.0.0.1:8766. Runs the shared comic-text-detector, then
    Baberu OCR by default or Manga OCR (mokuro's MangaPageOcr) on request.
    DEFAULT_MODEL / BABERU_PROVIDER / DETECTOR_BACKEND override the choices.
    Endpoints:
      GET  /health -> {"ok": true, "device": "cpu"/"cuda...", "ocr_batch_size",
                       "detector": which detector backend actually loaded
                       ("onnx:DmlExecutionProvider" / "torch:cpu" / ...),
                       model availability/install status, ...}
      POST /ocr    -> multipart form, field "image" (the page as PNG/JPEG bytes)
                       OR field "image_url" for the server to fetch itself, with
                       an optional "referer"; optional "model" is "baberu-ocr"
                       (default) or "manga-ocr"
                   -> {"ok": true, "ocr_width", "ocr_height",
                       "items":[{text,x,y,w,h,vertical,font_size,line_height,confidence}]}
      POST /models/baberu/install -> starts the one-time Baberu download/install.
    IMAGES THE BROWSER WILL NOT HAND OVER ("image_url"): rawlazy's CDN
    (p1.pubg-img.si:183) sends only its leaf certificate and omits the
    intermediate. A browser repairs that by fetching the issuer named in the
    certificate's Authority Information Access extension, so the page displays
    fine, but GM_xmlhttpRequest does not chase AIA and fails with a bare network
    error. The same host sends no CORS header either, so fetch() cannot read it
    and a canvas drawn from the <img> is tainted, so there is NO way to get those
    bytes in the page. So the userscript falls back to handing the server the
    URL, and fetch_image_url() downloads it here.
    On an SSL error that fetch retries once through repaired_ca_bundle(): connect
    unverified, read the leaf, pull the caIssuers URL straight out of the DER
    (ca_issuer_url, a hand-rolled 10-byte OID scan, because "cryptography" is
    not a dependency), download the intermediate, and append it to certifi's
    roots. Hostname, expiry and signature checks all still apply to the retry.
    What is conceded is that the intermediate arrives over plain HTTP, exactly as
    it does for a browser, and is trusted on that basis.
    Downloads are capped at 64 MB and http(s) only. The endpoint will fetch any
    URL it is given, which is fine for a server bound to 127.0.0.1 but is the
    reason it should stay bound there.

    UNDECODABLE UPLOADS: mokuro reads pages with cv2.imread, which returns None
    for formats Pillow handles fine, animated GIF above all. A loading spinner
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
    coordinates. A cut is snapped to the flattest row near it. On a merged
    strip that is the blank separator between two pages, so nothing is split. If
    no blank row exists (a webtoon-style continuous strip) the bands overlap
    ~6% instead and a block found twice in the seam is kept once, preferring the
    untruncated copy. The response shape is unchanged: one item list in
    source-image pixels.

server/baberu_ocr.py
    Local ONNX recognizer for the Baberu model (the default). The first-use installer
    downloads it to .models/baberu-ocr and picks a runtime: CUDA on NVIDIA,
    DirectML on Windows, CPU otherwise.
    ROCm IS NEVER USED BY BABERU ON WINDOWS. DirectML is a separate DX12 stack,
    and it needs only a DX12 driver, with no ROCm wheels and no Adrenalin version
    floor. Runtime selection used to ask torch what hardware it saw, which meant
    an AMD card was invisible unless you had built the ROCm env; the ROCm install
    was acting purely as a GPU detector for a path that does not use it. Now,
    when torch reports no GPU, desired_baberu_runtime() falls back to
    dx12_gpu_adapter() (server/ocr_server.py), which reads the display adapter
    straight out of the registry and still picks DirectML. So Baberu runs on the
    GPU in the plain CPU env (.venv) too. If the session then fails to bind (no
    DX12 device, ancient driver) the server logs it and falls back to CPU.
    BABERU READS A WHOLE PAGE PER GPU CALL. The published graphs are batch-1, and
    one crop (one token) at a time an accelerator loses to its own dispatch
    overhead, which is why the decode step used to run on the CPU. At first load
    server/baberu_batching.py rewrites them once into batch-capable copies in
    .models/baberu-ocr/onnx/batched/ (same weights and ops; ~400 MB, a few
    seconds; needs the onnx package). The rewrite:
      - frees the batch=1 baked into Reshape targets and the vision CLS token;
      - swaps each int8 MatMul's per-tensor activation quantisation for float
        activations against the same int8 weights, dequantised once. Quantised
        per tensor, a line's result would depend on which lines share its batch;
        now a line reads the same at batch 1, 16 or 64 (checked, 309/309);
      - makes prefill return only the last position's logits.
    The step session on DirectML is pinned to one batch (BABERU_BATCH, 64) and a
    page's lines are padded up to it: with the batch left free, a session that has
    run one batch size is several times slower at the next (36 ms a step at 16
    lines), while pinned it runs 16 or 64 lines in 6-8 ms. Padding is nearly free.
    Measured on an RX 7900 XTX over 40 .debug pages (720 lines):
        one line at a time, step on CPU    830 ms/page, 8.6 cores busy
        batched, all on DirectML           587 ms/page, 4.0 cores busy
    Baberu itself: 32 -> 19 ms/line for a 17-line page, 11 ms/line at 64, and
    one CPU core instead of eight. Accuracy is unchanged: on 3000 dataset lines
    whose label NDLOCR-Lite confirms independently, batched 2696 exact / 362
    char errors against 2695 / 374 for the shipped int8 path; Hakumei ground truth
    292/26 against 293/25. It is not bit-identical to the int8 path (694 of those
    720 page lines identical; most differences are hallucinated noise that
    both variants misread). Without the onnx package, or with BABERU_BATCHED=0,
    the server reads one line at a time as before, with the decode step on the
    CPU (BABERU_STEP_PROVIDER=gpu moves it to the accelerator).
    THE DEFAULT VISION ENCODER IS fp16. On DirectML it is both more accurate
    (0.0867 vs 0.0893 nCER upstream) and faster (5.70 vs 7.29 ms/crop measured
    here), because int4 dequantisation costs more than the narrower weights save.
    BABERU_VISION_MODEL=vision_int4.onnx restores the smaller download.
    OUTPUT IS NOT BIT-IDENTICAL ACROSS PROVIDERS. Kernels disagree slightly
    between DirectML and the CPU provider. On the one-line-at-a-time path, over
    309 crops, all-DirectML and all-CPU produced identical text on 293 (94.8%).
    Set BABERU_PROVIDER to cpu/cuda/directml/migraphx/rocm to override the
    auto-choice. /health reports both what was requested ("provider") and what
    actually bound ("active_provider"); both panels show that in their
    "Test server" line. onnxruntime-migraphx and onnxruntime-rocm are Linux-only
    wheels, so those two branches are unreachable on Windows. They are kept for
    the Linux/WSL path.

server/onnx_detector.py
    Lets the shared text detector run without ROCm. mokuro drives
    comic-text-detector through torch, which on an AMD card drags in the ROCm
    wheels and the Adrenalin version floor. Upstream ships the same weights as an
    ONNX export in the same release, and comic_text_detector's TextDetector already
    has a non-torch branch, which it runs through cv2.dnn. The pip OpenCV wheel
    makes that branch CPU-only. TextDetBaseORT swaps cv2.dnn for onnxruntime so the
    identical graph runs on DirectML (any DX12 driver), CUDA or ROCm.
    Measured on 12 pages against the torch detector's own blocks:
        torch CPU (.venv, 3 pages)         ~1,200 ms/page   see CPU MODE
        ORT   CPU                         ~22,300 ms/page
        ORT   DirectML                        129 ms/page   110/110 blocks, IoU>0.7
    The torch detector on ROCm is ~104 ms/page, so DirectML costs ~25 ms/page and
    removes the ROCm dependency outright. The blocks are identical because this is
    the same graph. ORT's CPU provider is deliberately unused, since it loses to a
    proper MKL torch build, so a machine with no GPU stays on the torch detector.
    DETECTOR_BACKEND=torch forces the old path; =onnx makes its absence an error.

server/batched_ocr.py
    BatchedMangaPageOcr, a subclass of mokuro's MangaPageOcr that server/ocr_server.py
    uses instead of the stock class. Keeps mokuro's detector + line-splitting
    EXACTLY, but OCRs a page's line crops in batched manga-ocr generate() calls
    instead of one-at-a-time. Stock mokuro runs batch-size-1
    sequential decodes (dozens of tiny calls per page) which starve any backend;
    batching is ~2x faster on the OCR step (~1.35x end-to-end on CPU; detector
    time is unchanged) and produces byte-identical output. Device is auto-picked
    by torch. .venv has the CPU build of torch, so Manga OCR runs on the CPU.
    OCR_BATCH_SIZE env overrides the batch (default 16). Crops are width-bucketed
    before batching to reduce time short lines spend grouped with long ones.

MangaOCR.user.js
    The general-purpose userscript (@match *://*/*). Scans document.images on any
    site and overlays OCR. Works on sites that serve plain <img> pages. DOES NOT
    WORK on mangafire (see below), so use the dedicated script there.
    WHITELIST: with whitelist mode ON (default) the script is completely dormant
    on any non-whitelisted host, with no panel and no scanning. The whitelist is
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
    EVERY AXIS IS JUDGED ALONE, and a zero means "not measured yet" rather than
    a genuinely small value.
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
    position + collapsed state persist. It also has a "Cache:" dropdown, see
    OCR-RESULT CACHE below. Both userscripts share these panel features.
    "Show text-box outlines" is off by default. Turn it on only to inspect OCR
    regions; it does not alter OCR or the selectable text.
    MangaFire-only panel controls:
      - "Only Japanese (ja) chapters" (default ON): mangafire encodes the chapter
        language in the reader URL (/read/<slug>/<lang>/<chapter>, e.g. .../ja/...
        vs .../en/...). When on and the language isn't "ja", the whole pipeline
        stays dormant and the status reads "Idle. Language is EN". OCRing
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
    limits it to mangafire, so this is just a safety net. Nothing runs unless the
    host matches. Edit it only if mangafire moves domains.

server/descramble.py
    Standalone CLI to descramble one already-downloaded mangafire image:
        python server/descramble.py scrambled.jpg <offset> clean.jpg
    NOT part of the live pipeline, since the userscript descrambles in-browser (in a
    canvas) automatically. This is a separate debugging/offline utility and the
    clearest reference implementation of the algorithm (see REFERENCE / NOTICE).

requirements.txt
    App dependencies. run.bat installs them into .venv.

run.bat
    The only file a user runs: setup and launch in one. It creates .venv
    (Python 3.12, from .python312 if the system has none), installs
    requirements.txt and onnxruntime-directml, then starts the server. Setup is
    skipped on later launches unless .venv is missing, no longer runs from this
    folder, or requirements.txt has changed since setup last completed, which it
    tracks with the stamp in .venv/.setup-complete.
    Nothing in the default pipeline needs a torch GPU build, so this one env
    covers AMD, Intel, and NVIDIA through DirectML.

run-cpu.bat
    Sets BABERU_PROVIDER=cpu and FORCE_CPU=1, then calls run.bat. Use it when the
    GPU is busy (a game, a training run) or its driver gives trouble. See CPU MODE.

setup-python312.ps1
    Called by run.bat when no Python 3.12 is found. Installs a local copy in
    .python312.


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
      scrambled). "It's not scrambled" does not mean the descrambler is broken.
      It means there was nothing to descramble. Keep the descramble code; other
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

3. mokuro reads from a FILE PATH rather than bytes or arrays (imread(img_path)). The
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
   run.bat sets PYTHONIOENCODING=utf-8; set it yourself when testing
   from a bare shell, or write results to a UTF-8 file.


GPU NOTES
---------
THE DEFAULT PATH NO LONGER USES TORCH FOR ANYTHING. Both stages run on ONNX
Runtime: the detector via server/onnx_detector.py, Baberu via
server/baberu_ocr.py. On Windows a DX12 display driver is the whole requirement.
No CUDA toolkit, no ROCm wheels, no Adrenalin version floor. run.bat
installs onnxruntime-directml, so the default install is also the recommended
AMD one. /health reports which backend actually bound.

torch still runs two things: the Manga OCR alternate, which is pure PyTorch, and
the detector in CPU mode. .venv has the CPU build of torch, so both run on the
CPU. The CUDA and ROCm env installers (setup-cuda.bat, setup-rocm-windows.ps1,
setup-rocm-wsl.sh, run-gpu.bat) were removed, since nothing in the default path
used them. The ROCm rows below were measured with them.

Measured on 27 real pages (309 line crops), Radeon RX 7900 XTX + i7-10700K:
    STAGE                                        ms/page
    detector, ONNX + DirectML                        129    <- default
    detector, torch + ROCm                           104
    detector, ONNX + ORT CPU                     ~22,300
    detector, torch CPU (.venv, 3 pages)          ~1,200
    Baberu, one line at a time, step on CPU          353
    Baberu, all-CPU                               ~2,200
    manga-ocr, whole page, ROCm GPU                  468
    ------------------------------------------------------
    Baberu path end to end, one line at a time       502
    old default (manga-ocr + torch detector, ROCm)  ~572
The default now reads a whole page per DirectML call (server/baberu_ocr.py).
Over 40 other pages (720 lines, more per page) that is 587 ms/page end to end,
against 830 for one line at a time.


CPU MODE (run-cpu.bat)
----------------------
Baberu and the torch detector both run on the CPU. Measured on an i7-10700K,
3-gatsu no Lion pages, 4-14 lines each, while a GPU training job was running:
2-6 s a page, 47 s for 8 pages.
FLUSH-TO-ZERO. Creating an ONNX Runtime session turns off flush-to-zero for
denormal floats on the calling thread. The torch detector then runs ~30x slower
(1.2 s -> 33 s a page). load_baberu() in server/ocr_server.py turns it back on
with torch.set_flush_denormal(True) after every Baberu load. Text and boxes are
identical with and without it (137 lines over 8 pages).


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
geometry rather than character-level outlines, so exact per-glyph placement is not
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
    (github kha-white/manga-ocr), and Baberu OCR
    (huggingface.co/genshiai-daichi/baberu-ocr). Detector weights:
    manga-image-translator (github zyddnys/manga-image-translator).
  - Yomitan: github yomidevs/yomitan (separate, unmodified extension).
===============================================================================
