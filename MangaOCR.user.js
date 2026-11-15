// ==UserScript==
// @name         MangaOCR
// @namespace    local.manga-ocr
// @version      2.10.0
// @description  Auto OCRs manga images through a local Python server and injects selectable Japanese text overlays for Yomitan. Draggable/minimizable panel + optional OCR-result cache + background read-ahead preloading.
// @match        *://*/*
// @grant        GM_addStyle
// @grant        GM_xmlhttpRequest
// @grant        GM_getValue
// @grant        GM_setValue
// @grant        GM_registerMenuCommand
// @connect      127.0.0.1
// @connect      localhost
// @connect      *
// ==/UserScript==

(() => {
    "use strict";

    // mangafire has its own descramble-aware userscript
    if (/(^|\.)mangafire\.to$/i.test(location.hostname)) return;

    const SERVER_URL = "http://127.0.0.1:8766/ocr";
    const HEALTH_URL = "http://127.0.0.1:8766/health";
    const BABERU_INSTALL_URL = "http://127.0.0.1:8766/models/baberu/install";
    // keeps vertical text inside mokuro's measured boxes
    const VERTICAL_TEXT_SCALE = 0.94;
    // one page's worth of OCR; the server bands a tall strip, so allow one per band
    const OCR_TIMEOUT_MS = 60000;
    const OCR_MAX_TIMEOUT_MS = 20 * 60000;
    // the server is often started after the page, so failed images wait for it
    const SERVER_RETRY_MS = 4000;
    // site chrome and thumbnails are never manga pages
    const MIN_SOURCE_IMAGE_PX = 300;

    // whitelist mode leaves other sites dormant
    const GUI_WHITELIST = [
        "rawlazy.io",
        // add hosts here
        // "example.com",
    ];

    const DEFAULT_SETTINGS = {
        enabled: false,
        whitelistMode: true,
        whitelistExpanded: true,
        whitelist: [],
        orientation: "vertical",
        minHostWidth: 240,
        minHostHeight: 240,
        autoDelayMs: 600,
        overlayVisible: true,
        showOutlines: false,
        // expanded and minimized positions are independent
        panelX: null,
        panelY: null,
        panelMinX: null,
        panelMinY: null,
        panelCollapsed: false,
        cacheMode: "session",
        preloadCount: 0,
        ocrModel: "baberu-ocr",
        detector: "ctd",  // page cropper: "ctd" (public comic-text-detector) or "db" (DB line detector, only if the server has it)
    };

    const CACHE_KEY = "jp_ocr_yomitan_cache";
    // invalidates persistent OCR from older script/model versions
    const CACHE_VERSION = "2.9.0";
    const CACHE_MAX_ENTRIES = 600;
    const CACHE_MAX_BYTES = 12 * 1024 * 1024;

    const STATE = {
        settings: loadSettings(),
        observer: null,
        scanTimer: null,
        activeRequests: 0,
        maxConcurrentRequests: 1,
        foregroundWaiters: 0,
        memCache: new Map(),   // short-term, in-memory only
        knownSrc: new WeakMap(),  // img element -> last resolved real (non-placeholder) src
        preloading: new Set(),    // cache keys currently being warmed in the background
        preloadGeneration: 0,     // invalidates queued preloads when a page needs OCR
        serverWatchTimer: null,   // set while waiting for an unreachable server
    };

    GM_addStyle(`
        #jp-ocr-yomitan-panel {
            position: fixed;
            z-index: 2147483647;
            right: 16px;
            bottom: 16px;
            width: 360px;
            padding: 0;
            color: #e8eaed;
            background: #1b1d21;
            border: 1px solid #3d424c;
            border-radius: 2px;
            box-shadow: 0 14px 36px rgba(0,0,0,0.42);
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            font-size: 13px;
            line-height: 1.35;
        }

        #jp-ocr-yomitan-header {
            display: none;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            margin: 0;
            padding: 11px 12px;
            background: #25282e;
            border-bottom: 1px solid #3d424c;
            cursor: move;
            user-select: none;
            -webkit-user-select: none;
        }

        #jp-ocr-yomitan-panel.collapsed #jp-ocr-yomitan-header {
            display: flex;
        }

        #jp-ocr-yomitan-header .jp-ocr-title {
            font-weight: 700;
        }

        #jp-ocr-yomitan-min,
        #jp-ocr-yomitan-min-collapsed {
            width: auto !important;
            margin: 0 !important;
            padding: 2px 8px !important;
            background: #343942 !important;
            border-color: #4a5361 !important;
            line-height: 1;
            font-size: 15px;
        }

        #jp-ocr-yomitan-panel.collapsed {
            width: auto;
        }

        #jp-ocr-yomitan-panel.collapsed #jp-ocr-yomitan-body {
            display: none;
        }

        #jp-ocr-yomitan-panel.collapsed #jp-ocr-yomitan-status {
            display: none;
        }

        #jp-ocr-yomitan-body {
            padding: 12px;
        }

        #jp-ocr-yomitan-panel .jp-ocr-section + .jp-ocr-section {
            margin-top: 12px;
        }

        #jp-ocr-yomitan-panel .jp-ocr-section-title {
            margin: 0 0 7px;
            color: #a1a1aa;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: .08em;
            text-transform: uppercase;
        }

        #jp-ocr-yomitan-panel .jp-ocr-settings-heading {
            display: flex;
            align-items: center;
            justify-content: space-between;
            cursor: move;
            user-select: none;
            -webkit-user-select: none;
        }

        #jp-ocr-yomitan-panel button,
        #jp-ocr-yomitan-panel select,
        #jp-ocr-yomitan-panel input,
        #jp-ocr-yomitan-panel textarea {
            width: 100%;
            box-sizing: border-box;
            margin-top: 0;
            padding: 6px 8px;
            border-radius: 8px;
            border: 1px solid #454c58;
            background: #252a31;
            color: #e8eaed;
            font-size: 12px;
        }

        #jp-ocr-yomitan-panel button {
            cursor: pointer;
            background: #385dca;
            border-color: #5476dc;
        }

        #jp-ocr-yomitan-panel button.secondary {
            background: #343941;
            border-color: #4b5360;
        }

        #jp-ocr-yomitan-panel label {
            display: flex;
            gap: 8px;
            align-items: center;
            margin-top: 0;
        }

        #jp-ocr-yomitan-panel label input {
            width: auto;
            margin: 0;
        }

        #jp-ocr-yomitan-status {
            border-top: 1px solid #3d424c;
            background: rgba(9, 9, 11, .6);
            min-height: 18px;
            padding: 8px 12px;
            color: #d4d4d8;
            font-size: 11px;
        }

        #jp-ocr-yomitan-panel .jp-ocr-field-label {
            display: block;
            margin: 0 0 3px;
            color: #d4d4d8;
            font-size: 11px;
            font-weight: 600;
            white-space: nowrap;
        }

        #jp-ocr-yomitan-panel .jp-ocr-help {
            margin: 1px 0 0;
            color: #a1a1aa;
            font-size: 10px;
            line-height: 1.45;
        }

        #jp-ocr-yomitan-panel .jp-ocr-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 7px;
        }

        #jp-ocr-yomitan-panel .jp-ocr-card {
            border: 1px solid #454c58;
            border-radius: 8px;
            background: rgba(37, 42, 49, .65);
            padding: 8px;
        }

        #jp-ocr-yomitan-panel .jp-ocr-whitelist-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }

        #jp-ocr-yomitan-panel .jp-ocr-whitelist-disclosure {
            display: inline-flex;
            width: auto;
            flex: 1;
            align-items: center;
            gap: 5px;
            padding: 3px 0;
            border: 0;
            background: transparent;
            color: #e8eaed;
            text-align: left;
            font-weight: 600;
        }

        #jp-ocr-yomitan-panel .jp-ocr-whitelist-disclosure:hover {
            background: transparent;
            color: #fff;
        }

        #jp-ocr-yomitan-panel .jp-ocr-disclosure-indicator {
            color: #a1a1aa;
            font-size: 10px;
            transition: transform .15s ease;
        }

        #jp-ocr-yomitan-panel .jp-ocr-whitelist-disclosure[aria-expanded="true"] .jp-ocr-disclosure-indicator {
            transform: rotate(90deg);
        }

        #jp-ocr-yomitan-panel .jp-ocr-whitelist-content[hidden] {
            display: none;
        }

        #jp-ocr-yomitan-panel .jp-ocr-toggle-row {
            justify-content: space-between;
            border: 0;
            border-radius: 6px;
            background: transparent;
            padding: 5px 4px;
            cursor: pointer;
            transition: background .15s ease;
        }

        #jp-ocr-yomitan-panel .jp-ocr-toggle-row:hover {
            background: rgba(63, 70, 82, .48);
        }

        #jp-ocr-yomitan-panel .jp-ocr-preload-row {
            display: flex;
            align-items: center;
            gap: 6px;
            margin-top: 4px;
            color: #d4d4d8;
            font-size: 12px;
        }

        #jp-ocr-yomitan-panel .jp-ocr-preload-row input {
            width: 56px;
            padding: 4px;
            text-align: center;
        }

        #jp-ocr-yomitan-panel .jp-ocr-preload-line {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            margin-top: 7px;
        }

        #jp-ocr-yomitan-panel .jp-ocr-preload-line .jp-ocr-preload-row {
            margin-top: 0;
        }

        #jp-ocr-yomitan-panel .jp-ocr-cropper {
            display: inline-flex;
            gap: 3px;
        }

        #jp-ocr-yomitan-panel .jp-ocr-cropper[hidden] {
            display: none;
        }

        #jp-ocr-yomitan-panel .jp-ocr-cropper button {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 24px;
            height: 24px;
            padding: 0;
            border-radius: 6px;
            background: #343941;
            border-color: #4b5360;
            color: #a1a1aa;
        }

        #jp-ocr-yomitan-panel .jp-ocr-cropper button:hover {
            color: #fff;
        }

        #jp-ocr-yomitan-panel .jp-ocr-cropper button[aria-pressed="true"] {
            background: #385dca;
            border-color: #5476dc;
            color: #fff;
        }

        #jp-ocr-yomitan-panel .jp-ocr-cropper svg {
            width: 14px;
            height: 14px;
            pointer-events: none;
        }

        #jp-ocr-yomitan-panel .jp-ocr-action-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 7px;
        }

        #jp-ocr-yomitan-panel .jp-ocr-action-grid button + button {
            margin-top: 5px;
        }

        #jp-ocr-yomitan-panel .jp-ocr-run-row {
            display: grid;
            grid-template-columns: 11fr 9fr;
            gap: 7px;
        }

        #jp-ocr-yomitan-panel .jp-ocr-model-select {
            gap: 4px;
            white-space: nowrap;
            font-size: 11px;
        }

        #jp-ocr-yomitan-panel .jp-ocr-model-select select { min-width: 0; }

        #jp-ocr-yomitan-panel button.danger {
            border-color: rgba(190, 24, 93, .55);
            background: rgba(136, 19, 55, .2);
            color: #fda4af;
        }

        .jp-ocr-yomitan-layer {
            position: absolute;
            z-index: 10;
            pointer-events: none;
        }

        .jp-ocr-yomitan-layer.hidden {
            display: none;
        }

        .jp-ocr-yomitan-text {
            position: absolute;
            box-sizing: border-box;
            pointer-events: auto;
            user-select: text;
            -webkit-user-select: text;
            color: transparent;
            background: transparent;
            border: 0;
            overflow: visible;
            white-space: pre;
            font-family: "Noto Sans JP", "Yu Gothic", "Meiryo", sans-serif;
            line-height: 1;
            writing-mode: vertical-rl;
            text-orientation: upright;
            /* the host page's own text rules inherit into the overlay and
               widen every glyph cell, so reset the ones that change advance */
            letter-spacing: normal !important;
            word-spacing: normal !important;
            font-variant: normal !important;
            font-feature-settings: normal !important;
            font-weight: normal !important;
            font-style: normal !important;
            font-kerning: auto !important;
            text-transform: none !important;
            text-indent: 0 !important;
            direction: ltr !important;
        }

        .jp-ocr-yomitan-text.horizontal {
            writing-mode: horizontal-tb;
            text-orientation: mixed;
        }

        .jp-ocr-yomitan-layer.show-outlines .jp-ocr-yomitan-text {
            outline: 1px dashed rgba(88, 145, 255, 0.65);
            outline-offset: -1px;
        }

        .jp-ocr-yomitan-text:hover {
            color: #000;
            background: rgba(255, 255, 210, 0.92);
            border: 0;
            z-index: 11;
            padding: 2px;
        }
    `);

    function loadSettings() {
        const saved = GM_getValue("jp_ocr_yomitan_settings", null);
        if (!saved) return { ...DEFAULT_SETTINGS };
        try {
            const settings = { ...DEFAULT_SETTINGS, ...JSON.parse(saved) };
            if (settings.ocrModel === "na2") settings.ocrModel = "na";  // the model's old, versioned name
            if (settings.detector === "ours") settings.detector = "db";  // the cropper's old name
            return settings;
        } catch {
            return { ...DEFAULT_SETTINGS };
        }
    }

    function saveSettings() {
        GM_setValue("jp_ocr_yomitan_settings", JSON.stringify(STATE.settings));
    }

    // The DB page cropper is only on the developer's server (.models/cropper). Whether this server has it is asked
    // once, from the first /health reply the page gets; nobody else has it, so it is never polled for after that.
    // null = not known yet: a saved "db" is used until the server says it has none.
    let cropperAvailable = null;

    function activeDetector() {
        return STATE.settings.detector === "db" && cropperAvailable !== false ? "db" : "ctd";
    }

    function cacheKeyFor(src) {
        const det = activeDetector() === "db" ? "@db" : "";
        return src && !src.startsWith("data:") ? `${CACHE_VERSION}:${STATE.settings.ocrModel}${det}:${src.split("#")[0]}` : null;
    }

    function sourceUrlForCacheKey(key) {
        const prefix = `${CACHE_VERSION}:`;
        if (!key || !key.startsWith(prefix)) return key;
        const modelEnd = key.indexOf(":", prefix.length);
        return modelEnd >= 0 ? key.slice(modelEnd + 1) : key;
    }

    function modelForCacheKey(key) {
        const prefix = `${CACHE_VERSION}:`;
        if (!key || !key.startsWith(prefix)) return STATE.settings.ocrModel;
        const modelEnd = key.indexOf(":", prefix.length);
        return modelEnd >= 0 ? key.slice(prefix.length, modelEnd).split("@")[0] : STATE.settings.ocrModel;
    }

    function showCropperChoice() {
        const group = document.querySelector("#jp-ocr-cropper");
        if (!group) return;
        group.hidden = !cropperAvailable;
        for (const button of group.querySelectorAll("button[data-detector]")) {
            button.setAttribute("aria-pressed", String(button.dataset.detector === activeDetector()));
        }
    }

    function noteCropperAvailability(health) {
        if (cropperAvailable !== null) return;
        cropperAvailable = Boolean(health.detectors?.db?.available);
        if (!cropperAvailable && STATE.settings.detector === "db") {
            STATE.settings.detector = "ctd";
            saveSettings();
            resetProcessedImages();
            scheduleScan();
        }
        showCropperChoice();
    }

    function chooseDetector(detector) {
        if (!cropperAvailable || detector === activeDetector()) return;
        STATE.settings.detector = detector;
        saveSettings();
        showCropperChoice();
        resetProcessedImages();
        setStatus(detector === "db" ? "Cropper: DB." : "Cropper: public (comic-text-detector).");
        scheduleScan();
    }

    function serverJson(url, method = "GET") {
        return new Promise((resolve, reject) => {
            GM_xmlhttpRequest({
                method, url, timeout: 30000,
                onload: (response) => {
                    try { resolve(JSON.parse(response.responseText)); }
                    catch { reject(new Error("Server returned non-JSON.")); }
                },
                onerror: () => reject(new Error("Server unreachable.")),
                ontimeout: () => reject(new Error("Server request timed out.")),
            });
        });
    }

    // the panel should say where OCR actually runs, rather than which package is installed
    const PROVIDER_LABELS = {
        CUDAExecutionProvider: "GPU (CUDA)",
        DmlExecutionProvider: "GPU (DirectML)",
        MIGraphXExecutionProvider: "GPU (MIGraphX)",
        ROCMExecutionProvider: "GPU (ROCm)",
        CPUExecutionProvider: "CPU",
    };

    function serverSummary(health) {
        const baberu = health.models?.["baberu-ocr"];
        const provider = baberu?.active_provider;
        const baberuLabel = provider ? `, Baberu ${PROVIDER_LABELS[provider] || provider}` : "";
        return `device ${health.device}${baberuLabel}`;
    }

    function activateOcrModel(model, selector) {
        STATE.settings.ocrModel = model;
        selector.value = model;
        resetProcessedImages();
        saveSettings();
        setStatus(`OCR model: ${selector.options[selector.selectedIndex].text}.`);
        scheduleScan();
    }

    async function waitForBaberuInstall() {
        for (let attempt = 0; attempt < 300; attempt++) {
            const health = await serverJson(HEALTH_URL);
            const baberu = health.models?.["baberu-ocr"];
            const install = baberu?.install;
            if (baberu?.available && install?.status === "ready") return;
            if (install?.status === "failed") throw new Error(install.error || "Baberu installation failed.");
            await new Promise((resolve) => setTimeout(resolve, 1000));
        }
        throw new Error("Baberu download timed out.");
    }

    async function chooseOcrModel(selector) {
        const previous = STATE.settings.ocrModel;
        const wanted = selector.value;
        if (wanted === previous) return;
        if (wanted === "manga-ocr") { activateOcrModel(wanted, selector); return; }

        selector.disabled = true;
        try {
            const health = await serverJson(HEALTH_URL);
            if (LOCAL_MODELS.includes(wanted)) {
                if (health.models?.[wanted]?.available) activateOcrModel(wanted, selector);
                else { selector.value = previous; setStatus(`This server has no ${wanted} model.`); }
                return;
            }
            if (health.models?.["baberu-ocr"]?.available) {
                activateOcrModel(wanted, selector);
                return;
            }
            if (!confirm("Baberu OCR is not installed. Download its ~242 MB local model and the best runtime for this PC now?")) {
                selector.value = previous;
                return;
            }
            setStatus("Downloading Baberu OCR…");
            const started = await serverJson(BABERU_INSTALL_URL, "POST");
            if (!started.ok) throw new Error(started.error || "Could not start the Baberu download.");
            await waitForBaberuInstall();
            activateOcrModel(wanted, selector);
        } catch (error) {
            selector.value = previous;
            setStatus(`Baberu unavailable: ${error.message}`);
        } finally {
            selector.disabled = false;
        }
    }

    // models placed by hand in the server's .models/ are offered only when the server has them
    const LOCAL_MODELS = ["baberu-ft", "na", "latest-mid", "latest-small"];

    let offerLocalModelsBusy = false;

    async function offerLocalModels(selector) {
        if (offerLocalModelsBusy) return;
        offerLocalModelsBusy = true;
        try {
            let health;
            try { health = await serverJson(HEALTH_URL); } catch { return; }  // server down: leave the menu as it is
            noteCropperAvailability(health);  // acts on the first reply only
            for (const name of LOCAL_MODELS) {
                const info = health.models?.[name];
                const option = selector.querySelector(`option[value="${name}"]`);
                if (info?.available) {
                    if (!option) selector.add(new Option(info.label || name, name));
                } else {
                    if (STATE.settings.ocrModel === name) activateOcrModel("baberu-ocr", selector);
                    option?.remove();
                }
            }
            if (selector.value !== STATE.settings.ocrModel && selector.querySelector(`option[value="${STATE.settings.ocrModel}"]`)) {
                selector.value = STATE.settings.ocrModel;
            }
        } finally {
            offerLocalModelsBusy = false;
        }
    }

    // the server can start after the page or restart under it: keep the menu in step with what it has now
    function keepLocalModelsCurrent(selector) {
        const tick = () => {
            if (document.hidden || !selector.isConnected || selector.disabled) return;
            void offerLocalModels(selector);
        };
        setInterval(tick, 5000);
        document.addEventListener("visibilitychange", tick);
    }

    // lazy-load placeholders are not page images
    const PLACEHOLDER_SRC_RE = /lzloader|lazyload|(?:blank|spacer|loader|loading|1x1)\.(?:gif|png)|placeholder/i;
    const LAZY_SRC_ATTRS = [
        "data-pagespeed-lazy-src", "data-src", "data-original",
        "data-lazy-src", "data-lazy", "data-url", "data-echo",
    ];

    function resolveImageSrc(img) {
        const candidates = [img.currentSrc, img.src];
        for (const attr of LAZY_SRC_ATTRS) candidates.push(img.getAttribute(attr));
        for (const c of candidates) {
            if (c && !c.startsWith("data:") && !PLACEHOLDER_SRC_RE.test(c)) return c;
        }
        return candidates.find(Boolean) || "";
    }

    // some readers clear offscreen image URLs
    function resolveAndRememberSrc(img) {
        const src = resolveImageSrc(img);
        if (src && !src.startsWith("data:") && !PLACEHOLDER_SRC_RE.test(src)) {
            STATE.knownSrc.set(img, src);
            return src;
        }
        return STATE.knownSrc.get(img) || src;
    }
    function emptyPersistentCache() {
        return { version: CACHE_VERSION, entries: {} };
    }
    function loadPersistentCache() {
        try {
            const store = JSON.parse(GM_getValue(CACHE_KEY, "{}"));
            return store && store.version === CACHE_VERSION && store.entries
                ? store
                : emptyPersistentCache();
        } catch { return emptyPersistentCache(); }
    }
    function savePersistentCache(store) { GM_setValue(CACHE_KEY, JSON.stringify(store)); }
    function cacheGet(key) {
        if (!key || STATE.settings.cacheMode === "off") return null;
        if (STATE.memCache.has(key)) return STATE.memCache.get(key);
        if (STATE.settings.cacheMode === "persistent") {
            const hit = loadPersistentCache().entries[key];
            if (hit && hit.r) { STATE.memCache.set(key, hit.r); return hit.r; }
        }
        return null;
    }
    function cacheSet(key, result) {
        if (!key || STATE.settings.cacheMode === "off") return;
        STATE.memCache.set(key, result);
        if (STATE.settings.cacheMode === "persistent") {
            const cache = loadPersistentCache();
            const entries = cache.entries;
            entries[key] = { t: Date.now(), r: result };
            const oldestFirst = () => Object.keys(entries)
                .sort((a, b) => (entries[a].t || 0) - (entries[b].t || 0));
            let keys = oldestFirst();
            while (keys.length > CACHE_MAX_ENTRIES || new TextEncoder().encode(JSON.stringify(cache)).byteLength > CACHE_MAX_BYTES) {
                delete entries[keys.shift()];
                keys = oldestFirst();
            }
            savePersistentCache(cache);
        }
    }
    function clearCache() {
        const n = STATE.memCache.size;
        STATE.memCache.clear();
        savePersistentCache(emptyPersistentCache());
        return n;
    }

    // fetch directly: some readers clear offscreen image URLs
    function nextPreloadKeys(fromImg) {
        const n = STATE.settings.preloadCount | 0;
        if (n <= 0 || STATE.settings.cacheMode === "off") return [];

        const all = Array.from(document.images);
        const idx = all.indexOf(fromImg);
        if (idx < 0) return [];

        const keys = [];
        for (let i = idx + 1; i < all.length && keys.length < n; i++) {
            const src = resolveAndRememberSrc(all[i]);
            const key = cacheKeyFor(src);
            if (key) keys.push(key);
        }
        return keys;
    }

    function cancelQueuedPreloads() {
        STATE.preloadGeneration += 1;
    }

    async function preloadOne(key, generation) {
        try {
            await acquireRequestSlot(true);
            if (generation !== STATE.preloadGeneration) { releaseRequestSlot(); return; }
            if (cacheGet(key)) { releaseRequestSlot(); return; }
            try {
                const url = sourceUrlForCacheKey(key);
                let blob = null;
                try {
                    blob = await fetchImageAsBlob(url);
                } catch {
                    // same CDN limits as processImage; let the server fetch it
                }
                const result = blob
                    ? await sendImageToOcrServer(blob, modelForCacheKey(key))
                    : await sendUrlToOcrServer(url, modelForCacheKey(key));
                if (result && result.ok) cacheSet(key, result);
            } finally {
                releaseRequestSlot();
            }
        } catch (error) {
            console.debug("[JP OCR] preload skipped", key, error && error.message);
        }
    }

    function preloadAhead(img) {
        if (!STATE.settings.enabled) return;
        const generation = STATE.preloadGeneration;
        for (const key of nextPreloadKeys(img)) {
            if (cacheGet(key) || STATE.preloading.has(key)) continue;
            STATE.preloading.add(key);
            preloadOne(key, generation).finally(() => STATE.preloading.delete(key));
        }
    }

    // a reused image element needs fresh OCR
    function needsImgOcr(img, src) {
        const state = img.getAttribute("data-jp-ocr-state");
        if (!state) return true;
        const key = cacheKeyFor(src);
        if (state === "processing") return false;
        // failed images wait for a changed source or an explicit "OCR now"
        if (state === "error") return img.dataset.jpOcrSrc !== key && !!img.dataset.jpOcrSrc;
        return key != null && img.dataset.jpOcrSrc !== key;
    }

    // allow cached OCR when a hidden image returns
    function pruneOrphanOverlays() {
        document.querySelectorAll(".jp-ocr-yomitan-layer").forEach((layer) => {
            const img = document.querySelector(`img[data-jp-ocr-image-id="${CSS.escape(layer.dataset.sourceImageId)}"]`);
            if (!img || !img.isConnected) { layer.remove(); return; }
            const r = img.getBoundingClientRect();
            if (r.width === 0 || r.height === 0) {
                layer.remove();
                img.removeAttribute("data-jp-ocr-state");
            }
        });
    }

    function currentHost() {
        return window.location.hostname;
    }

    function effectiveWhitelist() {
        return [...new Set([...GUI_WHITELIST, ...STATE.settings.whitelist])]
            .map((s) => String(s).trim().toLowerCase())
            .filter(Boolean);
    }

    function isCurrentSiteAllowed() {
        if (!STATE.settings.whitelistMode) return true;
        const host = currentHost();
        return effectiveWhitelist().some((n) => host === n || host.endsWith(`.${n}`));
    }

    let _statusResetTimer = null;

    function setStatus(message, persistent = false) {
        const node = document.querySelector("#jp-ocr-yomitan-status");
        if (node) node.textContent = message;
        clearTimeout(_statusResetTimer);
        if (!persistent) {
            _statusResetTimer = setTimeout(() => refreshStatus(), 5000);
        }
    }

    function createPanel() {
        const panel = document.createElement("div");
        panel.id = "jp-ocr-yomitan-panel";

        panel.innerHTML = `
            <div id="jp-ocr-yomitan-header">
                <span class="jp-ocr-title">MangaOCR</span>
                <button id="jp-ocr-yomitan-min" title="Minimize / restore">▁</button>
            </div>

            <div id="jp-ocr-yomitan-body">
                <section class="jp-ocr-section">
                    <h2 class="jp-ocr-section-title">OCR settings</h2>
                    <label class="jp-ocr-toggle-row"><span>Auto-OCR new images</span><input id="jp-ocr-enabled" type="checkbox"></label>
                    <label class="jp-ocr-toggle-row" style="margin-top:4px"><span>Show text-box outlines</span><input id="jp-ocr-outlines" type="checkbox"></label>
                    <div class="jp-ocr-grid" style="margin-top:7px">
                        <label><span class="jp-ocr-field-label">Text orientation</span><select id="jp-ocr-orientation"><option value="vertical">Vertical text</option><option value="horizontal">Horizontal text</option></select></label>
                        <label><span class="jp-ocr-field-label">OCR result cache</span><select id="jp-ocr-cache" title="Cache OCR results to skip re-processing images"><option value="off">Disabled</option><option value="session">Session only</option><option value="persistent">Persistent</option></select></label>
                    </div>
                    <div class="jp-ocr-preload-line">
                        <label class="jp-ocr-preload-row">Preload next <input id="jp-ocr-preload" type="number" min="0" max="20" step="1"> images</label>
                        <span id="jp-ocr-cropper" class="jp-ocr-cropper" role="group" aria-label="Page cropper" hidden>
                            <button type="button" data-detector="ctd" title="Cropper: public (comic-text-detector)" aria-label="Public cropper"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><circle cx="8" cy="8" r="6.2"/><path d="M1.8 8h12.4M8 1.8c2.1 2.2 2.1 10.2 0 12.4M8 1.8c-2.1 2.2-2.1 10.2 0 12.4"/></svg></button>
                            <button type="button" data-detector="db" title="Cropper: DB (line detector)" aria-label="DB cropper"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 1.5v10h10M1.5 4.5h10v10"/></svg></button>
                        </span>
                    </div>
                </section>

                <section class="jp-ocr-section jp-ocr-card">
                    <div class="jp-ocr-whitelist-header">
                        <button id="jp-ocr-whitelist-collapse" class="jp-ocr-whitelist-disclosure" type="button" aria-controls="jp-ocr-whitelist-content" aria-expanded="true"><span class="jp-ocr-disclosure-indicator">&#9656;</span><span>Whitelist mode</span></button>
                        <label class="jp-ocr-toggle-row" style="padding:3px 4px"><input id="jp-ocr-whitelist-mode" type="checkbox" aria-label="Enable whitelist mode"></label>
                    </div>
                    <div id="jp-ocr-whitelist-content" class="jp-ocr-whitelist-content">
                        <p class="jp-ocr-help">Only activate MangaOCR on listed sites.</p>
                        <label style="display:block;margin-top:6px"><span class="jp-ocr-field-label">Allowed sites</span><textarea id="jp-ocr-whitelist" rows="2" spellcheck="false" placeholder="example.com&#10;reader.example.net"></textarea></label>
                        <button id="jp-ocr-add-site" class="secondary" style="margin-top:5px">Add current site</button>
                    </div>
                </section>

                <section class="jp-ocr-section jp-ocr-run-row"><button id="jp-ocr-run-now">OCR visible images now</button><label class="jp-ocr-model-select">Model:<select id="jp-ocr-model"><option value="baberu-ocr">Baberu OCR</option><option value="manga-ocr">Manga OCR</option></select></label></section>

                <section class="jp-ocr-section jp-ocr-action-grid">
                    <div><h2 class="jp-ocr-section-title">Overlays</h2><button id="jp-ocr-toggle-overlays" class="secondary">Hide/show overlays</button><button id="jp-ocr-clear" class="secondary">Clear page OCR</button></div>
                    <div><h2 class="jp-ocr-section-title">Support &amp; cache</h2><button id="jp-ocr-test-server" class="secondary">Test server</button><button id="jp-ocr-clear-cache" class="danger">Clear OCR cache</button></div>
                </section>
            </div>
            <div id="jp-ocr-yomitan-status">Ready.</div>
        `;

        document.body.appendChild(panel);

        // measure after the collapsed size is applied
        panel.classList.toggle("collapsed", STATE.settings.panelCollapsed);
        applyPanelPosition(panel, STATE.settings.panelCollapsed);

        const enabled      = panel.querySelector("#jp-ocr-enabled");
        const settingsHeading = panel.querySelector(".jp-ocr-section-title");
        const minimizeButton = panel.querySelector("#jp-ocr-yomitan-min");
        const collapsedMinimizeButton = minimizeButton.cloneNode(true);
        collapsedMinimizeButton.id = "jp-ocr-yomitan-min-collapsed";
        panel.querySelector("#jp-ocr-yomitan-header").appendChild(collapsedMinimizeButton);
        settingsHeading.classList.add("jp-ocr-settings-heading");
        settingsHeading.appendChild(minimizeButton);
        const outlines     = panel.querySelector("#jp-ocr-outlines");
        const whitelistMode = panel.querySelector("#jp-ocr-whitelist-mode");
        const whitelistDisclosure = panel.querySelector("#jp-ocr-whitelist-collapse");
        const whitelistContent = panel.querySelector("#jp-ocr-whitelist-content");
        const orientation  = panel.querySelector("#jp-ocr-orientation");
        const cache        = panel.querySelector("#jp-ocr-cache");
        const ocrModel     = panel.querySelector("#jp-ocr-model");
        const preload      = panel.querySelector("#jp-ocr-preload");
        const whitelist    = panel.querySelector("#jp-ocr-whitelist");

        enabled.checked       = STATE.settings.enabled;
        outlines.checked      = STATE.settings.showOutlines;
        whitelistMode.checked = STATE.settings.whitelistMode;
        orientation.value     = STATE.settings.orientation;
        cache.value           = STATE.settings.cacheMode;
        ocrModel.value        = STATE.settings.ocrModel;
        preload.value         = STATE.settings.preloadCount;
        whitelist.value       = STATE.settings.whitelist.join("\n");

        const setWhitelistExpanded = (expanded, persist = true) => {
            STATE.settings.whitelistExpanded = expanded;
            whitelistContent.hidden = !expanded;
            whitelistDisclosure.setAttribute("aria-expanded", String(expanded));
            if (persist) saveSettings();
        };
        setWhitelistExpanded(STATE.settings.whitelistExpanded, false);
        whitelistDisclosure.addEventListener("click", () => {
            setWhitelistExpanded(!STATE.settings.whitelistExpanded);
        });

        cache.addEventListener("change", () => {
            STATE.settings.cacheMode = cache.value;
            saveSettings();
            setStatus(`Cache: ${cache.value}.`);
        });

        ocrModel.addEventListener("change", () => { void chooseOcrModel(ocrModel); });
        panel.querySelector("#jp-ocr-cropper").addEventListener("click", (event) => {
            const button = event.target.closest("button[data-detector]");
            if (button) chooseDetector(button.dataset.detector);
        });
        showCropperChoice();
        void offerLocalModels(ocrModel);
        keepLocalModelsCurrent(ocrModel);

        preload.addEventListener("change", () => {
            const n = Math.max(0, Math.min(20, parseInt(preload.value, 10) || 0));
            STATE.settings.preloadCount = n;
            preload.value = n;
            if (n === 0) cancelQueuedPreloads();
            saveSettings();
            setStatus(n ? `Preloading next ${n} image(s).` : "Preload off.");
        });

        const toggleMinimize = () => {
            STATE.settings.panelCollapsed = !STATE.settings.panelCollapsed;
            panel.classList.toggle("collapsed", STATE.settings.panelCollapsed);
            saveSettings();
            // wait for the new size before positioning
            requestAnimationFrame(() => applyPanelPosition(panel, STATE.settings.panelCollapsed));
        };
        minimizeButton.addEventListener("click", toggleMinimize);
        collapsedMinimizeButton.addEventListener("click", toggleMinimize);

        panel.querySelector("#jp-ocr-clear-cache").addEventListener("click", () => {
            const n = clearCache();
            setStatus(`Cache cleared (${n} in memory).`);
        });

        makeDraggable(panel, panel.querySelector("#jp-ocr-yomitan-header"), collapsedMinimizeButton);
        makeDraggable(panel, settingsHeading, minimizeButton);

        enabled.addEventListener("change", () => {
            STATE.settings.enabled = enabled.checked;
            saveSettings();
            scheduleScan();
            refreshStatus();
        });

        outlines.addEventListener("change", () => {
            STATE.settings.showOutlines = outlines.checked;
            saveSettings();
            document.querySelectorAll(".jp-ocr-yomitan-layer").forEach((layer) => {
                layer.classList.toggle("show-outlines", STATE.settings.showOutlines);
            });
        });

        whitelistMode.addEventListener("change", () => {
            STATE.settings.whitelistMode = whitelistMode.checked;
            if (!whitelistMode.checked) setWhitelistExpanded(false, false);
            saveSettings();
            scheduleScan();
            refreshStatus();
        });

        orientation.addEventListener("change", () => {
            STATE.settings.orientation = orientation.value;
            saveSettings();
            resetProcessedImages();
            scheduleScan();
        });

        whitelist.addEventListener("change", () => {
            STATE.settings.whitelist = whitelist.value
                .split("\n")
                .map((line) => line.trim().toLowerCase())
                .filter(Boolean);
            saveSettings();
            scheduleScan();
            refreshStatus();
        });

        panel.querySelector("#jp-ocr-test-server").addEventListener("click", () => {
            setStatus("Testing server...");
            GM_xmlhttpRequest({
                method: "GET",
                url: "http://127.0.0.1:8766/health",
                timeout: 5000,
                onload: (response) => {
                    try {
                        const data = JSON.parse(response.responseText);
                        if (data.ok) {
                            setStatus(`Server OK: ${serverSummary(data)} (port ${data.port})`);
                        } else {
                            setStatus(`Server responded but ok=false: ${response.responseText.slice(0, 80)}`);
                        }
                    } catch {
                        setStatus(`Server returned non-JSON: ${response.responseText.slice(0, 80)}`);
                    }
                },
                onerror:  () => setStatus("Server unreachable. Is server/ocr_server.py running?"),
                ontimeout: () => setStatus("Server connection timed out after 5s."),
            });
        });

        panel.querySelector("#jp-ocr-add-site").addEventListener("click", () => {
            const host = currentHost().toLowerCase();
            if (!STATE.settings.whitelist.includes(host)) {
                STATE.settings.whitelist.push(host);
                whitelist.value = STATE.settings.whitelist.join("\n");
                saveSettings();
            }
            refreshStatus();
            scheduleScan();
        });

        panel.querySelector("#jp-ocr-run-now").addEventListener("click", () => {
            scanVisibleImages(true);
        });

        panel.querySelector("#jp-ocr-toggle-overlays").addEventListener("click", () => {
            STATE.settings.overlayVisible = !STATE.settings.overlayVisible;
            saveSettings();
            document.querySelectorAll(".jp-ocr-yomitan-layer").forEach((layer) => {
                layer.classList.toggle("hidden", !STATE.settings.overlayVisible);
            });
        });

        panel.querySelector("#jp-ocr-clear").addEventListener("click", () => {
            resetProcessedImages();
            setStatus("Cleared OCR overlays for this page.");
        });

        refreshStatus();
    }

    function positionKeysFor(collapsed) {
        return collapsed ? { x: "panelMinX", y: "panelMinY" } : { x: "panelX", y: "panelY" };
    }

    function fitsViewport(x, y, w, h) {
        return x >= 0 && y >= 0 &&
            x <= Math.max(0, window.innerWidth  - w) &&
            y <= Math.max(0, window.innerHeight - h);
    }

    // discard positions that no longer fit the viewport
    function applyPanelPosition(panel, collapsed) {
        const { x: xKey, y: yKey } = positionKeysFor(collapsed);
        const x = STATE.settings[xKey];
        const y = STATE.settings[yKey];
        const w = panel.offsetWidth;
        const h = panel.offsetHeight;

        if (x != null && y != null && fitsViewport(x, y, w, h)) {
            panel.style.left = `${x}px`;
            panel.style.top = `${y}px`;
            panel.style.right = "auto";
            panel.style.bottom = "auto";
        } else {
            panel.style.left = "auto";
            panel.style.top = "auto";
            panel.style.right = "16px";
            panel.style.bottom = "16px";
        }
    }

    function makeDraggable(panel, handle, ignore) {
        let startX = 0, startY = 0, baseLeft = 0, baseTop = 0, dragging = false;
        handle.addEventListener("pointerdown", (e) => {
            if (ignore && (e.target === ignore || ignore.contains(e.target))) return;
            dragging = true;
            const r = panel.getBoundingClientRect();
            baseLeft = r.left; baseTop = r.top;
            startX = e.clientX; startY = e.clientY;
            panel.style.left = `${baseLeft}px`;
            panel.style.top = `${baseTop}px`;
            panel.style.right = "auto";
            panel.style.bottom = "auto";
            handle.setPointerCapture(e.pointerId);
            e.preventDefault();
        });
        handle.addEventListener("pointermove", (e) => {
            if (!dragging) return;
            const maxX = Math.max(0, window.innerWidth - panel.offsetWidth);
            const maxY = Math.max(0, window.innerHeight - panel.offsetHeight);
            const x = Math.min(maxX, Math.max(0, baseLeft + (e.clientX - startX)));
            const y = Math.min(maxY, Math.max(0, baseTop + (e.clientY - startY)));
            panel.style.left = `${x}px`;
            panel.style.top = `${y}px`;
        });
        const end = () => {
            if (!dragging) return;
            dragging = false;
            const { x: xKey, y: yKey } = positionKeysFor(panel.classList.contains("collapsed"));
            STATE.settings[xKey] = parseInt(panel.style.left, 10);
            STATE.settings[yKey] = parseInt(panel.style.top, 10);
            saveSettings();
        };
        handle.addEventListener("pointerup", end);
        handle.addEventListener("pointercancel", end);
    }

    function refreshStatus() {
        if (!STATE.settings.enabled) {
            setStatus("Disabled.", true);
            return;
        }
        if (!isCurrentSiteAllowed()) {
            setStatus(`Blocked by whitelist: ${currentHost()}`, true);
            return;
        }
        setStatus("Enabled. Visible manga images will OCR automatically.", true);
    }

    function resetProcessedImages() {
        document.querySelectorAll("img[data-jp-ocr-state]").forEach((img) => {
            img.removeAttribute("data-jp-ocr-state");
        });
        document.querySelectorAll(".jp-ocr-yomitan-layer").forEach((layer) => {
            layer.remove();
        });
    }

    function scheduleScan() {
        clearTimeout(STATE.scanTimer);
        STATE.scanTimer = setTimeout(() => scanVisibleImages(false), STATE.settings.autoDelayMs);
    }

    // some readers render the page through an image wrapper
    function findHostElement(img) {
        let rect = img.getBoundingClientRect();
        if (rect.width >= STATE.settings.minHostWidth && rect.height >= STATE.settings.minHostHeight) {
            return { host: img, rect };
        }

        let el = img.parentElement;
        while (el && el !== document.body) {
            rect = el.getBoundingClientRect();
            if (rect.width >= STATE.settings.minHostWidth && rect.height >= STATE.settings.minHostHeight) {
                return { host: el, rect };
            }
            el = el.parentElement;
        }

        return null;
    }

    // parent padding shifts overlays; account for contain letterboxing
    function getImageDisplayRect(img, hostRect) {
        const imageRect = img.getBoundingClientRect();
        const box = imageRect.width > 0 && imageRect.height > 0 ? imageRect : hostRect;
        if (!img.naturalWidth || !img.naturalHeight) return box;

        const imgAspect  = img.naturalWidth / img.naturalHeight;
        const hostAspect = box.width / box.height;

        let displayW, displayH, displayX, displayY;
        if (imgAspect < hostAspect) {
            displayH = box.height;
            displayW = box.height * imgAspect;
            displayX = box.left + (box.width - displayW) / 2;
            displayY = box.top;
        } else {
            displayW = box.width;
            displayH = box.width / imgAspect;
            displayX = box.left;
            displayY = box.top + (box.height - displayH) / 2;
        }

        return { left: displayX, top: displayY, width: displayW, height: displayH };
    }

    function getVisibleImageCandidates(force) {
        const all = Array.from(document.images);
        const rejected = { noSrc: 0, tooSmall: 0, alreadyDone: 0, failed: 0, inFlight: 0, noHost: 0, offScreen: 0 };
        const passing = [];

        for (const img of all) {
            const src = resolveAndRememberSrc(img);
            if (!src || src.startsWith("data:")) {
                rejected.noSrc++;
                continue;
            }

            // Site chrome is small either intrinsically (a logo) or on screen (a
            // 30px spinner that is a 512px GIF); a manga page is big both ways.
            // Checking the laid-out box matters because findHostElement lets a
            // small image borrow a big ancestor's size, which is how a loading
            // spinner ends up looking like a page worth reading.
            // Each axis is judged on its own, because a zero means "not measured
            // yet" rather than a real size: before its source loads, <img width=30> measures
            // 30x0 and a page image with no width attribute measures 0x0. Only
            // the second of those may go on to borrow an ancestor.
            const box = img.getBoundingClientRect();
            const tooSmall =
                (img.naturalWidth  > 0 && img.naturalWidth  < MIN_SOURCE_IMAGE_PX) ||
                (img.naturalHeight > 0 && img.naturalHeight < MIN_SOURCE_IMAGE_PX) ||
                (box.width  > 0 && box.width  < STATE.settings.minHostWidth) ||
                (box.height > 0 && box.height < STATE.settings.minHostHeight);
            if (tooSmall) {
                rejected.tooSmall++;
                continue;
            }

            if (!force && !needsImgOcr(img, src)) {
                const state = img.getAttribute("data-jp-ocr-state");
                if (state === "error") rejected.failed++;
                else if (state === "processing") rejected.inFlight++;
                else rejected.alreadyDone++;
                continue;
            }

            const found = findHostElement(img);
            if (!found) {
                rejected.noHost++;
                continue;
            }

            const { host, rect } = found;

            if (rect.bottom < 0 || rect.top > window.innerHeight ||
                rect.right  < 0 || rect.left > window.innerWidth) {
                rejected.offScreen++;
                continue;
            }

            passing.push({ img, src, host });
        }

        if (passing.length === 0) {
            const parts = [`Found ${all.length} img(s).`];
            if (rejected.noSrc)      parts.push(`${rejected.noSrc} no src.`);
            if (rejected.tooSmall)   parts.push(`${rejected.tooSmall} too small.`);
            if (rejected.alreadyDone) parts.push(`${rejected.alreadyDone} already OCR'd.`);
            if (rejected.failed)     parts.push(`${rejected.failed} failed earlier (Ctrl+Shift+O retries).`);
            if (rejected.inFlight)   parts.push(`${rejected.inFlight} still in progress.`);
            if (rejected.noHost)     parts.push(`${rejected.noHost} no visible host container.`);
            if (rejected.offScreen)  parts.push(`${rejected.offScreen} off-screen.`);
            setStatus(parts.join(" "));
        }

        return passing;
    }

    async function scanVisibleImages(force) {
        if (!STATE.settings.enabled && !force) return;
        if (!force && !isCurrentSiteAllowed()) return;

        pruneOrphanOverlays();

        const candidates = getVisibleImageCandidates(force);
        if (candidates.length === 0) return;

        setStatus(`OCR queue: ${candidates.length} image(s)…`);

        for (const candidate of candidates) await processImage(candidate);

        // keep processImage's own message instead of the generic one
    }

    async function processImage({ img, src, host }) {
        if (img.getAttribute("data-jp-ocr-state") === "processing") return;

        console.log(`[JP OCR] processing: ${src}`);
        img.setAttribute("data-jp-ocr-state", "processing");
        cancelQueuedPreloads();
        await acquireRequestSlot(false);

        try {
            const cacheKey = cacheKeyFor(src);
            img.dataset.jpOcrSrc = cacheKey || "";
            const cached = cacheGet(cacheKey);
            if (cached) {
                if (!imageStillMatches(img, cacheKey)) {
                    img.removeAttribute("data-jp-ocr-state");
                    scheduleScan();
                    return;
                }
                setStatus(`OCR (cached): ${cached.items.length} text item(s).`);
                createOverlayForImage(img, host, cached);
                img.setAttribute("data-jp-ocr-state", "done");
                img.dataset.jpOcrSrc = cacheKey || "";
                preloadAhead(img);
                return;
            }

            setStatus(`Fetching image…`);
            let blob = null;
            try {
                blob = await fetchImageAsBlob(src);
                console.log(`[JP OCR] blob: ${blob.size} bytes`);
            } catch (fetchError) {
                console.warn(`[JP OCR] direct fetch failed (${fetchError.message}); letting the server fetch it`);
            }

            const timeout = ocrTimeoutFor(img);
            const model = modelForCacheKey(cacheKey);
            let result;
            if (blob) {
                setStatus(`Sending ${Math.round(blob.size / 1024)} KB to OCR server…`);
                result = await sendImageToOcrServer(blob, model, timeout);
            } else {
                setStatus("Image unreadable from here. Server is fetching it…");
                result = await sendUrlToOcrServer(src, model, timeout);
            }
            console.log(`[JP OCR] response: ok=${result.ok} items=${result.items?.length ?? "n/a"}`);

            if (!result.ok) throw new Error(result.error || "OCR server returned an error.");

            cacheSet(cacheKey, result);
            if (!imageStillMatches(img, cacheKey)) {
                if (img.dataset.jpOcrState === "processing") img.removeAttribute("data-jp-ocr-state");
                scheduleScan();
                return;
            }
            setStatus(`OCR done: ${result.items.length} text item(s) found.`);
            createOverlayForImage(img, host, result);
            img.setAttribute("data-jp-ocr-state", "done");
            img.dataset.jpOcrSrc = cacheKey || "";
            preloadAhead(img);
        } catch (error) {
            console.error("[JP OCR] failed:", error);
            img.setAttribute("data-jp-ocr-state", "error");
            if (error.serverDown) watchForServer();
            else if (error.modelUnavailable) watchForModel(modelForCacheKey(cacheKey));
            else setStatus(`Error: ${error.message}`);
        } finally {
            releaseRequestSlot();
        }
    }

    // the server may be started after the page loaded; poll until it answers so
    // images that failed while it was down are not stuck in the error state
    function watchForServer() {
        setStatus("OCR server unreachable. Retrying when it comes back.", true);
        if (STATE.serverWatchTimer) return;

        const tick = async () => {
            try {
                await serverJson(HEALTH_URL);
                STATE.serverWatchTimer = null;
                retryFailedImages();
            } catch {
                STATE.serverWatchTimer = setTimeout(tick, SERVER_RETRY_MS);
            }
        };
        STATE.serverWatchTimer = setTimeout(tick, SERVER_RETRY_MS);
    }

    // THE DEFAULT MODEL DOWNLOADS ON FIRST SERVER START, so /ocr answers 503 for a
    // minute or two on a fresh install. That is a wait rather than a failure: poll until
    // model reports ready and then retry, instead of leaving every image terminal and
    // making the user reload. Reuses the server-watch timer, so only one poll runs.
    function watchForModel(model) {
        setStatus("Server is still downloading the OCR model. Retrying when it is ready.", true);
        if (STATE.serverWatchTimer) return;

        const tick = async () => {
            try {
                const health = await serverJson(HEALTH_URL);
                const entry = health.models?.[model];
                if (entry?.available) {
                    STATE.serverWatchTimer = null;
                    retryFailedImages();
                    return;
                }
                if (entry?.install?.status === "failed") {
                    STATE.serverWatchTimer = null;
                    setStatus(`Error: ${entry.install.error || "model download failed"}`);
                    return;
                }
            } catch {
                // server went away mid-download; keep polling, watchForServer covers the rest
            }
            STATE.serverWatchTimer = setTimeout(tick, SERVER_RETRY_MS);
        };
        STATE.serverWatchTimer = setTimeout(tick, SERVER_RETRY_MS);
    }

    function retryFailedImages() {
        const failed = document.querySelectorAll('img[data-jp-ocr-state="error"]');
        failed.forEach((img) => img.removeAttribute("data-jp-ocr-state"));
        setStatus(failed.length ? `OCR server is back. Retrying ${failed.length} image(s)…` : "OCR server is back.");
        scanVisibleImages(false);
    }

    function imageStillMatches(img, key) {
        return img.isConnected && cacheKeyFor(resolveImageSrc(img)) === key;
    }

    function fetchImageAsBlob(url) {
        return new Promise((resolve, reject) => {
            GM_xmlhttpRequest({
                method: "GET",
                url,
                responseType: "blob",
                timeout: 30000,
                onload: (response) => {
                    if (response.status >= 200 && response.status < 300) {
                        resolve(response.response);
                    } else {
                        reject(new Error(`Image fetch failed: HTTP ${response.status}`));
                    }
                },
                onerror:  () => reject(new Error("Image fetch network error.")),
                ontimeout: () => reject(new Error("Image fetch timed out.")),
            });
        });
    }

    // a merged chapter strip is OCR'd band by band, so it needs band-many pages of time
    function ocrTimeoutFor(img) {
        if (!img || !img.naturalWidth || !img.naturalHeight) return OCR_TIMEOUT_MS;
        const bands = Math.max(1, Math.round(img.naturalHeight / (img.naturalWidth * 1.5)));
        return Math.min(OCR_MAX_TIMEOUT_MS, OCR_TIMEOUT_MS * bands);
    }

    function sendImageToOcrServer(blob, model = STATE.settings.ocrModel, timeout = OCR_TIMEOUT_MS) {
        const form = new FormData();
        form.append("image", blob, "page.png");
        form.append("model", model);
        if (activeDetector() === "db") form.append("detector", "db");
        return postOcrForm(form, timeout);
    }

    // Some CDNs cannot be read from here at all: rawlazy's serves its images
    // over a chain missing an intermediate, which a browser repairs by chasing
    // the certificate's AIA link but GM_xmlhttpRequest does not, and it sends no
    // CORS header either, so fetch() and canvas are out too. The server can
    // fetch such a URL itself - it repairs the chain the way a browser would.
    function sendUrlToOcrServer(url, model = STATE.settings.ocrModel, timeout = OCR_TIMEOUT_MS) {
        const form = new FormData();
        form.append("image_url", url);
        form.append("referer", location.href);
        form.append("model", model);
        if (activeDetector() === "db") form.append("detector", "db");
        return postOcrForm(form, timeout);
    }

    function postOcrForm(form, timeout) {
        return new Promise((resolve, reject) => {
            GM_xmlhttpRequest({
                method: "POST",
                url: SERVER_URL,
                data: form,
                timeout,
                onload: (response) => {
                    let parsed;
                    try {
                        parsed = JSON.parse(response.responseText);
                    } catch {
                        reject(new Error(`Server returned non-JSON: ${response.responseText.slice(0, 100)}`));
                        return;
                    }
                    // 503 = server is up but the model is still downloading (first run)
                    if (response.status === 503) {
                        reject(Object.assign(new Error(parsed.error || "OCR model is not ready yet."),
                                             { modelUnavailable: true }));
                        return;
                    }
                    resolve(parsed);
                },
                onerror:  () => reject(Object.assign(new Error("Network error reaching OCR server"), { serverDown: true })),
                ontimeout: () => reject(new Error(`OCR server request timed out after ${Math.round(timeout / 1000)}s`)),
            });
        });
    }

    function createOverlayForImage(img, host, result) {
        removeExistingOverlay(img);

        const hostRect   = host.getBoundingClientRect();
        const displayRect = getImageDisplayRect(img, hostRect);

        const layer = document.createElement("div");
        layer.className = "jp-ocr-yomitan-layer";
        layer.dataset.sourceImageId = getImageId(img);
        layer.classList.toggle("hidden", !STATE.settings.overlayVisible);
        layer.classList.toggle("show-outlines", STATE.settings.showOutlines);

        layer.style.left   = `${displayRect.left + window.scrollX}px`;
        layer.style.top    = `${displayRect.top  + window.scrollY}px`;
        layer.style.width  = `${displayRect.width}px`;
        layer.style.height = `${displayRect.height}px`;

        const scaleX = displayRect.width  / result.ocr_width;
        const scaleY = displayRect.height / result.ocr_height;

        // a small box drawn under a bigger one can never be hovered, so the
        // biggest boxes go down first and the smallest end up on top
        const items = [...result.items].sort((a, b) => (b.w * b.h) - (a.w * a.h));

        for (const item of items) {
            const text = String(item.text || "").trim();
            if (!text) continue;

            const isVertical = item.vertical != null
                ? Boolean(item.vertical)
                : STATE.settings.orientation === "vertical";

            const node = document.createElement("div");
            node.className = "jp-ocr-yomitan-text";
            if (!isVertical) node.classList.add("horizontal");

            node.textContent = text;
            node.title = text;

            const x = item.x * scaleX;
            const y = item.y * scaleY;
            const w = Math.max(10, item.w * scaleX);
            const h = Math.max(10, item.h * scaleY);

            node.style.left   = `${x}px`;
            node.style.top    = `${y}px`;
            node.style.width  = `${w}px`;
            node.style.height = `${h}px`;

            const lineHeight = Number(item.line_height);
            // mokuro font size is in source-image pixels
            const fontScale = (scaleX + scaleY) / 2;
            const estimate = isVertical ? w * 0.85 : h * 0.8;
            const sourceFontSize = item.font_size > 0 ? item.font_size * fontScale : estimate;
            let fontSize = sourceFontSize;
            let cssLineHeight = lineHeight;
            if (isVertical) {
                fontSize = fitVerticalFontSize(text, w, h, fontSize * VERTICAL_TEXT_SCALE, lineHeight);
                cssLineHeight = fitVerticalLineHeight(text, w, fontSize, sourceFontSize, lineHeight);
            } else {
                fontSize = fitHorizontalFontSize(text, w, h, fontSize);
            }

            node.style.fontSize = `${Math.max(1, fontSize)}px`;
            if (isVertical && Number.isFinite(cssLineHeight) && cssLineHeight > 0) {
                node.style.lineHeight = String(cssLineHeight);
            }
            if (isVertical && text.split("\n").length === 1) {
                // vertical-rl anchors a lone column on the right; centre it
                node.style.paddingRight = `${Math.max(0, (w - fontSize) / 2)}px`;
            }
            layer.appendChild(node);
        }

        document.body.appendChild(layer);
        console.log(`[JP OCR] overlay: ${result.items.length} item(s) at ${Math.round(displayRect.left)},${Math.round(displayRect.top)} ${Math.round(displayRect.width)}x${Math.round(displayRect.height)}`);
    }

    function fitHorizontalFontSize(text, width, height, fontSize) {
        const lines = text.split("\n");
        const canvas = document.createElement("canvas");
        const context = canvas.getContext("2d");
        if (!context) return fontSize;
        context.font = `${fontSize}px "Noto Sans JP", "Yu Gothic", "Meiryo", sans-serif`;
        const textWidth = Math.max(1, ...lines.map((line) => context.measureText(line).width));
        const textHeight = Math.max(1, fontSize * lines.length);
        // leave room for the hover padding
        const availableWidth = Math.max(1, width - 4);
        const availableHeight = Math.max(1, height - 4);
        return fontSize * Math.min(1, availableWidth / textWidth, availableHeight / textHeight);
    }

    function fitVerticalFontSize(text, width, height, fontSize, lineHeight) {
        const lines = text.split("\n");
        const columns = Math.max(1, lines.length);
        const longestLine = Math.max(1, ...lines.map((line) => [...line].length));
        const columnGap = Number.isFinite(lineHeight) && lineHeight > 0 ? lineHeight : 1;
        const widthLimit = Math.max(1, width - 2) / (columns * columnGap);
        const heightLimit = Math.max(1, height - 2) / longestLine;
        return Math.min(fontSize, widthLimit, heightLimit);
    }

    function fitVerticalLineHeight(text, width, fontSize, sourceFontSize, lineHeight) {
        if (!Number.isFinite(lineHeight) || lineHeight <= 0 || fontSize <= 0) return lineHeight;
        const columns = Math.max(1, text.split("\n").length);
        const preservedGap = lineHeight * (sourceFontSize / fontSize);
        const widthLimit = Math.max(1, width - 2) / (columns * fontSize);
        return Math.max(1, Math.min(preservedGap, widthLimit));
    }

    function removeExistingOverlay(img) {
        const imageId = getImageId(img);
        document.querySelectorAll(`.jp-ocr-yomitan-layer[data-source-image-id="${CSS.escape(imageId)}"]`)
            .forEach((node) => node.remove());
    }

    function getImageId(img) {
        if (!img.dataset.jpOcrImageId) {
            img.dataset.jpOcrImageId = crypto.randomUUID();
        }
        return img.dataset.jpOcrImageId;
    }

    function repositionOverlays() {
        document.querySelectorAll(".jp-ocr-yomitan-layer").forEach((layer) => {
            const imageId = layer.dataset.sourceImageId;
            const img = document.querySelector(`img[data-jp-ocr-image-id="${CSS.escape(imageId)}"]`);

            if (!img) { layer.remove(); return; }

            const found = findHostElement(img);
            if (!found) { layer.remove(); return; }

            const displayRect = getImageDisplayRect(img, found.rect);

            layer.style.left   = `${displayRect.left + window.scrollX}px`;
            layer.style.top    = `${displayRect.top  + window.scrollY}px`;
            layer.style.width  = `${displayRect.width}px`;
            layer.style.height = `${displayRect.height}px`;
        });
    }

    function sleep(ms) {
        return new Promise((resolve) => setTimeout(resolve, ms));
    }

    async function acquireRequestSlot(background) {
        if (!background) STATE.foregroundWaiters += 1;
        try {
            while (STATE.activeRequests >= STATE.maxConcurrentRequests ||
                   (background && STATE.foregroundWaiters > 0)) {
                await sleep(100);
            }
            STATE.activeRequests += 1;
        } finally {
            if (!background) STATE.foregroundWaiters -= 1;
        }
    }

    function releaseRequestSlot() {
        STATE.activeRequests = Math.max(0, STATE.activeRequests - 1);
    }

    let _activated = false;

    function activate() {
        if (_activated) return;
        _activated = true;

        createPanel();

        window.addEventListener("scroll", () => { repositionOverlays(); scheduleScan(); }, { passive: true });
        window.addEventListener("resize", () => {
            repositionOverlays();
            scheduleScan();
            const panel = document.querySelector("#jp-ocr-yomitan-panel");
            if (panel) applyPanelPosition(panel, STATE.settings.panelCollapsed);
        }, { passive: true });

        // A reader that appends <img>s with no width/height has NO layout until
        // they load: the pages measure 0x0 and their container has no height, so
        // the first scan sees nothing to OCR. "load" does not bubble, so catch it
        // on the way down. Without this, nothing is read until a scroll happens
        // to rescan - which is exactly what "it starts working if I scroll"
        // meant on rawlazy, where the reader injects the chapter on a click.
        document.addEventListener("load", (event) => {
            if (event.target instanceof HTMLImageElement) scheduleScan();
        }, true);

        STATE.observer = new MutationObserver(() => scheduleScan());
        STATE.observer.observe(document.documentElement, { childList: true, subtree: true });

        document.addEventListener("keydown", (event) => {
            const modifier = event.ctrlKey || event.metaKey;

            if (modifier && event.shiftKey && event.key.toLowerCase() === "o") {
                event.preventDefault();
                scanVisibleImages(true);
            }

            if (modifier && event.shiftKey && event.key.toLowerCase() === "h") {
                event.preventDefault();
                STATE.settings.overlayVisible = !STATE.settings.overlayVisible;
                saveSettings();
                document.querySelectorAll(".jp-ocr-yomitan-layer").forEach((layer) => {
                    layer.classList.toggle("hidden", !STATE.settings.overlayVisible);
                });
            }
        });

        scheduleScan();
    }

    function boot() {
        GM_registerMenuCommand("MangaOCR: open panel on this site", activate);
        // allow adding a new host while the normal UI is dormant
        document.addEventListener("keydown", (event) => {
            if ((event.ctrlKey || event.metaKey) && event.shiftKey && event.key.toLowerCase() === "y") {
                event.preventDefault();
                activate();
            }
        });

        if (isCurrentSiteAllowed()) {
            activate();
        } else {
            console.log(`[JP OCR] dormant on ${currentHost()}, not whitelisted. Press Ctrl+Shift+Y to show the panel.`);
        }
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", boot);
    } else {
        boot();
    }
})();
