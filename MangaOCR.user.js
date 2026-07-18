// ==UserScript==
// @name         MangaOCR
// @namespace    local.manga-ocr
// @version      1.6.0
// @description  Auto OCRs manga images through a local Python server and injects selectable Japanese text overlays for Yomitan. Draggable/minimizable panel + optional OCR-result cache + background read-ahead preloading.
// @match        *://*/*
// @grant        GM_addStyle
// @grant        GM_xmlhttpRequest
// @grant        GM_getValue
// @grant        GM_setValue
// @connect      127.0.0.1
// @connect      localhost
// @connect      *
// ==/UserScript==

(() => {
    "use strict";

    const SERVER_URL = "http://127.0.0.1:8766/ocr";

    // Hardcoded host whitelist (host suffixes). These sites ALWAYS get the panel,
    // in addition to whatever you add via the GUI. Use this when the panel is
    // hidden on a brand-new site and you can't reach "Add current site" — or just
    // press Ctrl+Shift+Y on the page to force-show the panel. With whitelist mode
    // ON (default), the script is completely dormant (no panel, no scanning) on
    // any host not covered here or in the GUI list.
    const GUI_WHITELIST = [
        // Add sites that should ALWAYS get the panel, e.g.:
        // "example.com",
    ];

    const DEFAULT_SETTINGS = {
        enabled: false,
        whitelistMode: true,
        whitelist: [],
        orientation: "vertical",
        minHostWidth: 240,
        minHostHeight: 240,
        autoDelayMs: 600,
        overlayVisible: true,
        // GUI persistence. panelX/Y is the expanded-panel position; panelMinX/Y
        // is remembered separately for the collapsed (minimized) panel so
        // minimizing always returns to where you last parked it rather than
        // wherever the expanded panel happens to be sitting.
        panelX: null,
        panelY: null,
        panelMinX: null,
        panelMinY: null,
        panelCollapsed: false,
        // "off" | "session" (in-memory) | "persistent" (GM storage, survives restart)
        cacheMode: "session",
        // Warm the OCR cache for the next N images (in document order) in the
        // background after each real OCR, so scrolling/paging ahead is an
        // instant cache hit instead of a multi-second wait. Fetches bytes
        // ourselves via GM_xmlhttpRequest (not the <img> element), so it also
        // works on sites (e.g. some readers) that blank/hide offscreen images to
        // save resources — as long as the image's URL was resolved at least
        // once while it had a real src. 0 disables preloading.
        preloadCount: 3,
    };

    const CACHE_KEY = "jp_ocr_yomitan_cache";
    const CACHE_MAX_ENTRIES = 600; // Persistent-cache entry cap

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
    };

    GM_addStyle(`
        #jp-ocr-yomitan-panel {
            position: fixed;
            z-index: 2147483647;
            right: 16px;
            bottom: 16px;
            width: 285px;
            padding: 12px;
            color: #fff;
            background: rgba(18, 18, 18, 0.94);
            border-radius: 10px;
            box-shadow: 0 8px 28px rgba(0,0,0,0.35);
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            font-size: 13px;
            line-height: 1.35;
        }

        #jp-ocr-yomitan-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            margin-bottom: 8px;
            cursor: move;
            user-select: none;
            -webkit-user-select: none;
        }

        #jp-ocr-yomitan-header .jp-ocr-title {
            font-weight: 700;
        }

        #jp-ocr-yomitan-min {
            width: auto !important;
            margin: 0 !important;
            padding: 2px 9px !important;
            background: #333 !important;
            border-color: #555 !important;
            line-height: 1;
            font-size: 15px;
        }

        #jp-ocr-yomitan-panel.collapsed {
            width: auto;
            padding-bottom: 12px;
        }

        #jp-ocr-yomitan-panel.collapsed #jp-ocr-yomitan-body {
            display: none;
        }

        #jp-ocr-yomitan-panel button,
        #jp-ocr-yomitan-panel select,
        #jp-ocr-yomitan-panel input,
        #jp-ocr-yomitan-panel textarea {
            width: 100%;
            box-sizing: border-box;
            margin-top: 7px;
            padding: 7px;
            border-radius: 6px;
            border: 1px solid #555;
            background: #222;
            color: #fff;
            font-size: 13px;
        }

        #jp-ocr-yomitan-panel button {
            cursor: pointer;
            background: #2d5bd1;
            border-color: #4771df;
        }

        #jp-ocr-yomitan-panel button.secondary {
            background: #333;
            border-color: #555;
        }

        #jp-ocr-yomitan-panel label {
            display: flex;
            gap: 8px;
            align-items: center;
            margin-top: 8px;
        }

        #jp-ocr-yomitan-panel label input {
            width: auto;
            margin: 0;
        }

        #jp-ocr-yomitan-status {
            margin-top: 8px;
            color: #ddd;
            min-height: 18px;
        }

        .jp-ocr-yomitan-layer {
            position: absolute;
            z-index: 2147483000;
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
            color: rgba(0, 0, 0, 0.01);
            background: rgba(255, 255, 255, 0.01);
            border: 1px dashed rgba(60, 120, 255, 0.35);
            overflow: visible;
            white-space: pre;
            font-family: "Noto Sans JP", "Yu Gothic", "Meiryo", sans-serif;
            line-height: 1.1;
            writing-mode: vertical-rl;
            text-orientation: upright;
        }

        .jp-ocr-yomitan-text.horizontal {
            writing-mode: horizontal-tb;
            text-orientation: mixed;
        }

        .jp-ocr-yomitan-text:hover {
            color: #000;
            background: rgba(255, 255, 210, 0.92);
            border: 1px solid rgba(60, 120, 255, 0.9);
            z-index: 2147483500;
            padding: 2px;
            min-width: max-content;
            min-height: max-content;
        }
    `);

    function loadSettings() {
        const saved = GM_getValue("jp_ocr_yomitan_settings", null);
        if (!saved) return { ...DEFAULT_SETTINGS };
        try {
            return { ...DEFAULT_SETTINGS, ...JSON.parse(saved) };
        } catch {
            return { ...DEFAULT_SETTINGS };
        }
    }

    function saveSettings() {
        GM_setValue("jp_ocr_yomitan_settings", JSON.stringify(STATE.settings));
    }

    // ---- OCR-result cache (keyed by image URL) ----------------------------
    // "session"   = in-memory Map only; gone when the tab closes/reloads.
    // "persistent"= also mirrored to GM storage so revisiting a page later
    //               (even after a browser restart) skips fetch + OCR.
    function cacheKeyFor(src) {
        return src && !src.startsWith("data:") ? src.split("#")[0] : null;
    }

    // Lazy-loading placeholders we must NOT treat as the real page image.
    // mod_pagespeed (e.g. some readers) swaps a "lzloader"/blank gif into src and
    // keeps the real CDN URL in data-pagespeed-lazy-src until the panel scrolls
    // into view; other lazyloaders use data-src / data-original / etc.
    const PLACEHOLDER_SRC_RE = /lzloader|lazyload|(?:blank|spacer|loader|loading|1x1)\.(?:gif|png)|placeholder/i;
    const LAZY_SRC_ATTRS = [
        "data-pagespeed-lazy-src", "data-src", "data-original",
        "data-lazy-src", "data-lazy", "data-url", "data-echo",
    ];

    // Best real image URL for an <img>: prefer the first http(s) candidate that
    // isn't a known lazy-load placeholder, checking the live src first (once the
    // lazyloader swaps the real URL in) and then the lazy data-* attributes.
    // Falls back to any non-empty candidate so behaviour is unchanged elsewhere.
    function resolveImageSrc(img) {
        const candidates = [img.currentSrc, img.src];
        for (const attr of LAZY_SRC_ATTRS) candidates.push(img.getAttribute(attr));
        for (const c of candidates) {
            if (c && !c.startsWith("data:") && !PLACEHOLDER_SRC_RE.test(c)) return c;
        }
        return candidates.find(Boolean) || "";
    }

    // Same as resolveImageSrc, but also remembers the last real URL seen for
    // this element. Some sites (e.g. some readers) blank/hide an <img> once it
    // scrolls offscreen to save resources, which would otherwise make the URL
    // unrecoverable for background preloading once it's no longer visible.
    function resolveAndRememberSrc(img) {
        const src = resolveImageSrc(img);
        if (src && !src.startsWith("data:") && !PLACEHOLDER_SRC_RE.test(src)) {
            STATE.knownSrc.set(img, src);
            return src;
        }
        return STATE.knownSrc.get(img) || src;
    }
    function loadPersistentCache() {
        try { return JSON.parse(GM_getValue(CACHE_KEY, "{}")) || {}; } catch { return {}; }
    }
    function savePersistentCache(obj) { GM_setValue(CACHE_KEY, JSON.stringify(obj)); }
    function cacheGet(key) {
        if (!key || STATE.settings.cacheMode === "off") return null;
        if (STATE.memCache.has(key)) return STATE.memCache.get(key);
        if (STATE.settings.cacheMode === "persistent") {
            const hit = loadPersistentCache()[key];
            if (hit && hit.r) { STATE.memCache.set(key, hit.r); return hit.r; }
        }
        return null;
    }
    function cacheSet(key, result) {
        if (!key || STATE.settings.cacheMode === "off") return;
        STATE.memCache.set(key, result);
        if (STATE.settings.cacheMode === "persistent") {
            const store = loadPersistentCache();
            store[key] = { t: Date.now(), r: result };
            const keys = Object.keys(store);
            if (keys.length > CACHE_MAX_ENTRIES) { // Evict oldest write
                keys.sort((a, b) => (store[a].t || 0) - (store[b].t || 0));
                for (let i = 0; i < keys.length - CACHE_MAX_ENTRIES; i++) delete store[keys[i]];
            }
            savePersistentCache(store);
        }
    }
    function clearCache() {
        const n = STATE.memCache.size;
        STATE.memCache.clear();
        savePersistentCache({});
        return n;
    }

    // ---- Read-ahead preloading ---------------------------------------------
    // After OCRing a visible image, warm the cache for the next N images in
    // document order in the background, so scrolling/paging ahead lands on a
    // cache hit instead of a multi-second wait. We fetch the bytes ourselves
    // via GM_xmlhttpRequest (same as the main pipeline) rather than relying on
    // the live <img>, so this keeps working even on sites that blank/hide
    // offscreen images to save resources — as long as resolveAndRememberSrc
    // saw a real URL for that image at some point (e.g. while it briefly
    // scrolled through view, or was rendered ahead of time by the site).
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

    async function preloadOne(key) {
        try {
            await acquireRequestSlot(true);
            if (cacheGet(key)) { releaseRequestSlot(); return; }
            try {
                const blob = await fetchImageAsBlob(key);
                const result = await sendImageToOcrServer(blob);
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
        for (const key of nextPreloadKeys(img)) {
            if (cacheGet(key) || STATE.preloading.has(key)) continue;
            STATE.preloading.add(key);
            preloadOne(key).finally(() => STATE.preloading.delete(key));
        }
    }

    // Auto-mode work filter: OCR an image we've never touched, OR one whose
    // source URL changed (the page reused this <img> for the next page — its old
    // overlay is now stale). Done/error images with an unchanged src are skipped.
    function needsImgOcr(img, src) {
        if (!img.getAttribute("data-jp-ocr-state")) return true;
        const key = cacheKeyFor(src);
        return key != null && img.dataset.jpOcrSrc !== key;
    }

    // Remove overlays whose source image is gone (navigated away) or has
    // collapsed to zero size (hidden by the reader). Clearing the image's OCR
    // state lets it re-OCR (instantly, from cache) if shown again.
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

    // The effective whitelist is the hardcoded GUI_WHITELIST plus whatever the
    // user added through the panel, de-duplicated.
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
                <label>
                    <input id="jp-ocr-enabled" type="checkbox">
                    Enabled
                </label>

                <label>
                    <input id="jp-ocr-whitelist-mode" type="checkbox">
                    Whitelist mode
                </label>

                <select id="jp-ocr-orientation">
                    <option value="vertical">Vertical text (most manga)</option>
                    <option value="horizontal">Horizontal text</option>
                </select>

                <select id="jp-ocr-cache" title="Cache OCR results to skip re-processing images">
                    <option value="off">Cache: off</option>
                    <option value="session">Cache: session (this tab)</option>
                    <option value="persistent">Cache: persistent (saved)</option>
                </select>

                <label title="Warm the cache for upcoming images (in document order) in the background so scrolling/paging ahead is instant. Needs cache on. 0 = off.">
                    Preload next <input id="jp-ocr-preload" type="number" min="0" max="20" step="1" style="width:56px"> image(s)
                </label>

                <textarea id="jp-ocr-whitelist" rows="4" spellcheck="false" placeholder="example.com&#10;raw-site.net"></textarea>

                <button id="jp-ocr-add-site">Add current site</button>
                <button id="jp-ocr-test-server" class="secondary">Test server connection</button>
                <button id="jp-ocr-run-now">OCR visible images now</button>
                <button id="jp-ocr-toggle-overlays" class="secondary">Hide/show overlays</button>
                <button id="jp-ocr-clear" class="secondary">Clear page OCR</button>
                <button id="jp-ocr-clear-cache" class="secondary">Clear OCR cache</button>

                <div id="jp-ocr-yomitan-status"></div>
            </div>
        `;

        document.body.appendChild(panel);

        // Collapsed class must be applied before measuring/positioning so the
        // (auto) collapsed width/height is what gets clamped against.
        panel.classList.toggle("collapsed", STATE.settings.panelCollapsed);
        applyPanelPosition(panel, STATE.settings.panelCollapsed);

        const enabled      = panel.querySelector("#jp-ocr-enabled");
        const whitelistMode = panel.querySelector("#jp-ocr-whitelist-mode");
        const orientation  = panel.querySelector("#jp-ocr-orientation");
        const cache        = panel.querySelector("#jp-ocr-cache");
        const preload      = panel.querySelector("#jp-ocr-preload");
        const whitelist    = panel.querySelector("#jp-ocr-whitelist");

        enabled.checked       = STATE.settings.enabled;
        whitelistMode.checked = STATE.settings.whitelistMode;
        orientation.value     = STATE.settings.orientation;
        cache.value           = STATE.settings.cacheMode;
        preload.value         = STATE.settings.preloadCount;
        whitelist.value       = STATE.settings.whitelist.join("\n");

        cache.addEventListener("change", () => {
            STATE.settings.cacheMode = cache.value;
            saveSettings();
            setStatus(`Cache: ${cache.value}.`);
        });

        preload.addEventListener("change", () => {
            const n = Math.max(0, Math.min(20, parseInt(preload.value, 10) || 0));
            STATE.settings.preloadCount = n;
            preload.value = n;
            saveSettings();
            setStatus(n ? `Preloading next ${n} image(s).` : "Preload off.");
        });

        panel.querySelector("#jp-ocr-yomitan-min").addEventListener("click", () => {
            STATE.settings.panelCollapsed = !STATE.settings.panelCollapsed;
            panel.classList.toggle("collapsed", STATE.settings.panelCollapsed);
            saveSettings();
            // Jump to wherever this state (minimized vs. expanded) was last
            // parked, rather than leaving the panel at the other state's spot.
            // Next frame so the just-toggled size is measurable.
            requestAnimationFrame(() => applyPanelPosition(panel, STATE.settings.panelCollapsed));
        });

        panel.querySelector("#jp-ocr-clear-cache").addEventListener("click", () => {
            const n = clearCache();
            setStatus(`Cache cleared (${n} in memory).`);
        });

        makeDraggable(panel, panel.querySelector("#jp-ocr-yomitan-header"), panel.querySelector("#jp-ocr-yomitan-min"));

        enabled.addEventListener("change", () => {
            STATE.settings.enabled = enabled.checked;
            saveSettings();
            scheduleScan();
            refreshStatus();
        });

        whitelistMode.addEventListener("change", () => {
            STATE.settings.whitelistMode = whitelistMode.checked;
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
                            setStatus(`Server OK: ${data.service} on port ${data.port}`);
                        } else {
                            setStatus(`Server responded but ok=false: ${response.responseText.slice(0, 80)}`);
                        }
                    } catch {
                        setStatus(`Server returned non-JSON: ${response.responseText.slice(0, 80)}`);
                    }
                },
                onerror:  () => setStatus("Server unreachable — is ocr_server.py running?"),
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

    // Which saved-position settings keys apply for a given collapsed state —
    // minimized and expanded are remembered independently.
    function positionKeysFor(collapsed) {
        return collapsed ? { x: "panelMinX", y: "panelMinY" } : { x: "panelX", y: "panelY" };
    }

    function fitsViewport(x, y, w, h) {
        return x >= 0 && y >= 0 &&
            x <= Math.max(0, window.innerWidth  - w) &&
            y <= Math.max(0, window.innerHeight - h);
    }

    // Position the panel from its saved coords for the given collapsed state.
    // Falls back to the CSS default (bottom-right corner) when never
    // positioned before, or when the remembered spot no longer fits the
    // current viewport (window resized/zoomed, different monitor, etc.) —
    // otherwise the panel could end up permanently off-screen.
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

    // Drag the panel by its header. `ignore` is the minimize button (so clicking
    // it doesn't start a drag).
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

    // Walk up from an img element to find the nearest ancestor that is large
    // enough to be the visible page container (for sites that hide the <img>
    // and display it via a wrapper div instead).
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

    // Calculate where the image is actually rendered within its host element.
    // Assumes the reader uses contain-style scaling (most manga readers do).
    function getImageDisplayRect(img, hostRect) {
        if (!img.naturalWidth || !img.naturalHeight) return hostRect;

        const imgAspect  = img.naturalWidth / img.naturalHeight;
        const hostAspect = hostRect.width / hostRect.height;

        let displayW, displayH, displayX, displayY;
        if (imgAspect < hostAspect) {
            // Portrait image in a wider host — letterboxed on sides.
            displayH = hostRect.height;
            displayW = hostRect.height * imgAspect;
            displayX = hostRect.left + (hostRect.width - displayW) / 2;
            displayY = hostRect.top;
        } else {
            // Landscape image in a taller host — letterboxed top/bottom.
            displayW = hostRect.width;
            displayH = hostRect.width / imgAspect;
            displayX = hostRect.left;
            displayY = hostRect.top + (hostRect.height - displayH) / 2;
        }

        return { left: displayX, top: displayY, width: displayW, height: displayH };
    }

    function getVisibleImageCandidates(force) {
        const all = Array.from(document.images);
        const rejected = { noSrc: 0, alreadyDone: 0, noHost: 0, offScreen: 0 };
        const passing = [];

        for (const img of all) {
            const src = resolveAndRememberSrc(img);
            if (!src || src.startsWith("data:")) {
                rejected.noSrc++;
                continue;
            }

            if (!force && !needsImgOcr(img, src)) {
                rejected.alreadyDone++;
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
            if (rejected.alreadyDone) parts.push(`${rejected.alreadyDone} already OCR'd.`);
            if (rejected.noHost)     parts.push(`${rejected.noHost} no visible host container.`);
            if (rejected.offScreen)  parts.push(`${rejected.offScreen} off-screen.`);
            setStatus(parts.join(" "));
        }

        return passing;
    }

    async function scanVisibleImages(force) {
        if (!STATE.settings.enabled && !force) return;
        if (!force && !isCurrentSiteAllowed()) return;

        // Drop overlays left behind by images the page swapped out/hidden
        // (e.g. after navigating to the next page) before drawing anything new.
        pruneOrphanOverlays();

        const candidates = getVisibleImageCandidates(force);
        if (candidates.length === 0) return;

        setStatus(`OCR queue: ${candidates.length} image(s)…`);

        for (const candidate of candidates) await processImage(candidate);

        refreshStatus();
    }

    async function processImage({ img, src, host }) {
        if (img.getAttribute("data-jp-ocr-state") === "processing") return;

        console.log(`[JP OCR] processing: ${src}`);
        img.setAttribute("data-jp-ocr-state", "processing");
        await acquireRequestSlot(false);

        try {
            const cacheKey = cacheKeyFor(src);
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
            const blob = await fetchImageAsBlob(src);
            console.log(`[JP OCR] blob: ${blob.size} bytes`);

            setStatus(`Sending ${Math.round(blob.size / 1024)} KB to OCR server…`);
            const result = await sendImageToOcrServer(blob);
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
            setStatus(`Error: ${error.message}`);
            img.setAttribute("data-jp-ocr-state", "error");
        } finally {
            releaseRequestSlot();
        }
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

    function sendImageToOcrServer(blob) {
        const form = new FormData();
        form.append("image", blob, "page.png");

        return new Promise((resolve, reject) => {
            GM_xmlhttpRequest({
                method: "POST",
                url: SERVER_URL,
                data: form,
                timeout: 60000,
                onload: (response) => {
                    try {
                        resolve(JSON.parse(response.responseText));
                    } catch {
                        reject(new Error(`Server returned non-JSON: ${response.responseText.slice(0, 100)}`));
                    }
                },
                onerror:  () => reject(new Error("Network error reaching OCR server")),
                ontimeout: () => reject(new Error("OCR server request timed out after 60s")),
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

        layer.style.left   = `${displayRect.left + window.scrollX}px`;
        layer.style.top    = `${displayRect.top  + window.scrollY}px`;
        layer.style.width  = `${displayRect.width}px`;
        layer.style.height = `${displayRect.height}px`;

        const scaleX = displayRect.width  / result.ocr_width;
        const scaleY = displayRect.height / result.ocr_height;

        for (const item of result.items) {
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

            const fontSize = isVertical
                ? Math.max(12, Math.min(32, w * 0.85))
                : Math.max(12, Math.min(30, h * 0.8));

            node.style.fontSize = `${fontSize}px`;
            layer.appendChild(node);
        }

        document.body.appendChild(layer);
        console.log(`[JP OCR] overlay: ${result.items.length} item(s) at ${Math.round(displayRect.left)},${Math.round(displayRect.top)} ${Math.round(displayRect.width)}x${Math.round(displayRect.height)}`);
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

    // Build the panel + wire up scanning. Idempotent. Called automatically on
    // whitelisted sites, or on demand via the Ctrl+Shift+Y force-show hotkey.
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
        // Force-show hotkey is ALWAYS available, even on a non-whitelisted site,
        // so you can bring up the panel and "Add current site" without editing the
        // script (otherwise the whitelist would be a chicken-and-egg trap).
        document.addEventListener("keydown", (event) => {
            if ((event.ctrlKey || event.metaKey) && event.shiftKey && event.key.toLowerCase() === "y") {
                event.preventDefault();
                activate();
            }
        });

        if (isCurrentSiteAllowed()) {
            activate();
        } else {
            console.log(`[JP OCR] dormant on ${currentHost()} — not whitelisted. Press Ctrl+Shift+Y to show the panel.`);
        }
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", boot);
    } else {
        boot();
    }
})();
