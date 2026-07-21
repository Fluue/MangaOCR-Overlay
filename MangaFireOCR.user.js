// ==UserScript==
// @name         MangaFire OCR
// @namespace    local.mangafire-ocr
// @version      1.8.3
// @description  Descrambles mangafire.to page images and OCRs them through the local Python server so Yomitan can read the Japanese text. Works around the site's blocked devtools and scrambled images. Draggable/minimizable panel + optional OCR-result cache.
// @match        *://mangafire.to/*
// @match        *://*.mangafire.to/*
// @run-at       document-start
// @grant        GM_addStyle
// @grant        GM_xmlhttpRequest
// @grant        GM_getValue
// @grant        GM_setValue
// @connect      127.0.0.1
// @connect      localhost
// @connect      mfcdn1.xyz
// @connect      mfcdn.nl
// @connect      mfcdn.org
// @connect      *
// ==/UserScript==

/* Capture the reader's signed response, then descramble and OCR its page images. */

(() => {
    "use strict";

    const SERVER_URL = "http://127.0.0.1:8766/ocr";
    const HEALTH_URL = "http://127.0.0.1:8766/health";

    const PIECE_SIZE = 200;
    const MIN_SPLIT_COUNT = 5;

    const DEFAULT_SETTINGS = {
        enabled: true,
        orientation: "vertical",
        overlayVisible: true,
        showOutlines: false,
        minSize: 200,
        autoDelayMs: 700,
        // leave non-Japanese chapters dormant
        requireJapanese: true,
        preloadCount: 0,
        panelX: null,
        panelY: null,
        panelMinX: null,
        panelMinY: null,
        panelCollapsed: false,
        cacheMode: "session",
    };

    const CACHE_KEY = "mf_ocr_cache";
    // invalidates persistent OCR from older script/model versions
    const CACHE_VERSION = "1.7.0";
    const CACHE_MAX_ENTRIES = 600;
    const CACHE_MAX_BYTES = 12 * 1024 * 1024;

    // defensive host gate; update if MangaFire moves domains
    const GUI_WHITELIST = ["mangafire.to"];

    function hostAllowed() {
        const host = location.hostname.toLowerCase();
        return GUI_WHITELIST.some((n) => host === n || host.endsWith(`.${n}`));
    }

    function currentLanguage() {
        const m = location.pathname.match(/\/read\/[^/]+\/([a-z]{2,3})(?:\/|$)/i);
        return m ? m[1].toLowerCase() : null;
    }

    function languageAllowed() {
        if (!STATE.settings.requireJapanese) return true;
        const lang = currentLanguage();
        return lang == null || lang === "ja";
    }

    const STATE = {
        settings: loadSettings(),
        offsets: new Map(),
        captures: [],
        scanTimer: null,
        activeRequests: 0,
        maxConcurrentRequests: 1,
        foregroundWaiters: 0,
        memCache: new Map(),
        preloading: new Set(),
        preloadGeneration: 0,
    };

    // capture URL-to-offset mappings from the reader response

    function ingestApiPayload(text, sourceUrl) {
        let data;
        try { data = JSON.parse(text); } catch { return; }
        const result = data && (data.result || data.data || data);
        const images = result && result.images;
        if (!Array.isArray(images)) return;

        let added = 0;
        images.forEach((entry, index) => {
            if (!Array.isArray(entry)) return;
            const url = entry[0];
            // matches Mihon's entry[2] offset
            const offset = Number(entry[2] != null ? entry[2] : 0) || 0;
            if (typeof url !== "string") return;
            STATE.offsets.set(stripHash(url), offset);
            STATE.captures.push({ index, url, offset });
            added++;
        });

        if (added) {
            console.log(`[MF OCR] captured ${added} page(s) from ${sourceUrl}`);
            refreshInspector();
            scheduleScan();
        }
    }

    function looksLikeReadApi(url) {
        return typeof url === "string" && /\/ajax\/read\//.test(url);
    }

    function installApiHooks() {
        const _fetch = window.fetch;
        if (_fetch) {
            window.fetch = function (...args) {
                const req = args[0];
                const url = typeof req === "string" ? req : (req && req.url) || "";
                const p = _fetch.apply(this, args);
                if (looksLikeReadApi(url)) {
                    p.then((res) => { res.clone().text().then((t) => ingestApiPayload(t, url)); })
                     .catch(() => {});
                }
                return p;
            };
        }

        // the page's jQuery uses XMLHttpRequest
        const XHR = window.XMLHttpRequest;
        const _open = XHR.prototype.open;
        const _send = XHR.prototype.send;
        XHR.prototype.open = function (method, url, ...rest) {
            this.__mfUrl = url;
            return _open.call(this, method, url, ...rest);
        };
        XHR.prototype.send = function (...args) {
            if (looksLikeReadApi(this.__mfUrl)) {
                this.addEventListener("load", () => {
                    try { ingestApiPayload(this.responseText, this.__mfUrl); } catch {}
                });
            }
            return _send.apply(this, args);
        };
    }

    // install before the reader requests page metadata
    if (hostAllowed() && languageAllowed()) installApiHooks();

    // ported from Mihon's ImageInterceptor.kt

    function ceilDiv(a, b) { return Math.floor((a + b - 1) / b); }
    function stripHash(u) { return String(u).split("#")[0]; }

    function descrambleToCanvas(bitmap, offset) {
        const width = bitmap.width;
        const height = bitmap.height;

        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext("2d");

        if (!offset || offset <= 0) {
            ctx.drawImage(bitmap, 0, 0);
            return canvas;
        }

        const pieceWidth = Math.min(PIECE_SIZE, ceilDiv(width, MIN_SPLIT_COUNT));
        const pieceHeight = Math.min(PIECE_SIZE, ceilDiv(height, MIN_SPLIT_COUNT));
        const xMax = ceilDiv(width, pieceWidth) - 1;
        const yMax = ceilDiv(height, pieceHeight) - 1;

        for (let y = 0; y <= yMax; y++) {
            for (let x = 0; x <= xMax; x++) {
                const xDst = pieceWidth * x;
                const yDst = pieceHeight * y;
                const w = Math.min(pieceWidth, width - xDst);
                const h = Math.min(pieceHeight, height - yDst);

                const xSrc = pieceWidth * (x === xMax ? x : ((xMax - x + offset) % xMax));
                const ySrc = pieceHeight * (y === yMax ? y : ((yMax - y + offset) % yMax));

                ctx.drawImage(bitmap, xSrc, ySrc, w, h, xDst, yDst, w, h);
            }
        }
        return canvas;
    }

    function canvasToBlob(canvas) {
        return new Promise((resolve, reject) => {
            canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("toBlob failed"))), "image/jpeg", 0.92);
        });
    }

    function fetchBitmap(url) {
        return new Promise((resolve, reject) => {
            GM_xmlhttpRequest({
                method: "GET",
                url,
                responseType: "blob",
                timeout: 30000,
                onload: async (response) => {
                    if (response.status < 200 || response.status >= 300) {
                        return reject(new Error(`HTTP ${response.status} fetching image`));
                    }
                    try {
                        const blob = response.response;
                        if (window.createImageBitmap) {
                            resolve(await createImageBitmap(blob));
                        } else {
                            const img = new Image();
                            img.onload = () => resolve(img);
                            img.onerror = () => reject(new Error("decode failed"));
                            img.src = URL.createObjectURL(blob);
                        }
                    } catch (e) { reject(e); }
                },
                onerror: () => reject(new Error("network error fetching image")),
                ontimeout: () => reject(new Error("image fetch timed out")),
            });
        });
    }


    function getReaderElements() {
            // pages may be images or already-descrambled canvases
        const els = [...document.querySelectorAll("#page-wrapper img, #page-wrapper canvas, .page img, .page canvas")];
        if (els.length === 0) {
            els.push(...document.querySelectorAll("img, canvas"));
        }
        const min = STATE.settings.minSize;
        return els.filter((el) => {
            const r = el.getBoundingClientRect();
            if (r.width < min || r.height < min) return false;
            if (r.bottom < 0 || r.top > innerHeight || r.right < 0 || r.left > innerWidth) return false;
            return true;
        });
    }

    function intrinsicSize(el) {
        if (el.tagName === "CANVAS") return { w: el.width, h: el.height };
        return { w: el.naturalWidth || el.width, h: el.naturalHeight || el.height };
    }

    async function getCleanBlob(el) {
        if (el.tagName === "CANVAS") {
            try {
                return await canvasToBlob(el);
            } catch (e) {
                // a tainted canvas may still have a usable source URL
                throw new Error("canvas is tainted, cannot read pixels: " + e.message);
            }
        }

        const src = el.currentSrc || el.src || el.dataset.src || "";
        if (!src || src.startsWith("data:")) throw new Error("img has no usable src");
        const key = stripHash(src);
        const offset = STATE.offsets.has(key) ? STATE.offsets.get(key) : 0;
        const bitmap = await fetchBitmap(src);
        const canvas = descrambleToCanvas(bitmap, offset);
        if (bitmap.close) bitmap.close();
        return await canvasToBlob(canvas);
    }


    function sendToOcr(blob) {
        const form = new FormData();
        form.append("image", blob, "page.jpg");
        return new Promise((resolve, reject) => {
            GM_xmlhttpRequest({
                method: "POST",
                url: SERVER_URL,
                data: form,
                timeout: 120000,
                onload: (r) => {
                    try { resolve(JSON.parse(r.responseText)); }
                    catch { reject(new Error("server returned non-JSON: " + r.responseText.slice(0, 120))); }
                },
                onerror: () => reject(new Error("cannot reach OCR server — is ocr_server.py running?")),
                ontimeout: () => reject(new Error("OCR server timed out")),
            });
        });
    }

    function elementId(el) {
        if (!el.dataset.mfOcrId) el.dataset.mfOcrId = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()));
        return el.dataset.mfOcrId;
    }

    function displayRectFor(el) {
        const r = el.getBoundingClientRect();
        const { w: nw, h: nh } = intrinsicSize(el);
        if (!nw || !nh) return { left: r.left, top: r.top, width: r.width, height: r.height };
        const imgAspect = nw / nh;
        const boxAspect = r.width / r.height;
        let dw, dh, dx, dy;
        if (imgAspect < boxAspect) {
            dh = r.height; dw = r.height * imgAspect;
            dx = r.left + (r.width - dw) / 2; dy = r.top;
        } else {
            dw = r.width; dh = r.width / imgAspect;
            dx = r.left; dy = r.top + (r.height - dh) / 2;
        }
        return { left: dx, top: dy, width: dw, height: dh };
    }

    function removeOverlay(el) {
        const id = elementId(el);
        document.querySelectorAll(`.mf-ocr-layer[data-src="${CSS.escape(id)}"]`).forEach((n) => n.remove());
    }

    function buildOverlay(el, result) {
        removeOverlay(el);
        const dr = displayRectFor(el);
        const layer = document.createElement("div");
        layer.className = "mf-ocr-layer";
        layer.dataset.src = elementId(el);
        layer.classList.toggle("hidden", !STATE.settings.overlayVisible);
        layer.classList.toggle("show-outlines", STATE.settings.showOutlines);
        layer.style.left = `${dr.left + scrollX}px`;
        layer.style.top = `${dr.top + scrollY}px`;
        layer.style.width = `${dr.width}px`;
        layer.style.height = `${dr.height}px`;

        const sx = dr.width / result.ocr_width;
        const sy = dr.height / result.ocr_height;
        const fontScale = (sx + sy) / 2;

        for (const item of result.items) {
            const text = String(item.text || "").replace(/\s+$/g, "");
            if (!text) continue;
            const vertical = item.vertical != null ? item.vertical : (STATE.settings.orientation === "vertical");
            const node = document.createElement("div");
            node.className = "mf-ocr-text" + (vertical ? "" : " horizontal");
            node.textContent = text;
            node.title = text;
            const w = Math.max(8, item.w * sx);
            const h = Math.max(8, item.h * sy);
            node.style.left = `${item.x * sx}px`;
            node.style.top = `${item.y * sy}px`;
            node.style.width = `${w}px`;
            node.style.height = `${h}px`;
            // older servers do not return mokuro's measured font size
            const estimate = vertical ? w * 0.85 : h * 0.8;
            const fontPx = item.font_size ? item.font_size * fontScale : estimate;
            node.style.fontSize = `${Math.max(1, fontPx)}px`;
            layer.appendChild(node);
        }
        document.body.appendChild(layer);
    }

    async function processElement(el) {
        if (el.dataset.mfOcrState === "processing") return;
        el.dataset.mfOcrState = "processing";
        cancelQueuedPreloads();
        await acquireRequestSlot(false);
        try {
            const key = cacheKeyFor(el);
            const cached = cacheGet(key);
            if (cached) {
                buildOverlay(el, cached);
                el.dataset.mfOcrState = "done";
                el.dataset.mfOcrSrc = key || "";
                setStatus(`OCR (cached): ${cached.items.length} text item(s).`);
                preloadAhead(key);
                return;
            }
            setStatus("Building clean image…");
            const blob = await getCleanBlob(el);
            setStatus(`OCR ${Math.round(blob.size / 1024)} KB…`);
            const result = await sendToOcr(blob);
            if (!result.ok) throw new Error(result.error || "OCR error");
            cacheSet(key, result);
            if (!elementStillMatches(el, key)) {
                if (el.dataset.mfOcrState === "processing") el.removeAttribute("data-mf-ocr-state");
                scheduleScan();
                return;
            }
            buildOverlay(el, result);
            el.dataset.mfOcrState = "done";
            el.dataset.mfOcrSrc = key || "";
            setStatus(`OCR done: ${result.items.length} text item(s).`);
            preloadAhead(key);
        } catch (e) {
            console.error("[MF OCR]", e);
            el.dataset.mfOcrState = "error";
            setStatus("Error: " + e.message);
        } finally {
            releaseRequestSlot();
        }
    }

    async function scan(force) {
        if (!STATE.settings.enabled && !force) return;
        if (!languageAllowed()) {
            const lang = (currentLanguage() || "?").toUpperCase();
            setStatus(`Idle — chapter language is ${lang}, not JA. Turn off "Only Japanese" to override.`);
            return;
        }
        pruneOrphanOverlays();
        // normal scans skip pages already processed
        const els = getReaderElements().filter((el) => force || needsOcr(el));
        if (els.length === 0) return;
        for (const el of els) await processElement(el);
    }

    // reused page elements need fresh OCR; unchanged ones avoid scan loops
    function needsOcr(el) {
        if (!el.dataset.mfOcrState) return true;
        const key = cacheKeyFor(el);
        return key != null && el.dataset.mfOcrSrc !== key;
    }

    function scheduleScan() {
        clearTimeout(STATE.scanTimer);
        STATE.scanTimer = setTimeout(() => scan(false), STATE.settings.autoDelayMs);
    }

    // reader metadata includes the chapter's URLs and offsets

    function orderedPageUrls() {
        const seen = new Set();
        const list = [];
        for (const c of STATE.captures) {
            const k = cacheKeyForUrl(c.url);
            if (seen.has(k)) continue;
            seen.add(k);
            list.push({ key: k, url: c.url, offset: c.offset });
        }
        return list;
    }

    function cancelQueuedPreloads() {
        STATE.preloadGeneration += 1;
    }

    async function preloadOne(page, generation) {
        try {
            await acquireRequestSlot(true);
            if (generation !== STATE.preloadGeneration) { releaseRequestSlot(); return; }
            if (cacheGet(page.key)) { releaseRequestSlot(); return; }
            try {
                const bitmap = await fetchBitmap(page.url);
                const canvas = descrambleToCanvas(bitmap, page.offset);
                if (bitmap.close) bitmap.close();
                const blob = await canvasToBlob(canvas);
                const result = await sendToOcr(blob);
                if (result && result.ok) cacheSet(page.key, result);
            } finally {
                releaseRequestSlot();
            }
        } catch (e) {
            console.debug("[MF OCR] preload skipped", page.url, e && e.message);
        }
    }

    function preloadAhead(currentKey) {
        const n = STATE.settings.preloadCount | 0;
        if (n <= 0 || !currentKey) return;
        if (!STATE.settings.enabled || !languageAllowed()) return;
        if (STATE.settings.cacheMode === "off") return;
        const list = orderedPageUrls();
        const idx = list.findIndex((p) => p.key === currentKey);
        if (idx < 0) return;
        const generation = STATE.preloadGeneration;
        for (let i = idx + 1; i <= idx + n && i < list.length; i++) {
            const page = list[i];
            if (cacheGet(page.key) || STATE.preloading.has(page.key)) continue;
            STATE.preloading.add(page.key);
            preloadOne(page, generation).finally(() => STATE.preloading.delete(page.key));
        }
    }

    function repositionOverlays() {
        document.querySelectorAll(".mf-ocr-layer").forEach((layer) => {
            const el = document.querySelector(`[data-mf-ocr-id="${CSS.escape(layer.dataset.src)}"]`);
            if (!el) { layer.remove(); return; }
            const dr = displayRectFor(el);
            layer.style.left = `${dr.left + scrollX}px`;
            layer.style.top = `${dr.top + scrollY}px`;
            layer.style.width = `${dr.width}px`;
            layer.style.height = `${dr.height}px`;
        });
    }

    function resetProcessed() {
        document.querySelectorAll("[data-mf-ocr-state]").forEach((el) => el.removeAttribute("data-mf-ocr-state"));
        document.querySelectorAll(".mf-ocr-layer").forEach((l) => l.remove());
    }


    function loadSettings() {
        try { return { ...DEFAULT_SETTINGS, ...JSON.parse(GM_getValue("mf_ocr_settings", "{}")) }; }
        catch { return { ...DEFAULT_SETTINGS }; }
    }
    function saveSettings() { GM_setValue("mf_ocr_settings", JSON.stringify(STATE.settings)); }

    function cacheKeyForUrl(src) {
        return src && !src.startsWith("data:") ? `${CACHE_VERSION}:${stripHash(src)}` : null;
    }

    function cacheKeyFor(el) {
        if (!el || el.tagName === "CANVAS") return null;
        return cacheKeyForUrl(el.currentSrc || el.src || el.dataset.src || "");
    }

    function elementStillMatches(el, key) {
        return el.isConnected && (el.tagName === "CANVAS" || cacheKeyFor(el) === key);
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

    // carousel pages remain in the DOM after moving offscreen
    function pruneOrphanOverlays() {
        document.querySelectorAll(".mf-ocr-layer").forEach((layer) => {
            const el = document.querySelector(`[data-mf-ocr-id="${CSS.escape(layer.dataset.src)}"]`);
            if (!el || !el.isConnected) { layer.remove(); return; }
            const r = el.getBoundingClientRect();
            const offscreen = r.bottom <= 0 || r.top >= innerHeight || r.right <= 0 || r.left >= innerWidth;
            if (r.width === 0 || r.height === 0 || offscreen) {
                layer.remove();
                el.removeAttribute("data-mf-ocr-state");
            }
        });
    }

    // carousel page changes do not emit mutations or scroll events
    const RECONCILE_MS = 400;
    let _lastReaderSig = null;

    function readerSignature() {
        return getReaderElements().map((el) => cacheKeyFor(el) || el.tagName).join("|");
    }

    function reconcileTick() {
        if (document.hidden) return;
        repositionOverlays();
        pruneOrphanOverlays();
        if (!STATE.settings.enabled) { _lastReaderSig = null; return; }
        const sig = readerSignature();
        if (sig !== _lastReaderSig) {
            _lastReaderSig = sig;
            scan(false);
        }
    }

    function idleStatusText() {
        if (!STATE.settings.enabled) return "Disabled.";
        if (!languageAllowed()) return `Idle — language is ${(currentLanguage() || "?").toUpperCase()}, not JA.`;
        return "Ready.";
    }
    function reflectLanguageStatus() {
        const n = document.querySelector("#mf-ocr-status");
        if (n) n.textContent = idleStatusText();
    }

    let _statusTimer = null;
    function setStatus(msg) {
        const n = document.querySelector("#mf-ocr-status");
        if (n) n.textContent = msg;
        clearTimeout(_statusTimer);
        _statusTimer = setTimeout(() => { if (n) n.textContent = idleStatusText(); }, 6000);
    }

    function refreshInspector() {
        const n = document.querySelector("#mf-ocr-inspect");
        if (!n) return;
        if (STATE.captures.length === 0) { n.textContent = "No page URLs captured yet — open/scroll the reader."; return; }
        n.textContent = STATE.captures
            .map((c) => `#${c.index} off=${c.offset}  ${c.url}`)
            .join("\n");
    }

    function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

    async function acquireRequestSlot(background) {
        if (!background) STATE.foregroundWaiters++;
        try {
            while (STATE.activeRequests >= STATE.maxConcurrentRequests ||
                   (background && STATE.foregroundWaiters > 0)) {
                await sleep(100);
            }
            STATE.activeRequests++;
        } finally {
            if (!background) STATE.foregroundWaiters--;
        }
    }

    function releaseRequestSlot() {
        STATE.activeRequests = Math.max(0, STATE.activeRequests - 1);
    }

    function buildPanel() {
        GM_addStyle(`
            #mf-ocr-panel{position:fixed;z-index:2147483647;right:14px;bottom:14px;width:340px;
                padding:0;color:#e8eaed;background:#131324;border:1px solid #292941;border-radius:2px;
                box-shadow:0 14px 36px rgba(0,0,0,.42);font:12px/1.35 system-ui,Segoe UI,sans-serif;}
            #mf-ocr-header{display:none;align-items:center;justify-content:space-between;gap:8px;
                margin:0;padding:11px 12px;background:#1b1b31;border-bottom:1px solid #34344f;
                cursor:move;user-select:none;-webkit-user-select:none;}
            #mf-ocr-panel.collapsed #mf-ocr-header{display:flex;}
            #mf-ocr-header .mf-ocr-title{font-weight:700;}
            #mf-ocr-min,#mf-ocr-min-collapsed{width:auto !important;margin:0 !important;padding:2px 8px !important;
                border-radius:6px;border:1px solid #2d2d4a;background:#131324 !important;color:#fff;font-size:15px;line-height:1;cursor:pointer;}
            #mf-ocr-panel.collapsed{width:auto;}
            #mf-ocr-panel.collapsed #mf-ocr-body,#mf-ocr-panel.collapsed #mf-ocr-status{display:none;}
            #mf-ocr-body{padding:12px;}
            #mf-ocr-panel .mf-section + .mf-section{margin-top:12px;}
            #mf-ocr-panel .mf-section-title{margin:0 0 7px;color:#a1a1aa;font-size:10px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;}
            #mf-ocr-panel .mf-settings-heading{display:flex;align-items:center;justify-content:space-between;cursor:move;user-select:none;-webkit-user-select:none;}
            #mf-ocr-panel button,#mf-ocr-panel select,#mf-ocr-panel input{box-sizing:border-box;margin-top:0;padding:6px 8px;border-radius:8px;border:1px solid #454c58;background:#252a31;color:#e8eaed;font-size:12px;}
            #mf-ocr-panel button{width:100%;cursor:pointer;background:#385dca;border-color:#5476dc;}
            #mf-ocr-panel button.secondary{background:#343941;border-color:#4b5360;}
            #mf-ocr-panel button.danger{border-color:rgba(190,24,93,.55);background:rgba(136,19,55,.2);color:#fda4af;}
            #mf-ocr-panel label{display:flex;gap:8px;align-items:center;margin-top:0;}
            #mf-ocr-panel label input{width:auto;margin:0;}
            #mf-ocr-preload{width:56px;text-align:center;padding:4px;}
            #mf-ocr-status{border-top:1px solid #34344f;background:#10101f;min-height:18px;padding:8px 12px;color:#d4d4d8;font-size:11px;}
            #mf-ocr-panel .mf-field-label{display:block;margin:0 0 3px;color:#d4d4d8;font-size:11px;font-weight:600;white-space:nowrap;}
            #mf-ocr-panel .mf-grid{display:grid;grid-template-columns:1fr;gap:7px;}
            #mf-ocr-panel .mf-toggle-row{justify-content:space-between;border:0;border-radius:6px;background:transparent;padding:5px 4px;cursor:pointer;transition:background .15s ease;}
            #mf-ocr-panel .mf-toggle-row:hover{background:rgba(63,70,82,.48);}
            #mf-ocr-panel .mf-preload-row{display:flex;align-items:center;gap:6px;margin-top:7px;color:#d4d4d8;font-size:12px;}
            #mf-ocr-panel .mf-actions{display:grid;grid-template-columns:1fr 1fr;gap:7px;}
            #mf-ocr-panel .mf-actions button + button{margin-top:5px;}
            #mf-ocr-inspect{margin-top:5px;max-height:72px;overflow:auto;white-space:pre-wrap;
                word-break:break-all;font:10px/1.3 ui-monospace,Consolas,monospace;color:#d4d4d8;background:#10101f;
                padding:6px;border-radius:6px;border:1px solid #34344f;}
            .mf-ocr-layer{position:absolute;z-index:10;pointer-events:none;}
            .mf-ocr-layer.hidden{display:none;}
            .mf-ocr-text{position:absolute;box-sizing:border-box;pointer-events:auto;user-select:text;
                color:transparent;background:transparent;border:0;
                white-space:pre;writing-mode:vertical-rl;text-orientation:upright;line-height:1;
                font-family:"Noto Sans JP","Yu Gothic","Meiryo",sans-serif;}
            .mf-ocr-text.horizontal{writing-mode:horizontal-tb;text-orientation:mixed;}
            .mf-ocr-layer.show-outlines .mf-ocr-text{outline:1px dashed rgba(88,145,255,.65);outline-offset:-1px;}
            .mf-ocr-text:hover{color:#000;background:rgba(255,255,210,.92);border:1px solid rgba(60,120,255,.9);
                border:0;z-index:11;padding:2px;min-width:max-content;min-height:max-content;}
        `);

        const panel = document.createElement("div");
        panel.id = "mf-ocr-panel";
        panel.innerHTML = `
            <div id="mf-ocr-header">
                <span class="mf-ocr-title">MangaFireOCR</span>
                <button id="mf-ocr-min" title="Minimize / restore">▁</button>
            </div>
            <div id="mf-ocr-body">
                <section class="mf-section"><h2 class="mf-section-title">OCR settings</h2>
                    <label class="mf-toggle-row"><span>Auto-OCR pages</span><input id="mf-ocr-enabled" type="checkbox"></label>
                    <label class="mf-toggle-row" style="margin-top:4px"><span>Show text-box outlines</span><input id="mf-ocr-outlines" type="checkbox"></label>
                    <label class="mf-toggle-row" style="margin-top:4px" title="mangafire encodes the language in the URL."><span>Only Japanese chapters</span><input id="mf-ocr-jaonly" type="checkbox"></label>
                    <div class="mf-grid" style="margin-top:7px"><label><span class="mf-field-label">Text orientation</span><select id="mf-ocr-orientation"><option value="vertical">Vertical text</option><option value="horizontal">Horizontal text</option></select></label><label><span class="mf-field-label">OCR result cache</span><select id="mf-ocr-cache"><option value="off">Disabled</option><option value="session">Session only</option><option value="persistent">Persistent</option></select></label></div>
                    <label class="mf-preload-row">Preload next <input id="mf-ocr-preload" type="number" min="0" max="20" step="1"> pages</label>
                </section>
                <section class="mf-section"><button id="mf-ocr-run">OCR visible page(s) now</button></section>
                <section class="mf-section mf-actions"><div><h2 class="mf-section-title">Overlays</h2><button id="mf-ocr-toggle" class="secondary">Hide/show overlays</button><button id="mf-ocr-clear" class="secondary">Clear overlays</button></div><div><h2 class="mf-section-title">Support &amp; cache</h2><button id="mf-ocr-test" class="secondary">Test server</button><button id="mf-ocr-clear-cache" class="danger">Clear OCR cache</button></div></section>
                <section class="mf-section"><h2 class="mf-section-title">Reader inspector</h2><div id="mf-ocr-inspect">No page URLs captured yet — open/scroll the reader.</div></section>
            </div>
            <div id="mf-ocr-status">Ready.</div>
        `;
        document.body.appendChild(panel);

        panel.classList.toggle("collapsed", STATE.settings.panelCollapsed);
        applyPanelPosition(panel, STATE.settings.panelCollapsed);

        const enabled = panel.querySelector("#mf-ocr-enabled");
        const settingsHeading = panel.querySelector(".mf-section-title");
        const minimizeButton = panel.querySelector("#mf-ocr-min");
        const collapsedMinimizeButton = minimizeButton.cloneNode(true);
        collapsedMinimizeButton.id = "mf-ocr-min-collapsed";
        panel.querySelector("#mf-ocr-header").appendChild(collapsedMinimizeButton);
        settingsHeading.classList.add("mf-settings-heading");
        settingsHeading.appendChild(minimizeButton);
        const outlines = panel.querySelector("#mf-ocr-outlines");
        const jaOnly = panel.querySelector("#mf-ocr-jaonly");
        const orient = panel.querySelector("#mf-ocr-orientation");
        const cache = panel.querySelector("#mf-ocr-cache");
        const preload = panel.querySelector("#mf-ocr-preload");
        enabled.checked = STATE.settings.enabled;
        outlines.checked = STATE.settings.showOutlines;
        jaOnly.checked = STATE.settings.requireJapanese;
        orient.value = STATE.settings.orientation;
        cache.value = STATE.settings.cacheMode;
        preload.value = STATE.settings.preloadCount;

        enabled.onchange = () => { STATE.settings.enabled = enabled.checked; saveSettings(); scheduleScan(); };
        outlines.onchange = () => {
            STATE.settings.showOutlines = outlines.checked; saveSettings();
            document.querySelectorAll(".mf-ocr-layer").forEach((layer) => layer.classList.toggle("show-outlines", STATE.settings.showOutlines));
        };
        jaOnly.onchange = () => { STATE.settings.requireJapanese = jaOnly.checked; saveSettings(); reflectLanguageStatus(); scheduleScan(); };
        orient.onchange = () => { STATE.settings.orientation = orient.value; saveSettings(); resetProcessed(); scheduleScan(); };
        cache.onchange = () => { STATE.settings.cacheMode = cache.value; saveSettings(); setStatus(`Cache: ${cache.value}.`); };
        preload.onchange = () => {
            const n = Math.max(0, Math.min(20, parseInt(preload.value, 10) || 0));
            STATE.settings.preloadCount = n; preload.value = n; saveSettings();
            if (n === 0) cancelQueuedPreloads();
            setStatus(n ? `Preloading next ${n} page(s).` : "Preload off.");
        };
        panel.querySelector("#mf-ocr-run").onclick = () => scan(true);
        panel.querySelector("#mf-ocr-toggle").onclick = () => {
            STATE.settings.overlayVisible = !STATE.settings.overlayVisible; saveSettings();
            document.querySelectorAll(".mf-ocr-layer").forEach((l) => l.classList.toggle("hidden", !STATE.settings.overlayVisible));
        };
        panel.querySelector("#mf-ocr-clear").onclick = () => { resetProcessed(); setStatus("Cleared."); };
        panel.querySelector("#mf-ocr-clear-cache").onclick = () => { const n = clearCache(); setStatus(`Cache cleared (${n} in memory).`); };
        panel.querySelector("#mf-ocr-test").onclick = () => {
            setStatus("Testing server…");
            GM_xmlhttpRequest({
                method: "GET", url: HEALTH_URL, timeout: 5000,
                onload: (r) => { try { setStatus(JSON.parse(r.responseText).ok ? "Server OK." : "Server responded but ok=false."); } catch { setStatus("Non-JSON from server."); } },
                onerror: () => setStatus("Server unreachable — start ocr_server.py."),
                ontimeout: () => setStatus("Server timed out."),
            });
        };

        const toggleMinimize = () => {
            // minimized and expanded positions are independent
            savePanelPosition(panel, STATE.settings.panelCollapsed);
            STATE.settings.panelCollapsed = !STATE.settings.panelCollapsed;
            panel.classList.toggle("collapsed", STATE.settings.panelCollapsed);
            saveSettings();
            // wait for the expanded size before clamping it
            requestAnimationFrame(() => applyPanelPosition(panel, STATE.settings.panelCollapsed));
        };
        minimizeButton.onclick = toggleMinimize;
        collapsedMinimizeButton.onclick = toggleMinimize;

        makeDraggable(panel, panel.querySelector("#mf-ocr-header"), collapsedMinimizeButton);
        makeDraggable(panel, settingsHeading, minimizeButton);

        refreshInspector();
    }

    function positionKeysFor(collapsed) {
        return collapsed ? { x: "panelMinX", y: "panelMinY" } : { x: "panelX", y: "panelY" };
    }

    function fitsViewport(x, y, w, h) {
        return x >= 0 && y >= 0 &&
            x <= Math.max(0, innerWidth - w) &&
            y <= Math.max(0, innerHeight - h);
    }

    function savePanelPosition(panel, collapsed) {
        const r = panel.getBoundingClientRect();
        const keys = positionKeysFor(collapsed);
        STATE.settings[keys.x] = Math.round(Math.max(0, r.left));
        STATE.settings[keys.y] = Math.round(Math.max(0, r.top));
        saveSettings();
    }

    function applyPanelPosition(panel, collapsed) {
        const keys = positionKeysFor(collapsed);
        const x = STATE.settings[keys.x];
        const y = STATE.settings[keys.y];
        if (x != null && y != null && fitsViewport(x, y, panel.offsetWidth, panel.offsetHeight)) {
            panel.style.left = `${x}px`;
            panel.style.top = `${y}px`;
            panel.style.right = "auto";
            panel.style.bottom = "auto";
        } else {
            panel.style.left = "auto";
            panel.style.top = "auto";
            panel.style.right = "14px";
            panel.style.bottom = "14px";
        }
    }

    // clamp restored panels after their size changes
    function clampPanelIntoView(panel) {
        const maxX = Math.max(0, innerWidth - panel.offsetWidth);
        const maxY = Math.max(0, innerHeight - panel.offsetHeight);
        let left = parseInt(panel.style.left, 10);
        let top = parseInt(panel.style.top, 10);
        if (Number.isNaN(left) || Number.isNaN(top)) {
            const r = panel.getBoundingClientRect();
            left = r.left; top = r.top;
        }
        left = Math.min(maxX, Math.max(0, left));
        top = Math.min(maxY, Math.max(0, top));
        panel.style.left = `${left}px`;
        panel.style.top = `${top}px`;
        panel.style.right = "auto";
        panel.style.bottom = "auto";
        const keys = positionKeysFor(panel.classList.contains("collapsed"));
        STATE.settings[keys.x] = left;
        STATE.settings[keys.y] = top;
        saveSettings();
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
            const maxX = Math.max(0, innerWidth - panel.offsetWidth);
            const maxY = Math.max(0, innerHeight - panel.offsetHeight);
            const x = Math.min(maxX, Math.max(0, baseLeft + (e.clientX - startX)));
            const y = Math.min(maxY, Math.max(0, baseTop + (e.clientY - startY)));
            panel.style.left = `${x}px`;
            panel.style.top = `${y}px`;
        });
        const end = () => {
            if (!dragging) return;
            dragging = false;
            savePanelPosition(panel, panel.classList.contains("collapsed"));
        };
        handle.addEventListener("pointerup", end);
        handle.addEventListener("pointercancel", end);
    }

    function boot() {
        if (!hostAllowed()) return;
        buildPanel();
        reflectLanguageStatus();
        addEventListener("scroll", () => { repositionOverlays(); scheduleScan(); }, { passive: true });
        addEventListener("resize", () => {
            repositionOverlays(); scheduleScan();
            const panel = document.querySelector("#mf-ocr-panel");
            if (panel) applyPanelPosition(panel, STATE.settings.panelCollapsed);
        }, { passive: true });
        // observe reader content only; panel changes must not trigger scans
        const watchTarget = document.querySelector("#page-wrapper") || document.querySelector("main") || document.body;
        new MutationObserver((mutations) => {
            for (const m of mutations) {
                const t = m.target;
                if (t && t.nodeType === 1 && t.closest &&
                    (t.closest("#mf-ocr-panel") || t.closest(".mf-ocr-layer"))) {
                    continue;
                }
                scheduleScan();
                return;
            }
        }).observe(watchTarget, { childList: true, subtree: true });
        addEventListener("keydown", (e) => {
            if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "o") { e.preventDefault(); scan(true); }
        });
        setInterval(reconcileTick, RECONCILE_MS);
        scheduleScan();
    }

    if (document.readyState === "loading") addEventListener("DOMContentLoaded", boot);
    else boot();
})();
