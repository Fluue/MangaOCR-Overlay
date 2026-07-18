// ==UserScript==
// @name         MangaFire OCR
// @namespace    local.mangafire-ocr
// @version      1.3.0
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

/*
 * WHY THIS EXISTS
 * --------------
 * mangafire.to requires special handling because:
 *   1. The reader page loads empty; page images arrive via an AJAX call to
 *      /ajax/read/volume (or /chapter) that is signed with a "vrf" token its
 *      obfuscated bundle generates. You cannot easily replay that call yourself.
 *   2. The image files on the CDN are TILE-SCRAMBLED. Each page entry from the
 *      API looks like [url, ?, offset]; when offset > 0 the file is shuffled and
 *      must be descrambled (200px grid, modular row/column rotation by offset).
 *   3. It blocks F12 so you can't inspect any of the above.
 *
 * STRATEGY
 * --------
 * We don't reverse-engineer the vrf. We let the SITE'S OWN JS make the signed
 * API call, then we read the JSON response it gets back (by hooking fetch and
 * XMLHttpRequest). That gives us url -> offset for every page. We then fetch the
 * scrambled bytes ourselves, descramble them in a canvas with the exact same
 * algorithm the Tachiyomi/Mihon extension uses, and POST the clean image to your
 * existing OCR server (ocr_server.py on 127.0.0.1:8766). The on-screen panel
 * doubles as your "inspector" since devtools is locked.
 */

(() => {
    "use strict";

    const SERVER_URL = "http://127.0.0.1:8766/ocr";
    const HEALTH_URL = "http://127.0.0.1:8766/health";

    // ---- Descramble constants (must match the site / Mihon extension) ----
    const PIECE_SIZE = 200;
    const MIN_SPLIT_COUNT = 5;

    const DEFAULT_SETTINGS = {
        enabled: true,
        orientation: "vertical",
        overlayVisible: true,
        minSize: 200,        // min element px size to treat as a manga page
        autoDelayMs: 700,
        // Only run on Japanese chapters. mangafire reader URLs encode the
        // language as a path segment (/read/<slug>/<lang>/<chapter>), e.g.
        // .../flying-witchh.y3mp/ja/volume-9 vs .../en/volume-9. When this is on
        // and the chapter language isn't "ja", the whole pipeline stays dormant
        // (OCRing an English scanlation with a Japanese-only model is pointless).
        requireJapanese: true,
        // Warm the cache for the next N pages in the background so navigating
        // forward is an instant cache hit instead of a ~1.4s/page wait. The
        // site's /ajax/read response hands us every page URL up front, so we can
        // fetch+descramble+OCR ahead of the reader. 0 disables preloading.
        preloadCount: 3,
        // GUI persistence
        panelX: null,
        panelY: null,
        panelCollapsed: false,
        // "off" | "session" (in-memory, this tab only) | "persistent" (GM storage, survives restart)
        cacheMode: "session",
    };

    const CACHE_KEY = "mf_ocr_cache";
    const CACHE_MAX_ENTRIES = 600; // Persistent-cache entry cap

    // Built-in host whitelist. The @match above already restricts this script to
    // mangafire.to, so this is a redundant safety net: nothing runs (no API
    // hooks, no panel, no overlays) unless the current host matches an entry.
    // Edit this array if mangafire ever moves to a new domain.
    const GUI_WHITELIST = ["mangafire.to"];

    function hostAllowed() {
        const host = location.hostname.toLowerCase();
        return GUI_WHITELIST.some((n) => host === n || host.endsWith(`.${n}`));
    }

    // Language of the current reader page, parsed from the URL. mangafire reader
    // URLs are /read/<slug>/<lang>/<type>-<num> (e.g. .../ja/volume-9). Returns
    // the lowercased 2-3 letter code, or null when not on a reader page (e.g. the
    // series landing page) — those have nothing to OCR anyway.
    function currentLanguage() {
        const m = location.pathname.match(/\/read\/[^/]+\/([a-z]{2,3})(?:\/|$)/i);
        return m ? m[1].toLowerCase() : null;
    }

    // True when OCR should run for the current page's language. With the gate on
    // we only run on "ja"; an undetectable language (null, i.e. not a reader
    // page) fails OPEN because there are no manga pages there to act on.
    function languageAllowed() {
        if (!STATE.settings.requireJapanese) return true;
        const lang = currentLanguage();
        return lang == null || lang === "ja";
    }

    const STATE = {
        settings: loadSettings(),
        // Map of scrambled image URL (without #fragment) -> offset integer.
        offsets: new Map(),
        // Capture log for the on-page inspector.
        captures: [],
        scanTimer: null,
        activeRequests: 0,
        maxConcurrentRequests: 1,
        foregroundWaiters: 0,
        memCache: new Map(),   // short-term OCR-result cache (in-memory only)
        preloading: new Set(), // page keys currently being warmed in the background
    };

    // ============================================================
    // 1. API HOOKS  — capture url -> offset from the page's own
    //    authenticated /ajax/read/... response. Installed immediately.
    // ============================================================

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
            // offset is the last numeric field; Mihon reads entry[2].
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
        // Hook fetch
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

        // Hook XMLHttpRequest (jQuery 1.9.1 on the page uses this, not fetch)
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

    // Install at document-start so we catch the site's own /ajax/read call —
    // but only on a whitelisted host and a Japanese chapter. (Language is in the
    // URL, available immediately at document-start; switching language reloads
    // the reader, which re-runs this script.)
    if (hostAllowed() && languageAllowed()) installApiHooks();

    // ============================================================
    // 2. DESCRAMBLE  (exact port of Mihon's ImageInterceptor.kt)
    // ============================================================

    function ceilDiv(a, b) { return Math.floor((a + b - 1) / b); }
    function stripHash(u) { return String(u).split("#")[0]; }

    // bitmap: HTMLImageElement | ImageBitmap. Returns a <canvas>.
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

    // Fetch raw bytes (CORS-free via GM) and build a drawable bitmap.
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

    // ============================================================
    // 3. FIND VISIBLE PAGES (img or canvas) and produce a clean blob
    // ============================================================

    function getReaderElements() {
        // Manga pages can render as <img> (scrambled src) or <canvas> (already
        // descrambled by the site). Collect both, large + on-screen.
        const els = [...document.querySelectorAll("#page-wrapper img, #page-wrapper canvas, .page img, .page canvas")];
        if (els.length === 0) {
            // Fallback: any large img/canvas on the page.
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
            // The site already descrambled onto this canvas. Try to export it.
            try {
                return await canvasToBlob(el);
            } catch (e) {
                // Tainted canvas (cross-origin). Fall through to URL path below
                // if we can find a source URL — otherwise give up on this el.
                throw new Error("canvas is tainted, cannot read pixels: " + e.message);
            }
        }

        // <img>: take its source URL, look up the offset we captured, fetch the
        // scrambled bytes ourselves and descramble.
        const src = el.currentSrc || el.src || el.dataset.src || "";
        if (!src || src.startsWith("data:")) throw new Error("img has no usable src");
        const key = stripHash(src);
        const offset = STATE.offsets.has(key) ? STATE.offsets.get(key) : 0;
        const bitmap = await fetchBitmap(src);
        const canvas = descrambleToCanvas(bitmap, offset);
        if (bitmap.close) bitmap.close();
        return await canvasToBlob(canvas);
    }

    // ============================================================
    // 4. OCR + OVERLAY  (server contract identical to your universal script)
    // ============================================================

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
            // Prefer the detector's per-block orientation; fall back to the panel setting.
            const vertical = item.vertical != null ? item.vertical : (STATE.settings.orientation === "vertical");
            const node = document.createElement("div");
            node.className = "mf-ocr-text" + (vertical ? "" : " horizontal");
            node.textContent = text;          // contains "\n" between lines → real columns
            node.title = text;
            const w = Math.max(8, item.w * sx);
            const h = Math.max(8, item.h * sy);
            node.style.left = `${item.x * sx}px`;
            node.style.top = `${item.y * sy}px`;
            node.style.width = `${w}px`;
            node.style.height = `${h}px`;
            // Use mokuro's measured font size when available (handles multi-line
            // blocks correctly); otherwise estimate from the box thickness.
            const estimate = vertical ? w * 0.85 : h * 0.8;
            const fontPx = item.font_size ? item.font_size * fontScale : estimate;
            node.style.fontSize = `${Math.max(10, Math.min(42, fontPx))}px`;
            layer.appendChild(node);
        }
        document.body.appendChild(layer);
    }

    async function processElement(el) {
        if (el.dataset.mfOcrState === "processing") return;
        el.dataset.mfOcrState = "processing";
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
        // Drop overlays left behind by pages the reader has swapped out/hidden
        // (e.g. after clicking next page) before drawing anything new.
        pruneOrphanOverlays();
        // In auto mode only touch pages we've never seen. Manual "OCR now"
        // (force) reprocesses everything visible. This stops the endless re-OCR
        // loop where overlay/status DOM changes kept re-triggering a scan.
        const els = getReaderElements().filter((el) => force || needsOcr(el));
        if (els.length === 0) return;
        for (const el of els) await processElement(el);
    }

    // Auto-mode work filter: OCR a page we've never touched, OR one whose source
    // URL changed (the reader reused this element for the next page — its old
    // overlay is now stale). Done/error pages with an unchanged src are skipped
    // so overlay/status DOM churn can't re-trigger an endless scan loop.
    function needsOcr(el) {
        if (!el.dataset.mfOcrState) return true;
        const key = cacheKeyFor(el);
        return key != null && el.dataset.mfOcrSrc !== key;
    }

    function scheduleScan() {
        clearTimeout(STATE.scanTimer);
        STATE.scanTimer = setTimeout(() => scan(false), STATE.settings.autoDelayMs);
    }

    // ---- Preload (read-ahead) -------------------------------------------------
    // The /ajax/read response gives us every page's URL + offset for the whole
    // chapter up front (STATE.captures). After OCRing the page you're on, warm
    // the cache for the next N pages so flipping forward is an instant cache hit.

    // Unique page URLs in capture order (dedupes repeat API responses).
    function orderedPageUrls() {
        const seen = new Set();
        const list = [];
        for (const c of STATE.captures) {
            const k = stripHash(c.url);
            if (seen.has(k)) continue;
            seen.add(k);
            list.push({ key: k, url: c.url, offset: c.offset });
        }
        return list;
    }

    // Fetch + descramble + OCR one page WITHOUT building an overlay, storing the
    // result in the cache keyed by URL. Best-effort: failures are swallowed.
    async function preloadOne(page) {
        try {
            await acquireRequestSlot(true);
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

    // Kick off background warming for the N pages after `currentKey`.
    function preloadAhead(currentKey) {
        const n = STATE.settings.preloadCount | 0;
        if (n <= 0 || !currentKey) return;
        if (!STATE.settings.enabled || !languageAllowed()) return;
        if (STATE.settings.cacheMode === "off") return; // nowhere to store the result
        const list = orderedPageUrls();
        const idx = list.findIndex((p) => p.key === currentKey);
        if (idx < 0) return;
        for (let i = idx + 1; i <= idx + n && i < list.length; i++) {
            const page = list[i];
            if (cacheGet(page.key) || STATE.preloading.has(page.key)) continue;
            STATE.preloading.add(page.key);
            preloadOne(page).finally(() => STATE.preloading.delete(page.key));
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

    // ============================================================
    // 5. ON-PAGE PANEL  (your replacement for the blocked devtools)
    // ============================================================

    function loadSettings() {
        try { return { ...DEFAULT_SETTINGS, ...JSON.parse(GM_getValue("mf_ocr_settings", "{}")) }; }
        catch { return { ...DEFAULT_SETTINGS }; }
    }
    function saveSettings() { GM_setValue("mf_ocr_settings", JSON.stringify(STATE.settings)); }

    // ---- OCR-result cache (keyed by the page's source URL) ----------------
    // "session"   = in-memory Map only; gone when the tab closes/reloads.
    // "persistent"= also mirrored to GM storage so re-reading a chapter later
    //               (even after a browser restart) skips fetch+descramble+OCR.
    function cacheKeyFor(el) {
        if (!el || el.tagName === "CANVAS") return null; // canvas has no stable URL
        const src = el.currentSrc || el.src || el.dataset.src || "";
        return src && !src.startsWith("data:") ? stripHash(src) : null;
    }

    function elementStillMatches(el, key) {
        return el.isConnected && (el.tagName === "CANVAS" || cacheKeyFor(el) === key);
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

    // Remove overlays whose source page is no longer "live": element removed,
    // collapsed to zero size, or slid fully off-screen. The last case is how
    // mangafire's one-page reader works — it keeps previous pages in the DOM at
    // full size and just translates them out of view, so neither a childList
    // mutation nor a scroll event fires. Clearing the element's OCR state lets it
    // re-OCR (instantly, from cache) if it slides back into view.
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

    // Polling fallback for readers that change pages WITHOUT a childList mutation
    // or scroll event (mangafire's one-page carousel slides via CSS transform).
    // It only repositions/prunes overlays and, when the visible page's image URL
    // actually changes, kicks a single scan. It NEVER force-scans, so done pages
    // (unchanged src) are skipped — it cannot start the auto-OCR loop.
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

    // The line the status field settles back to when idle — reflects both the
    // Auto-OCR toggle and the Japanese-only language gate.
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
            #mf-ocr-panel{position:fixed;z-index:2147483647;right:14px;bottom:14px;width:320px;
                padding:12px;color:#fff;background:rgba(16,16,20,.95);border-radius:10px;
                box-shadow:0 8px 28px rgba(0,0,0,.45);font:13px/1.35 system-ui,Segoe UI,sans-serif;}
            #mf-ocr-header{display:flex;align-items:center;justify-content:space-between;gap:8px;
                margin-bottom:8px;cursor:move;user-select:none;-webkit-user-select:none;}
            #mf-ocr-header .mf-ocr-title{font-weight:700;}
            #mf-ocr-min{width:auto;margin:0;padding:2px 9px;border-radius:6px;border:1px solid #555;
                background:#333;color:#fff;font-size:15px;line-height:1;cursor:pointer;}
            #mf-ocr-panel.collapsed{width:auto;}
            #mf-ocr-panel.collapsed #mf-ocr-body{display:none;}
            #mf-ocr-panel button,#mf-ocr-panel select{width:100%;box-sizing:border-box;margin-top:7px;
                padding:7px;border-radius:6px;border:1px solid #555;background:#222;color:#fff;font-size:13px;cursor:pointer;}
            #mf-ocr-panel button.primary{background:#2d5bd1;border-color:#4771df;}
            #mf-ocr-panel label{display:flex;gap:8px;align-items:center;margin-top:8px;}
            #mf-ocr-panel label input{width:auto;margin:0;}
            #mf-ocr-preload{width:58px;text-align:center;padding:4px;border-radius:6px;
                border:1px solid #555;background:#222;color:#fff;font-size:13px;}
            #mf-ocr-status{margin-top:8px;color:#ddd;min-height:18px;}
            #mf-ocr-inspect{margin-top:8px;max-height:140px;overflow:auto;white-space:pre-wrap;
                word-break:break-all;font:11px/1.3 ui-monospace,Consolas,monospace;color:#9fd;background:#111;
                padding:6px;border-radius:6px;border:1px solid #333;}
            .mf-ocr-layer{position:absolute;z-index:2147483000;pointer-events:none;}
            .mf-ocr-layer.hidden{display:none;}
            .mf-ocr-text{position:absolute;box-sizing:border-box;pointer-events:auto;user-select:text;
                color:rgba(0,0,0,.01);background:rgba(255,255,255,.01);border:1px dashed rgba(60,120,255,.35);
                white-space:pre;writing-mode:vertical-rl;text-orientation:upright;line-height:1.1;
                font-family:"Noto Sans JP","Yu Gothic","Meiryo",sans-serif;}
            .mf-ocr-text.horizontal{writing-mode:horizontal-tb;text-orientation:mixed;}
            .mf-ocr-text:hover{color:#000;background:rgba(255,255,210,.92);border:1px solid rgba(60,120,255,.9);
                z-index:2147483500;padding:2px;min-width:max-content;min-height:max-content;}
        `);

        const panel = document.createElement("div");
        panel.id = "mf-ocr-panel";
        panel.innerHTML = `
            <div id="mf-ocr-header">
                <span class="mf-ocr-title">MangaFireOCR</span>
                <button id="mf-ocr-min" title="Minimize / restore">▁</button>
            </div>
            <div id="mf-ocr-body">
                <label><input id="mf-ocr-enabled" type="checkbox"> Auto-OCR pages</label>
                <label title="mangafire encodes the language in the URL (/read/slug/ja/...). When on, the script stays dormant on non-Japanese chapters."><input id="mf-ocr-jaonly" type="checkbox"> Only Japanese (ja) chapters</label>
                <select id="mf-ocr-orientation">
                    <option value="vertical">Vertical text (most manga)</option>
                    <option value="horizontal">Horizontal text</option>
                </select>
                <select id="mf-ocr-cache" title="Cache OCR results to skip re-processing pages">
                    <option value="off">Cache: off</option>
                    <option value="session">Cache: session (this tab)</option>
                    <option value="persistent">Cache: persistent (saved)</option>
                </select>
                <label title="Warm the cache for upcoming pages so flipping forward is instant. Needs cache on. 0 = off.">Preload next <input id="mf-ocr-preload" type="number" min="0" max="20" step="1"> page(s)</label>
                <button id="mf-ocr-run" class="primary">OCR visible page(s) now</button>
                <button id="mf-ocr-test">Test OCR server</button>
                <button id="mf-ocr-toggle">Hide/show overlays</button>
                <button id="mf-ocr-clear">Clear overlays</button>
                <button id="mf-ocr-clear-cache">Clear OCR cache</button>
                <div id="mf-ocr-status">Ready.</div>
                <div id="mf-ocr-inspect">No page URLs captured yet — open/scroll the reader.</div>
            </div>
        `;
        document.body.appendChild(panel);

        applyPanelPosition(panel);
        panel.classList.toggle("collapsed", STATE.settings.panelCollapsed);

        const enabled = panel.querySelector("#mf-ocr-enabled");
        const jaOnly = panel.querySelector("#mf-ocr-jaonly");
        const orient = panel.querySelector("#mf-ocr-orientation");
        const cache = panel.querySelector("#mf-ocr-cache");
        const preload = panel.querySelector("#mf-ocr-preload");
        enabled.checked = STATE.settings.enabled;
        jaOnly.checked = STATE.settings.requireJapanese;
        orient.value = STATE.settings.orientation;
        cache.value = STATE.settings.cacheMode;
        preload.value = STATE.settings.preloadCount;

        enabled.onchange = () => { STATE.settings.enabled = enabled.checked; saveSettings(); scheduleScan(); };
        jaOnly.onchange = () => { STATE.settings.requireJapanese = jaOnly.checked; saveSettings(); reflectLanguageStatus(); scheduleScan(); };
        orient.onchange = () => { STATE.settings.orientation = orient.value; saveSettings(); resetProcessed(); scheduleScan(); };
        cache.onchange = () => { STATE.settings.cacheMode = cache.value; saveSettings(); setStatus(`Cache: ${cache.value}.`); };
        preload.onchange = () => {
            const n = Math.max(0, Math.min(20, parseInt(preload.value, 10) || 0));
            STATE.settings.preloadCount = n; preload.value = n; saveSettings();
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

        // Minimize / restore (collapses everything but the header).
        panel.querySelector("#mf-ocr-min").onclick = () => {
            STATE.settings.panelCollapsed = !STATE.settings.panelCollapsed;
            panel.classList.toggle("collapsed", STATE.settings.panelCollapsed);
            // On restore the panel grows back to full size. If it was minimized
            // near a viewport edge, the expanded body overflows the page until
            // a drag re-clamps it. Pull it back into view immediately (next frame
            // so the expanded width/height is measurable).
            if (!STATE.settings.panelCollapsed) {
                requestAnimationFrame(() => clampPanelIntoView(panel));
            }
            saveSettings();
        };

        makeDraggable(panel, panel.querySelector("#mf-ocr-header"), panel.querySelector("#mf-ocr-min"));

        refreshInspector();
    }

    // Position the panel from saved coords (left/top), falling back to the CSS
    // default (right/bottom) the first time.
    function applyPanelPosition(panel) {
        if (STATE.settings.panelX == null || STATE.settings.panelY == null) return;
        panel.style.left = `${STATE.settings.panelX}px`;
        panel.style.top = `${STATE.settings.panelY}px`;
        panel.style.right = "auto";
        panel.style.bottom = "auto";
    }

    // Force the panel fully inside the viewport using the same min/max math as
    // dragging, and switch it to left/top anchoring. Used after un-minimizing so
    // a panel that grew past a screen edge snaps back instead of clipping off the
    // page. Persists the corrected position.
    function clampPanelIntoView(panel) {
        const maxX = Math.max(0, innerWidth - panel.offsetWidth);
        const maxY = Math.max(0, innerHeight - panel.offsetHeight);
        let left = parseInt(panel.style.left, 10);
        let top = parseInt(panel.style.top, 10);
        if (Number.isNaN(left) || Number.isNaN(top)) {
            const r = panel.getBoundingClientRect(); // default (right/bottom) anchor
            left = r.left; top = r.top;
        }
        left = Math.min(maxX, Math.max(0, left));
        top = Math.min(maxY, Math.max(0, top));
        panel.style.left = `${left}px`;
        panel.style.top = `${top}px`;
        panel.style.right = "auto";
        panel.style.bottom = "auto";
        STATE.settings.panelX = left;
        STATE.settings.panelY = top;
        saveSettings();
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
            // Switch to left/top positioning so dragging is absolute.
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
            STATE.settings.panelX = parseInt(panel.style.left, 10);
            STATE.settings.panelY = parseInt(panel.style.top, 10);
            saveSettings();
        };
        handle.addEventListener("pointerup", end);
        handle.addEventListener("pointercancel", end);
    }

    function boot() {
        if (!hostAllowed()) return; // not a whitelisted host → no GUI, fully dormant
        buildPanel();
        reflectLanguageStatus(); // show "Idle — language is EN" immediately on non-JA chapters
        addEventListener("scroll", () => { repositionOverlays(); scheduleScan(); }, { passive: true });
        addEventListener("resize", () => { repositionOverlays(); scheduleScan(); }, { passive: true });
        // Watch only the reader content for new pages. Our panel and overlays
        // live directly under <body>, outside #page-wrapper, so they can't
        // re-trigger us. The closest() guard is a belt-and-suspenders backup.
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
