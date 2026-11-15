// ==UserScript==
// @name         MangaFire OCR
// @namespace    local.mangafire-ocr
// @version      2.3.0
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
    const BABERU_INSTALL_URL = "http://127.0.0.1:8766/models/baberu/install";

    const PIECE_SIZE = 200;
    const MIN_SPLIT_COUNT = 5;
    // keeps vertical text inside mokuro's measured boxes
    const VERTICAL_TEXT_SCALE = 0.94;
    // the server is often started after the reader, so failed pages wait for it
    const SERVER_RETRY_MS = 4000;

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
        ocrModel: "baberu-ocr",
        detector: "ctd",  // page cropper: "ctd" (public comic-text-detector) or "db" (DB line detector, only if the server has it)
    };

    const CACHE_KEY = "mf_ocr_cache";
    // invalidates persistent OCR from older script/model versions
    const CACHE_VERSION = "2.9.0";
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
        lastImageDiagnostic: "",
        serverWatchTimer: null,   // set while waiting for an unreachable server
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

    const bitmapObjectUrls = new WeakMap();
    const bitmapDiagnostics = new WeakMap();

    function sampledBrightness(img) {
        const canvas = document.createElement("canvas");
        canvas.width = 12;
        canvas.height = 12;
        const ctx = canvas.getContext("2d", { willReadFrequently: true });
        if (!ctx) return null;
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
        let total = 0;
        for (let i = 0; i < pixels.length; i += 4) {
            total += (pixels[i] + pixels[i + 1] + pixels[i + 2]) / 3;
        }
        return Math.round(total / (pixels.length / 4));
    }

    function bitmapFromBlob(blob, transport) {
        return new Promise((resolve, reject) => {
            if (!blob || !blob.size) {
                reject(new Error("empty image response"));
                return;
            }
            const objectUrl = URL.createObjectURL(blob);
            const img = new Image();
            img.decoding = "sync";
            img.onload = () => {
                img.onload = null;
                img.onerror = null;
                try {
                    const brightness = sampledBrightness(img);
                    bitmapDiagnostics.set(img, {
                        brightness,
                        description: `${transport}; input=${Math.round(blob.size / 1024)}KB; decoded=${img.naturalWidth}x${img.naturalHeight}; brightness=${brightness == null ? "?" : brightness}`,
                    });
                    bitmapObjectUrls.set(img, objectUrl);
                    resolve(img);
                } catch (error) {
                    URL.revokeObjectURL(objectUrl);
                    reject(error);
                }
            };
            img.onerror = () => {
                URL.revokeObjectURL(objectUrl);
                reject(new Error("decode failed"));
            };
            img.src = objectUrl;
        });
    }

    function releaseBitmap(bitmap) {
        if (bitmap && typeof bitmap.close === "function") bitmap.close();
        const objectUrl = bitmapObjectUrls.get(bitmap);
        if (objectUrl) {
            bitmapObjectUrls.delete(bitmap);
            URL.revokeObjectURL(objectUrl);
        }
        bitmapDiagnostics.delete(bitmap);
    }

    async function fetchPageBitmap(url) {
        // a page-context fetch takes the same path the reader itself uses
        const response = await window.fetch(url, {
            method: "GET",
            mode: "cors",
            credentials: "omit",
            cache: "no-store",
        });
        if (!response.ok) throw new Error(`native fetch returned HTTP ${response.status}`);
        return await bitmapFromBlob(await response.blob(), `native fetch HTTP ${response.status}`);
    }

    function fetchGmBitmap(url, priorError) {
        return new Promise((resolve, reject) => {
            GM_xmlhttpRequest({
                method: "GET",
                url,
                responseType: "blob",
                timeout: 30000,
                onload: async (response) => {
                    if (response.status < 200 || response.status >= 300) {
                        return reject(new Error(`GM fetch returned HTTP ${response.status}`));
                    }
                    try {
                        const bitmap = await bitmapFromBlob(response.response, `GM fallback HTTP ${response.status}; native=${priorError.message}`);
                        resolve(bitmap);
                    } catch (error) { reject(error); }
                },
                onerror: () => reject(new Error("GM image request failed")),
                ontimeout: () => reject(new Error("GM image request timed out")),
            });
        });
    }

    async function fetchBitmap(url) {
        try {
            const bitmap = await fetchPageBitmap(url);
            // an all-black decode points at the transport rather than the page
            const diagnostic = bitmapDiagnostics.get(bitmap);
            if (diagnostic && diagnostic.brightness != null && diagnostic.brightness <= 1) {
                releaseBitmap(bitmap);
                throw new Error("native fetch decoded as black");
            }
            return bitmap;
        } catch (error) {
            console.debug("[MF OCR] native image fetch failed; using GM fallback", error);
            return await fetchGmBitmap(url, error);
        }
    }

    function getReaderElements() {
        // the React reader's own page images; preferred over thumbnails
        const modernReaderImages = [...document.querySelectorAll("img.reader-img, img.reader-swiper__img")];
        const els = modernReaderImages.length > 0
            ? modernReaderImages
            : [...document.querySelectorAll("#page-wrapper img, #page-wrapper canvas, .page img, .page canvas")];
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
                const blob = await canvasToBlob(el);
                STATE.lastImageDiagnostic = `reader canvas; output=${Math.round(blob.size / 1024)}KB`;
                return blob;
            } catch (e) {
                // a tainted canvas may still have a usable source URL
                throw new Error("canvas is tainted, cannot read pixels: " + e.message);
            }
        }

        const src = el.currentSrc || el.src || el.dataset.src || "";
        if (!src || src.startsWith("data:")) throw new Error("img has no usable src");
        const key = stripHash(src);
        // reader variants without captured metadata still work at offset 0
        const offset = STATE.offsets.has(key) ? STATE.offsets.get(key) : 0;
        const bitmap = await fetchBitmap(src);
        const canvas = descrambleToCanvas(bitmap, offset);
        const diagnostic = (bitmapDiagnostics.get(bitmap) || {}).description || "image decode diagnostic unavailable";
        releaseBitmap(bitmap);
        const blob = await canvasToBlob(canvas);
        STATE.lastImageDiagnostic = `${diagnostic}; offset=${offset}; output=${Math.round(blob.size / 1024)}KB`;
        return blob;
    }


    function debugElementInfo(el) {
        const rect = el.getBoundingClientRect();
        return [
            `tag=${el.tagName}`,
            `class=${el.className || ""}`,
            `src=${el.currentSrc || el.src || el.dataset.src || ""}`,
            `natural=${el.naturalWidth || 0}x${el.naturalHeight || 0}`,
            `complete=${el.complete == null ? "n/a" : el.complete}`,
            `display=${getComputedStyle(el).display}`,
            `rect=${Math.round(rect.width)}x${Math.round(rect.height)}`,
            `decode=${STATE.lastImageDiagnostic || "not recorded"}`,
        ].join("\n");
    }

    function sendToOcr(blob, model = STATE.settings.ocrModel, debugSource = "") {
        const form = new FormData();
        form.append("image", blob, "page.jpg");
        form.append("model", model);
        if (activeDetector() === "db") form.append("detector", "db");
        // temporary server-side capture for diagnosing the reader
        form.append("debug_capture", "mangafire");
        if (debugSource) form.append("debug_source", debugSource);
        return new Promise((resolve, reject) => {
            GM_xmlhttpRequest({
                method: "POST",
                url: SERVER_URL,
                data: form,
                timeout: 120000,
                onload: (r) => {
                    let parsed;
                    try { parsed = JSON.parse(r.responseText); }
                    catch { reject(new Error("server returned non-JSON: " + r.responseText.slice(0, 120))); return; }
                    // 503 = server is up but the model is still downloading (first run)
                    if (r.status === 503) {
                        reject(Object.assign(new Error(parsed.error || "OCR model is not ready yet."),
                                             { modelUnavailable: true }));
                        return;
                    }
                    resolve(parsed);
                },
                onerror: () => reject(Object.assign(new Error("cannot reach OCR server. Is server/ocr_server.py running?"), { serverDown: true })),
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

        // the biggest boxes go down first so a nested small box stays on top
        const items = [...result.items].sort((a, b) => (b.w * b.h) - (a.w * a.h));

        for (const item of items) {
            const text = String(item.text || "").replace(/\s+$/g, "");
            if (!text) continue;
            const vertical = item.vertical != null ? item.vertical : (STATE.settings.orientation === "vertical");
            const node = document.createElement("div");
            node.className = "mf-ocr-text" + (vertical ? "" : " horizontal");
            node.textContent = text;
            node.title = text;
            const w = Math.max(10, item.w * sx);
            const h = Math.max(10, item.h * sy);
            node.style.left = `${item.x * sx}px`;
            node.style.width = `${w}px`;
            node.style.height = `${h}px`;
            // older servers do not return mokuro's measured font size
            const estimate = vertical ? w * 0.85 : h * 0.8;
            const lineHeight = Number(item.line_height);
            const sourceFontPx = item.font_size ? item.font_size * fontScale : estimate;
            let fontPx = sourceFontPx;
            let cssLineHeight = lineHeight;
            if (vertical) {
                fontPx = fitVerticalFontSize(text, w, h, fontPx * VERTICAL_TEXT_SCALE, lineHeight);
                cssLineHeight = fitVerticalLineHeight(text, w, fontPx, sourceFontPx, lineHeight);
            } else {
                fontPx = fitHorizontalFontSize(text, w, h, fontPx);
            }
            node.style.fontSize = `${Math.max(1, fontPx)}px`;
            node.style.top = `${item.y * sy}px`;
            if (vertical && Number.isFinite(cssLineHeight) && cssLineHeight > 0) {
                node.style.lineHeight = String(cssLineHeight);
            }
            if (vertical && text.split("\n").length === 1) {
                // vertical-rl anchors a lone column on the right; centre it
                node.style.paddingRight = `${Math.max(0, (w - fontPx) / 2)}px`;
            }
            layer.appendChild(node);
        }
        document.body.appendChild(layer);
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
        // roughly one em per upright Japanese glyph
        const widthLimit = Math.max(1, width - 2) / (columns * columnGap);
        const heightLimit = Math.max(1, height - 2) / longestLine;
        return Math.min(fontSize, widthLimit, heightLimit);
    }

    function fitVerticalLineHeight(text, width, fontSize, sourceFontSize, lineHeight) {
        if (!Number.isFinite(lineHeight) || lineHeight <= 0 || fontSize <= 0) return lineHeight;
        const columns = Math.max(1, text.split("\n").length);
        // keep the detector's absolute gap, but never wider than the box
        const preservedGap = lineHeight * (sourceFontSize / fontSize);
        const widthLimit = Math.max(1, width - 2) / (columns * fontSize);
        return Math.max(1, Math.min(preservedGap, widthLimit));
    }

    async function processElement(el) {
        if (el.dataset.mfOcrState === "processing") return;
        el.dataset.mfOcrState = "processing";
        const sourceKey = cacheKeyFor(el);
        el.dataset.mfOcrSrc = sourceKey || "";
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
            const result = await sendToOcr(blob, modelForCacheKey(key), debugElementInfo(el));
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
            const diagnostic = result.client_debug ? ` (${result.client_debug})` : "";
            setStatus(`OCR done: ${result.items.length} text item(s).${diagnostic}`);
            preloadAhead(key);
        } catch (e) {
            console.error("[MF OCR]", e);
            el.dataset.mfOcrState = "error";
            if (e.serverDown) watchForServer();
            else if (e.modelUnavailable) watchForModel(modelForCacheKey(key));
            else setStatus("Error: " + e.message);
        } finally {
            releaseRequestSlot();
        }
    }

    // the server is often started after the reader; poll until it answers so
    // pages that failed while it was down are not stuck in the error state
    function watchForServer() {
        setStatus("OCR server unreachable. Retrying when it comes back.");
        if (STATE.serverWatchTimer) return;

        const tick = async () => {
            try {
                await serverJson(HEALTH_URL);
                STATE.serverWatchTimer = null;
                retryFailedPages();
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
        setStatus("Server is still downloading the OCR model. Retrying when it is ready.");
        if (STATE.serverWatchTimer) return;

        const tick = async () => {
            try {
                const health = await serverJson(HEALTH_URL);
                const entry = health.models?.[model];
                if (entry?.available) {
                    STATE.serverWatchTimer = null;
                    retryFailedPages();
                    return;
                }
                if (entry?.install?.status === "failed") {
                    STATE.serverWatchTimer = null;
                    setStatus("Error: " + (entry.install.error || "model download failed"));
                    return;
                }
            } catch {
                // server went away mid-download; keep polling, watchForServer covers the rest
            }
            STATE.serverWatchTimer = setTimeout(tick, SERVER_RETRY_MS);
        };
        STATE.serverWatchTimer = setTimeout(tick, SERVER_RETRY_MS);
    }

    function retryFailedPages() {
        const failed = document.querySelectorAll('[data-mf-ocr-state="error"]');
        failed.forEach((el) => el.removeAttribute("data-mf-ocr-state"));
        setStatus(failed.length ? `OCR server is back. Retrying ${failed.length} page(s)…` : "OCR server is back.");
        scan(false);
    }

    async function scan(force) {
        if (!STATE.settings.enabled && !force) return;
        if (!languageAllowed()) {
            const lang = (currentLanguage() || "?").toUpperCase();
            setStatus(`Idle. Chapter language is ${lang}. Turn off "Only Japanese" to override.`);
            return;
        }
        pruneOrphanOverlays();
        // normal scans skip pages already processed
        const readerElements = getReaderElements();
        refreshInspector();
        const els = readerElements.filter((el) => force || needsOcr(el));
        if (els.length === 0) return;
        for (const el of els) await processElement(el);
    }

    // reused page elements need fresh OCR; unchanged ones avoid scan loops
    function needsOcr(el) {
        const state = el.dataset.mfOcrState;
        if (!state) return true;
        const key = cacheKeyFor(el);
        if (state === "processing") return false;
        // failed pages wait for a changed URL or an explicit "OCR now"
        if (state === "error") return el.dataset.mfOcrSrc !== key && !!el.dataset.mfOcrSrc;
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
                releaseBitmap(bitmap);
                const blob = await canvasToBlob(canvas);
                const result = await sendToOcr(blob, modelForCacheKey(page.key));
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
        try {
            const settings = { ...DEFAULT_SETTINGS, ...JSON.parse(GM_getValue("mf_ocr_settings", "{}")) };
            if (settings.ocrModel === "na2") settings.ocrModel = "na";  // the model's old, versioned name
            if (settings.detector === "ours") settings.detector = "db";  // the cropper's old name
            return settings;
        }
        catch { return { ...DEFAULT_SETTINGS }; }
    }
    function saveSettings() { GM_setValue("mf_ocr_settings", JSON.stringify(STATE.settings)); }

    // The DB page cropper is only on the developer's server (.models/cropper). Whether this server has it is asked
    // once, from the first /health reply the page gets; nobody else has it, so it is never polled for after that.
    // null = not known yet: a saved "db" is used until the server says it has none.
    let cropperAvailable = null;

    function activeDetector() {
        return STATE.settings.detector === "db" && cropperAvailable !== false ? "db" : "ctd";
    }

    function cacheKeyForUrl(src) {
        const det = activeDetector() === "db" ? "@db" : "";
        return src && !src.startsWith("data:") ? `${CACHE_VERSION}:${STATE.settings.ocrModel}${det}:${stripHash(src)}` : null;
    }

    function modelForCacheKey(key) {
        const prefix = `${CACHE_VERSION}:`;
        if (!key || !key.startsWith(prefix)) return STATE.settings.ocrModel;
        const modelEnd = key.indexOf(":", prefix.length);
        return modelEnd >= 0 ? key.slice(prefix.length, modelEnd).split("@")[0] : STATE.settings.ocrModel;
    }

    function showCropperChoice() {
        const group = document.querySelector("#mf-ocr-cropper");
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
            resetProcessed();
            scheduleScan();
        }
        showCropperChoice();
    }

    function chooseDetector(detector) {
        if (!cropperAvailable || detector === activeDetector()) return;
        STATE.settings.detector = detector;
        saveSettings();
        showCropperChoice();
        resetProcessed();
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
        resetProcessed();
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
        if (!languageAllowed()) return `Idle. Language is ${(currentLanguage() || "?").toUpperCase()} and JA is required.`;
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
        if (STATE.captures.length === 0) {
            const modernPageCount = document.querySelectorAll("img.reader-img, img.reader-swiper__img").length;
            n.textContent = modernPageCount > 0
                ? `Current reader detected: ${modernPageCount} page image(s).`
                : "No page URLs captured yet. Open or scroll the reader.";
            return;
        }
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
            #mf-ocr-panel .mf-preload-line{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:7px;}
            #mf-ocr-panel .mf-preload-line .mf-preload-row{margin-top:0;}
            #mf-ocr-panel .mf-cropper{display:inline-flex;gap:3px;}
            #mf-ocr-panel .mf-cropper[hidden]{display:none;}
            #mf-ocr-panel .mf-cropper button{display:inline-flex;align-items:center;justify-content:center;width:24px;height:24px;padding:0;border-radius:6px;background:#343941;border-color:#4b5360;color:#a1a1aa;}
            #mf-ocr-panel .mf-cropper button:hover{color:#fff;}
            #mf-ocr-panel .mf-cropper button[aria-pressed="true"]{background:#385dca;border-color:#5476dc;color:#fff;}
            #mf-ocr-panel .mf-cropper svg{width:14px;height:14px;pointer-events:none;}
            #mf-ocr-panel .mf-actions{display:grid;grid-template-columns:1fr 1fr;gap:7px;}
            #mf-ocr-panel .mf-ocr-run-row{display:grid;grid-template-columns:2fr 1fr;gap:7px;}
            #mf-ocr-panel .mf-ocr-model-select{gap:4px;white-space:nowrap;font-size:11px;}
            #mf-ocr-panel .mf-ocr-model-select select{min-width:0;}
            #mf-ocr-panel .mf-actions button + button{margin-top:5px;}
            #mf-ocr-inspect{margin-top:5px;max-height:72px;overflow:auto;white-space:pre-wrap;
                word-break:break-all;font:10px/1.3 ui-monospace,Consolas,monospace;color:#d4d4d8;background:#10101f;
                padding:6px;border-radius:6px;border:1px solid #34344f;}
            .mf-ocr-layer{position:absolute;z-index:10;pointer-events:none;}
            .mf-ocr-layer.hidden{display:none;}
            .mf-ocr-text{position:absolute;box-sizing:border-box;pointer-events:auto;user-select:text;
                -webkit-user-select:text;color:transparent;background:transparent;border:0;overflow:visible;
                white-space:pre;writing-mode:vertical-rl;text-orientation:upright;line-height:1;
                font-family:"Noto Sans JP","Yu Gothic","Meiryo",sans-serif;
                /* the host page's own text rules inherit into the overlay and
                   widen every glyph cell, so reset the ones that change advance */
                letter-spacing:normal!important;word-spacing:normal!important;
                font-variant:normal!important;font-feature-settings:normal!important;
                font-weight:normal!important;font-style:normal!important;
                font-kerning:auto!important;text-transform:none!important;
                text-indent:0!important;direction:ltr!important;}
            .mf-ocr-text.horizontal{writing-mode:horizontal-tb;text-orientation:mixed;}
            .mf-ocr-layer.show-outlines .mf-ocr-text{outline:1px dashed rgba(88,145,255,.65);outline-offset:-1px;}
            .mf-ocr-text:hover{color:#000;background:rgba(255,255,210,.92);border:1px solid rgba(60,120,255,.9);
                border:0;z-index:11;padding:2px;}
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
                    <div class="mf-preload-line">
                        <label class="mf-preload-row">Preload next <input id="mf-ocr-preload" type="number" min="0" max="20" step="1"> pages</label>
                        <span id="mf-ocr-cropper" class="mf-cropper" role="group" aria-label="Page cropper" hidden>
                            <button type="button" data-detector="ctd" title="Cropper: public (comic-text-detector)" aria-label="Public cropper"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><circle cx="8" cy="8" r="6.2"/><path d="M1.8 8h12.4M8 1.8c2.1 2.2 2.1 10.2 0 12.4M8 1.8c-2.1 2.2-2.1 10.2 0 12.4"/></svg></button>
                            <button type="button" data-detector="db" title="Cropper: DB (line detector)" aria-label="DB cropper"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 1.5v10h10M1.5 4.5h10v10"/></svg></button>
                        </span>
                    </div>
                </section>
                <section class="mf-section mf-ocr-run-row"><button id="mf-ocr-run">OCR visible page(s) now</button><label class="mf-ocr-model-select">Model:<select id="mf-ocr-model"><option value="baberu-ocr">Baberu OCR</option><option value="manga-ocr">Manga OCR</option></select></label></section>
                <section class="mf-section mf-actions"><div><h2 class="mf-section-title">Overlays</h2><button id="mf-ocr-toggle" class="secondary">Hide/show overlays</button><button id="mf-ocr-clear" class="secondary">Clear overlays</button></div><div><h2 class="mf-section-title">Support &amp; cache</h2><button id="mf-ocr-test" class="secondary">Test server</button><button id="mf-ocr-clear-cache" class="danger">Clear OCR cache</button></div></section>
                <section class="mf-section"><h2 class="mf-section-title">Reader inspector</h2><div id="mf-ocr-inspect">No page URLs captured yet. Open or scroll the reader.</div></section>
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
        const ocrModel = panel.querySelector("#mf-ocr-model");
        const preload = panel.querySelector("#mf-ocr-preload");
        enabled.checked = STATE.settings.enabled;
        outlines.checked = STATE.settings.showOutlines;
        jaOnly.checked = STATE.settings.requireJapanese;
        orient.value = STATE.settings.orientation;
        cache.value = STATE.settings.cacheMode;
        ocrModel.value = STATE.settings.ocrModel;
        preload.value = STATE.settings.preloadCount;

        enabled.onchange = () => { STATE.settings.enabled = enabled.checked; saveSettings(); scheduleScan(); };
        outlines.onchange = () => {
            STATE.settings.showOutlines = outlines.checked; saveSettings();
            document.querySelectorAll(".mf-ocr-layer").forEach((layer) => layer.classList.toggle("show-outlines", STATE.settings.showOutlines));
        };
        jaOnly.onchange = () => { STATE.settings.requireJapanese = jaOnly.checked; saveSettings(); reflectLanguageStatus(); scheduleScan(); };
        orient.onchange = () => { STATE.settings.orientation = orient.value; saveSettings(); resetProcessed(); scheduleScan(); };
        cache.onchange = () => { STATE.settings.cacheMode = cache.value; saveSettings(); setStatus(`Cache: ${cache.value}.`); };
        ocrModel.onchange = () => { void chooseOcrModel(ocrModel); };
        panel.querySelector("#mf-ocr-cropper").addEventListener("click", (event) => {
            const button = event.target.closest("button[data-detector]");
            if (button) chooseDetector(button.dataset.detector);
        });
        showCropperChoice();
        void offerLocalModels(ocrModel);
        keepLocalModelsCurrent(ocrModel);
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
                onload: (r) => {
                    try {
                        const health = JSON.parse(r.responseText);
                        setStatus(health.ok ? `Server OK: ${serverSummary(health)}.` : "Server responded but ok=false.");
                    } catch { setStatus("Non-JSON from server."); }
                },
                onerror: () => setStatus("Server unreachable. Start server/ocr_server.py."),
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
