export const RESOURCE_ORIGIN = 'https://chess.kjt.lol';
export const FALLBACK_MODEL_URL =
  `${RESOURCE_ORIGIN}/models/pawnstar-puct32-r041-7c9d4134f021-int8.onnx`;
export const ORT_VERSION = '1.31.1';
export const ORT_WASM_DIR = `${RESOURCE_ORIGIN}/ort/${ORT_VERSION}/`;
export const ORT_WASM_URL =
  `${ORT_WASM_DIR}ort-wasm-simd-threaded.asyncify.wasm`;
export const CACHE_NAME = 'pawnstar-ext-resources-v1';
const MODEL_META_CACHE_KEY = `${RESOURCE_ORIGIN}/__pawnstar_model_meta__.json`;

const FALLBACK_MODEL_BYTES = 55130763;
const FALLBACK_WASM_BYTES = 28747738;
const PROGRESS_MIN_INTERVAL_MS = 80;

async function fetchWithTimeout(url, options = {}, timeoutMs = 8000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

export async function getCachedModelUrl() {
  try {
    if (typeof caches === 'undefined') return null;
    const cache = await caches.open(CACHE_NAME);
    const res = await cache.match(MODEL_META_CACHE_KEY);
    if (!res || !res.ok) return null;
    const data = await res.json();
    if (typeof data?.modelUrl === 'string' && data.modelUrl.startsWith(`${RESOURCE_ORIGIN}/models/`)) {
      // Only fast-path when the model binary itself is already cached locally.
      const modelHit = await cache.match(data.modelUrl);
      if (modelHit && modelHit.ok) return data.modelUrl;
    }
  } catch {
    // Ignore cache read failures.
  }
  return null;
}

export async function setCachedModelUrl(modelUrl) {
  try {
    if (typeof caches === 'undefined' || !modelUrl) return;
    const cache = await caches.open(CACHE_NAME);
    await cache.put(
      MODEL_META_CACHE_KEY,
      new Response(JSON.stringify({ modelUrl, updatedAt: Date.now() }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    );
  } catch {
    // Ignore cache write failures.
  }
}

/**
 * Discovers the latest deployed Pawnstar model URL from https://chess.kjt.lol.
 * Falls back to the known live v3 medium model if discovery fails.
 */
export async function discoverLatestModelUrl() {
  try {
    const htmlRes = await fetchWithTimeout(`${RESOURCE_ORIGIN}/`, { cache: 'no-cache' }, 5000);
    if (!htmlRes.ok) return FALLBACK_MODEL_URL;
    const html = await htmlRes.text();
    const scriptMatch = html.match(/src=["'](\/?assets\/index-[^"']+\.js)["']/i);
    if (!scriptMatch) return FALLBACK_MODEL_URL;

    const scriptUrl = new URL(scriptMatch[1], `${RESOURCE_ORIGIN}/`).href;
    const jsRes = await fetchWithTimeout(scriptUrl, { cache: 'default' }, 6000);
    if (!jsRes.ok) return FALLBACK_MODEL_URL;
    const js = await jsRes.text();
    const modelMatch = js.match(/models\/pawnstar-[a-zA-Z0-9._-]+\.onnx/);
    if (!modelMatch) return FALLBACK_MODEL_URL;

    const discovered = new URL(modelMatch[0], `${RESOURCE_ORIGIN}/`).href;
    setCachedModelUrl(discovered).catch(() => {});
    return discovered;
  } catch {
    return FALLBACK_MODEL_URL;
  }
}

export function extractModelName(url) {
  try {
    const pathname = new URL(url).pathname;
    return pathname.split('/').pop() || url;
  } catch {
    return url;
  }
}

/**
 * Fetches a binary resource from chess.kjt.lol with persistent Cache API storage,
 * streaming progress callbacks, and automatic HTTP Range resume on transient drops.
 */
export async function fetchCachedBytes(url, { fallbackBytes = 0, onProgress, maxRetries = 4 } = {}) {
  const started = performance.now();
  let cache = null;
  let cachedResponse = null;

  try {
    if (typeof caches !== 'undefined') {
      cache = await caches.open(CACHE_NAME);
      cachedResponse = await cache.match(url);
    }
  } catch {
    // Cache API unavailable; fall back to HTTP cache / network.
  }

  if (cachedResponse && cachedResponse.ok) {
    const buf = await cachedResponse.arrayBuffer();
    const bytes = new Uint8Array(buf);
    if (onProgress) {
      onProgress({ loaded: bytes.byteLength, total: bytes.byteLength, cached: true });
    }
    return {
      bytes,
      cached: true,
      durationMs: Math.round(performance.now() - started),
    };
  }

  const chunks = [];
  let loaded = 0;
  let total = fallbackBytes;
  let expectedTotal = 0;
  let contentType = 'application/octet-stream';

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const headers = loaded > 0 ? { Range: `bytes=${loaded}-` } : undefined;
      const response = await fetch(url, headers ? { headers } : undefined);

      if (loaded > 0 && response.status === 200) {
        // Server ignored Range and sent full file; reset accumulator.
        chunks.length = 0;
        loaded = 0;
      } else if (!response.ok && response.status !== 206) {
        throw new Error(`Failed to fetch ${extractModelName(url)} (${response.status})`);
      }

      contentType = response.headers.get('Content-Type') || contentType;
      const contentRange = response.headers.get('Content-Range');
      if (contentRange) {
        const match = contentRange.match(/\/(\d+)$/);
        if (match) expectedTotal = Number(match[1]);
      } else if (response.status === 200) {
        const headerLen = Number(response.headers.get('Content-Length')) || 0;
        if (headerLen) expectedTotal = headerLen;
      }
      if (expectedTotal) total = expectedTotal;

      if (response.body && typeof response.body.getReader === 'function') {
        const reader = response.body.getReader();
        let lastProgressAt = 0;
        let lastProgressPct = -1;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          loaded += value.byteLength;
          if (onProgress) {
            const denom = Math.max(total, loaded);
            const pct = denom > 0 ? Math.floor((loaded / denom) * 100) : 0;
            const now = performance.now();
            if (
              loaded >= denom ||
              now - lastProgressAt >= PROGRESS_MIN_INTERVAL_MS ||
              pct - lastProgressPct >= 2
            ) {
              lastProgressAt = now;
              lastProgressPct = pct;
              onProgress({ loaded, total: denom, cached: false });
            }
          }
        }
        reader.releaseLock();
        if (onProgress) {
          onProgress({ loaded, total: Math.max(total, loaded), cached: false });
        }
      } else {
        const buf = await response.arrayBuffer();
        const arr = new Uint8Array(buf);
        chunks.push(arr);
        loaded += arr.byteLength;
        if (onProgress) {
          onProgress({ loaded, total: Math.max(total, loaded), cached: false });
        }
      }

      if (!expectedTotal || loaded >= expectedTotal) {
        break;
      }
      // Stream ended short of expectedTotal; loop to resume via Range header.
      if (attempt === maxRetries) {
        throw new Error(
          `Incomplete download for ${extractModelName(url)} (${loaded}/${expectedTotal})`
        );
      }
    } catch (err) {
      if (attempt === maxRetries) throw err;
      await new Promise((r) => setTimeout(r, 400 * (attempt + 1)));
    }
  }

  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }

  if (cache) {
    const cacheResponse = new Response(bytes, {
      status: 200,
      headers: {
        'Content-Type': contentType,
        'Content-Length': String(bytes.byteLength),
      },
    });
    cache.put(url, cacheResponse).catch(() => {});
  }

  return {
    bytes,
    cached: false,
    durationMs: Math.round(performance.now() - started),
  };
}

export async function fetchOrtWasm(onProgress) {
  return fetchCachedBytes(ORT_WASM_URL, {
    fallbackBytes: FALLBACK_WASM_BYTES,
    onProgress,
  });
}

export async function fetchModel(modelUrl, onProgress) {
  return fetchCachedBytes(modelUrl, {
    fallbackBytes: FALLBACK_MODEL_BYTES,
    onProgress,
  });
}

export async function clearResourceCache() {
  if (typeof caches !== 'undefined') {
    await caches.delete(CACHE_NAME);
  }
}
