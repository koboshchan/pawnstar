import { normalizeFenCacheKey } from './board-parser.js';

const MAX_CACHE_ENTRIES = 256;
const PROGRESS_BROADCAST_MS = 80;

let worker = null;
const pendingRpc = new Map();
const fenCache = new Map();
const inFlightAnalyses = new Map();

let nextRpcId = 0;
let loadPromise = null;
let lastProgressBroadcastAt = 0;
let engineStatus = {
  state: 'idle', // idle | loading | ready | error
  phase: null,
  loaded: 0,
  total: 0,
  cached: false,
  backend: null,
  modelUrl: null,
  modelName: null,
  timings: null,
  error: null,
};

function broadcastStatus(force = true) {
  if (!force) {
    const now = performance.now();
    if (now - lastProgressBroadcastAt < PROGRESS_BROADCAST_MS) return;
    lastProgressBroadcastAt = now;
  } else {
    lastProgressBroadcastAt = performance.now();
  }
  chrome.runtime.sendMessage({ type: 'engine-status', status: engineStatus }).catch(() => {});
}

function rejectPending(message) {
  for (const entry of pendingRpc.values()) {
    entry.reject(new Error(message));
  }
  pendingRpc.clear();
  inFlightAnalyses.clear();
}

function spawnWorker() {
  if (worker) {
    worker.terminate();
    rejectPending('Engine worker restarted');
  }
  worker = new Worker(new URL('./engine.worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = ({ data }) => {
    if (data.progress) {
      const phaseChanged = data.phase !== engineStatus.phase;
      engineStatus = {
        ...engineStatus,
        state: 'loading',
        phase: data.phase,
        loaded: data.loaded ?? 0,
        total: data.total ?? 0,
        cached: !!data.cached,
        modelName: data.modelName || engineStatus.modelName,
        error: null,
      };
      broadcastStatus(phaseChanged);
      return;
    }

    const entry = pendingRpc.get(data.id);
    if (!entry) return;
    pendingRpc.delete(data.id);
    if (data.error) entry.reject(new Error(data.error));
    else entry.resolve(data);
  };

  worker.onerror = (err) => {
    const message = err?.message || 'Engine worker crashed';
    engineStatus = { ...engineStatus, state: 'error', error: message };
    broadcastStatus(true);
    rejectPending(message);
  };
}

spawnWorker();

function rpc(payload) {
  if (!worker) spawnWorker();
  return new Promise((resolve, reject) => {
    const id = ++nextRpcId;
    pendingRpc.set(id, { resolve, reject });
    worker.postMessage({ ...payload, id });
  });
}

async function ensureLoaded(force = false) {
  if (!force && engineStatus.state === 'ready') {
    return engineStatus;
  }
  if (loadPromise && !force) {
    return loadPromise;
  }

  // Recreate the worker if a previous load errored so ORT's module-level initWasm state resets cleanly.
  if (engineStatus.state === 'error') {
    spawnWorker();
  }

  engineStatus = {
    ...engineStatus,
    state: 'loading',
    phase: 'discover',
    loaded: 0,
    total: 0,
    error: null,
  };
  broadcastStatus(true);

  loadPromise = rpc({ type: 'load', force })
    .then((info) => {
      engineStatus = {
        state: 'ready',
        phase: 'ready',
        loaded: 1,
        total: 1,
        cached: !!info.timings?.modelCached,
        backend: info.backend,
        modelUrl: info.modelUrl,
        modelName: info.modelName,
        timings: info.timings,
        error: null,
      };
      broadcastStatus(true);
      return engineStatus;
    })
    .catch((err) => {
      engineStatus = {
        ...engineStatus,
        state: 'error',
        error: err?.message || String(err),
      };
      broadcastStatus(true);
      throw err;
    })
    .finally(() => {
      loadPromise = null;
    });

  return loadPromise;
}

async function analyze(fen, topK = 1) {
  await ensureLoaded(false);

  const normKey = normalizeFenCacheKey(fen);
  const modeKey = Number(topK) > 1 ? 3 : 1;
  const cacheKey = `${normKey}|${modeKey}`;
  if (fenCache.has(cacheKey)) {
    const cached = fenCache.get(cacheKey);
    // Refresh LRU order
    fenCache.delete(cacheKey);
    fenCache.set(cacheKey, cached);
    return { result: { ...cached, fen, fromCache: true } };
  }
  // A full 3-arrow search also satisfies any 1-arrow request immediately.
  if (modeKey === 1 && fenCache.has(`${normKey}|3`)) {
    const cached3 = fenCache.get(`${normKey}|3`);
    return { result: { ...cached3, fen, fromCache: true } };
  }

  if (inFlightAnalyses.has(cacheKey)) {
    return inFlightAnalyses.get(cacheKey);
  }

  const promise = rpc({ type: 'analyze', fen, topK })
    .then((reply) => {
      if (reply?.aborted) {
        return { aborted: true };
      }
      const result = reply.result;
      fenCache.set(cacheKey, result);
      if (fenCache.size > MAX_CACHE_ENTRIES) {
        const oldest = fenCache.keys().next().value;
        fenCache.delete(oldest);
      }
      return { result };
    })
    .finally(() => {
      inFlightAnalyses.delete(cacheKey);
    });

  inFlightAnalyses.set(cacheKey, promise);
  return promise;
}

// Direct low-latency persistent port from content scripts (bypasses MV3 background SW wakeup hops)
chrome.runtime.onConnect?.addListener((port) => {
  if (port?.name !== 'pawnstar-offscreen') return;
  port.onMessage.addListener(async (msg) => {
    const reqId = msg?.id;
    try {
      if (msg?.action === 'analyze') {
        const out = await analyze(msg.fen, msg.topK);
        if (out?.aborted) {
          port.postMessage({ id: reqId, ok: false, aborted: true, status: engineStatus });
        } else {
          port.postMessage({ id: reqId, ok: true, result: out.result, status: engineStatus });
        }
      } else if (msg?.action === 'status') {
        port.postMessage({ id: reqId, ok: true, status: engineStatus });
      }
    } catch (err) {
      try {
        port.postMessage({
          id: reqId,
          ok: false,
          error: err?.message || String(err),
          status: engineStatus,
        });
      } catch {}
    }
  });
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.target !== 'offscreen') return false;

  (async () => {
    try {
      if (message.action === 'status') {
        sendResponse({ ok: true, status: engineStatus });
      } else if (message.action === 'load') {
        // Trigger load without holding the MV3 message port open across long downloads.
        ensureLoaded(!!message.force).catch(() => {});
        sendResponse({ ok: true, status: engineStatus });
      } else if (message.action === 'analyze') {
        const out = await analyze(message.fen, message.topK);
        if (out?.aborted) {
          sendResponse({ ok: false, aborted: true, status: engineStatus });
        } else {
          sendResponse({ ok: true, result: out.result, status: engineStatus });
        }
      } else if (message.action === 'clearCache') {
        fenCache.clear();
        inFlightAnalyses.clear();
        await rpc({ type: 'clearCache' });
        engineStatus = {
          state: 'idle',
          phase: null,
          loaded: 0,
          total: 0,
          cached: false,
          backend: null,
          modelUrl: null,
          modelName: null,
          timings: null,
          error: null,
        };
        broadcastStatus(true);
        sendResponse({ ok: true, status: engineStatus });
      } else {
        sendResponse({ ok: false, error: `Unknown offscreen action: ${message.action}` });
      }
    } catch (err) {
      sendResponse({ ok: false, error: err?.message || String(err), status: engineStatus });
    }
  })();

  return true;
});
