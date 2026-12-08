const MAX_CACHE_ENTRIES = 128;

let worker = null;
const pendingRpc = new Map();
const fenCache = new Map();

let nextRpcId = 0;
let loadPromise = null;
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

function broadcastStatus() {
  chrome.runtime.sendMessage({ type: 'engine-status', status: engineStatus }).catch(() => {});
}

function rejectPending(message) {
  for (const entry of pendingRpc.values()) {
    entry.reject(new Error(message));
  }
  pendingRpc.clear();
}

function spawnWorker() {
  if (worker) {
    worker.terminate();
    rejectPending('Engine worker restarted');
  }
  worker = new Worker(new URL('./engine.worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = ({ data }) => {
    if (data.progress) {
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
      broadcastStatus();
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
    broadcastStatus();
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
  broadcastStatus();

  loadPromise = rpc({ type: 'load' })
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
      broadcastStatus();
      return engineStatus;
    })
    .catch((err) => {
      engineStatus = {
        ...engineStatus,
        state: 'error',
        error: err?.message || String(err),
      };
      broadcastStatus();
      throw err;
    })
    .finally(() => {
      loadPromise = null;
    });

  return loadPromise;
}

async function analyze(fen, topK = 3) {
  await ensureLoaded(false);

  const cacheKey = `${fen}|${topK}`;
  if (fenCache.has(cacheKey)) {
    const cached = fenCache.get(cacheKey);
    // Refresh LRU order
    fenCache.delete(cacheKey);
    fenCache.set(cacheKey, cached);
    return { ...cached, fromCache: true };
  }

  const { result } = await rpc({ type: 'analyze', fen, topK });
  fenCache.set(cacheKey, result);
  if (fenCache.size > MAX_CACHE_ENTRIES) {
    const oldest = fenCache.keys().next().value;
    fenCache.delete(oldest);
  }
  return result;
}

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
        const result = await analyze(message.fen, message.topK);
        sendResponse({ ok: true, result, status: engineStatus });
      } else if (message.action === 'clearCache') {
        fenCache.clear();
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
        broadcastStatus();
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
