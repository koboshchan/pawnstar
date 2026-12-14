const OFFSCREEN_PATH = 'offscreen.html';
const chessTabIds = new Set();

let creatingOffscreen = null;
let offscreenReady = false;
let latestStatus = {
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

async function ensureOffscreenDocument() {
  if (offscreenReady) return;
  const offscreenUrl = chrome.runtime.getURL(OFFSCREEN_PATH);
  if (typeof chrome.runtime.getContexts === 'function') {
    const existing = await chrome.runtime.getContexts({
      contextTypes: ['OFFSCREEN_DOCUMENT'],
      documentUrls: [offscreenUrl],
    });
    if (existing.length > 0) {
      offscreenReady = true;
      return;
    }
  } else if (typeof chrome.offscreen.hasDocument === 'function') {
    if (await chrome.offscreen.hasDocument()) {
      offscreenReady = true;
      return;
    }
  }

  if (creatingOffscreen) {
    await creatingOffscreen;
    return;
  }

  creatingOffscreen = chrome.offscreen
    .createDocument({
      url: OFFSCREEN_PATH,
      reasons: ['WORKERS'],
      justification:
        'Run Pawnstar ONNX Runtime WebGPU/WASM neural inference locally in a Web Worker using resources from chess.kjt.lol.',
    })
    .then(() => {
      offscreenReady = true;
    })
    .finally(() => {
      creatingOffscreen = null;
    });

  await creatingOffscreen;
}

async function sendToOffscreen(action, payload = {}) {
  await ensureOffscreenDocument();
  let response;
  try {
    response = await chrome.runtime.sendMessage({
      target: 'offscreen',
      action,
      ...payload,
    });
  } catch (err) {
    // Offscreen document may have been recycled by Chrome; recreate once and retry.
    offscreenReady = false;
    await ensureOffscreenDocument();
    response = await chrome.runtime.sendMessage({
      target: 'offscreen',
      action,
      ...payload,
    });
  }
  if (response?.status) {
    latestStatus = response.status;
  }
  return response;
}

async function getTargetTabIds(useCachedOnly = false) {
  if (useCachedOnly && chessTabIds.size > 0) {
    return new Set(chessTabIds);
  }
  const ids = new Set(chessTabIds);
  try {
    const tabs = await chrome.tabs.query({
      url: ['https://www.chess.com/*', 'https://chess.com/*'],
    });
    for (const tab of tabs) {
      if (tab.id !== undefined) {
        ids.add(tab.id);
        chessTabIds.add(tab.id);
      }
    }
  } catch {
    // Ignore tab query errors.
  }
  return ids;
}

async function broadcastStatusToTabs(status) {
  const becameReady = latestStatus?.state !== 'ready' && status?.state === 'ready';
  const isProgressTick = status?.state === 'loading' && latestStatus?.state === 'loading';
  latestStatus = status;
  const ids = await getTargetTabIds(isProgressTick);
  for (const tabId of ids) {
    chrome.tabs.sendMessage(tabId, { type: 'engine-status', status }).catch(() => {
      chessTabIds.delete(tabId);
    });
    if (becameReady) {
      chrome.tabs.sendMessage(tabId, { type: 'refresh-overlay' }).catch(() => {
        chessTabIds.delete(tabId);
      });
    }
  }
}

async function refreshChessTabs() {
  const ids = await getTargetTabIds();
  for (const tabId of ids) {
    chrome.tabs.sendMessage(tabId, { type: 'refresh-overlay' }).catch(() => {
      chessTabIds.delete(tabId);
    });
  }
}

chrome.tabs.onRemoved?.addListener((tabId) => {
  chessTabIds.delete(tabId);
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || message.target === 'offscreen') return false;

  if (sender?.tab?.id !== undefined) {
    chessTabIds.add(sender.tab.id);
  }

  if (message.type === 'engine-status' && message.status) {
    broadcastStatusToTabs(message.status);
    return false;
  }

  (async () => {
    try {
      if (message.type === 'get-status') {
        try {
          const res = await sendToOffscreen('status');
          sendResponse({ ok: true, status: res?.status || latestStatus });
        } catch {
          sendResponse({ ok: true, status: latestStatus });
        }
      } else if (message.type === 'load-engine') {
        const res = await sendToOffscreen('load', { force: !!message.force });
        if (res?.ok) await refreshChessTabs();
        sendResponse(res);
      } else if (message.type === 'analyze-fen') {
        const res = await sendToOffscreen('analyze', {
          fen: message.fen,
          topK: message.topK || 3,
        });
        sendResponse(res);
      } else if (message.type === 'clear-cache') {
        const res = await sendToOffscreen('clearCache');
        sendResponse(res);
      } else {
        sendResponse({ ok: false, error: `Unknown message type: ${message.type}` });
      }
    } catch (err) {
      sendResponse({
        ok: false,
        error: err?.message || String(err),
        status: latestStatus,
      });
    }
  })();

  return true;
});
