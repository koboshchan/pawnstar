const DEFAULT_SETTINGS = {
  enabled: true,
  onlyMyTurn: false,
  topMovesCount: 1,
  showHud: true,
  showEvalBar: true,
  autoMove: false,
  autoMoveDelayMs: 400,
  autoMoveRandomizerMs: 150,
};

const $ = (sel) => document.querySelector(sel);

function formatPhase(status) {
  const pct =
    status.total > 0 ? Math.min(100, Math.round((status.loaded / status.total) * 100)) : 0;
  if (status.phase === 'discover') return 'Checking latest model on chess.kjt.lol…';
  if (status.phase === 'wasm') {
    return status.cached
      ? 'Reading cached ORT WASM runtime…'
      : `Downloading ORT WASM runtime (${pct}%)`;
  }
  if (status.phase === 'model') {
    return status.cached
      ? 'Reading cached Pawnstar model…'
      : `Downloading Pawnstar model (${pct}%)`;
  }
  if (status.phase === 'initializing') return 'Initializing ONNX session…';
  return 'Loading…';
}

function renderStatus(status) {
  if (!status) return;
  const dot = $('#status-dot');
  const title = $('#status-title');
  const backend = $('#status-backend');
  const model = $('#status-model');
  const progWrap = $('#progress-wrap');
  const progFill = $('#progress-fill');
  const progLabel = $('#progress-label');
  const reloadBtn = $('#reload-btn');

  dot.dataset.state = status.state || 'idle';
  backend.textContent = status.backend || '';

  if (status.modelName) {
    model.textContent = status.modelName;
    model.title = status.modelUrl || status.modelName;
  } else {
    model.textContent = 'Model & ORT WASM from chess.kjt.lol';
  }

  if (status.state === 'ready') {
    title.textContent = 'Ready · Local Inference';
    progWrap.hidden = true;
    reloadBtn.disabled = false;
  } else if (status.state === 'loading') {
    title.textContent = 'Loading from chess.kjt.lol';
    progWrap.hidden = false;
    const pct =
      status.total > 0 ? Math.min(100, Math.round((status.loaded / status.total) * 100)) : 12;
    progFill.style.width = `${pct}%`;
    progLabel.textContent = formatPhase(status);
    reloadBtn.disabled = true;
  } else if (status.state === 'error') {
    title.textContent = 'Load Error';
    progWrap.hidden = false;
    progFill.style.width = '100%';
    progLabel.textContent = status.error || 'Could not load resources from chess.kjt.lol';
    reloadBtn.disabled = false;
  } else {
    title.textContent = 'Idle (loads on Chess.com)';
    progWrap.hidden = true;
    reloadBtn.disabled = false;
  }
}

function clampMs(value, max) {
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0) return 0;
  return Math.min(max, Math.round(n));
}

function updateTimingPreview(delayMs, randomizerMs, enabled) {
  const base = clampMs(delayMs, 10000);
  const jitter = clampMs(randomizerMs, 5000);
  const minMs = Math.max(0, base - jitter);
  const maxMs = base + jitter;
  $('#automove-timing').classList.toggle('is-disabled', !enabled);
  $('#automove-preview').textContent =
    minMs === maxMs
      ? `Effective delay: ${minMs} ms`
      : `Effective delay: ${minMs} – ${maxMs} ms`;
}

function applySettingsUI(settings) {
  $('#enabled').checked = !!settings.enabled;
  $('#onlyMyTurn').checked = !!settings.onlyMyTurn;
  $('#showHud').checked = !!settings.showHud;
  $('#showEvalBar').checked = !!settings.showEvalBar;
  $('#autoMove').checked = !!settings.autoMove;

  const delayMs = clampMs(settings.autoMoveDelayMs, 10000);
  const randomizerMs = clampMs(settings.autoMoveRandomizerMs, 5000);
  $('#autoMoveDelayMs').value = String(delayMs);
  $('#autoMoveRandomizerMs').value = String(randomizerMs);
  updateTimingPreview(delayMs, randomizerMs, !!settings.autoMove);

  const count = String(settings.topMovesCount || 1);
  document.querySelectorAll('#top-moves-group button').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.count === count);
  });
}

async function init() {
  const stored = await chrome.storage.sync.get(DEFAULT_SETTINGS);
  applySettingsUI({ ...DEFAULT_SETTINGS, ...stored });

  for (const id of ['enabled', 'onlyMyTurn', 'showHud', 'showEvalBar', 'autoMove']) {
    $(`#${id}`).addEventListener('change', (e) => {
      chrome.storage.sync.set({ [id]: e.target.checked });
      if (id === 'autoMove') {
        updateTimingPreview(
          $('#autoMoveDelayMs').value,
          $('#autoMoveRandomizerMs').value,
          e.target.checked
        );
      }
    });
  }

  const syncTimingInputs = () => {
    const delayMs = clampMs($('#autoMoveDelayMs').value, 10000);
    const randomizerMs = clampMs($('#autoMoveRandomizerMs').value, 5000);
    updateTimingPreview(delayMs, randomizerMs, $('#autoMove').checked);
    chrome.storage.sync.set({
      autoMoveDelayMs: delayMs,
      autoMoveRandomizerMs: randomizerMs,
    });
  };

  for (const id of ['autoMoveDelayMs', 'autoMoveRandomizerMs']) {
    $(`#${id}`).addEventListener('input', syncTimingInputs);
    $(`#${id}`).addEventListener('change', () => {
      const max = id === 'autoMoveDelayMs' ? 10000 : 5000;
      $(`#${id}`).value = String(clampMs($(`#${id}`).value, max));
      syncTimingInputs();
    });
  }

  document.querySelectorAll('#top-moves-group button').forEach((btn) => {
    btn.addEventListener('click', () => {
      const count = Number(btn.dataset.count);
      document
        .querySelectorAll('#top-moves-group button')
        .forEach((b) => b.classList.toggle('active', b === btn));
      chrome.storage.sync.set({ topMovesCount: count });
    });
  });

  $('#reload-btn').addEventListener('click', async () => {
    $('#reload-btn').disabled = true;
    try {
      const res = await chrome.runtime.sendMessage({ type: 'load-engine', force: true });
      if (res?.status) renderStatus(res.status);
      else $('#reload-btn').disabled = false;
    } catch {
      $('#reload-btn').disabled = false;
    }
  });

  $('#clear-btn').addEventListener('click', async () => {
    $('#clear-btn').disabled = true;
    try {
      const res = await chrome.runtime.sendMessage({ type: 'clear-cache' });
      if (res?.status) renderStatus(res.status);
    } finally {
      $('#clear-btn').disabled = false;
    }
  });

  chrome.runtime.onMessage.addListener((message) => {
    if (message?.type === 'engine-status' && message.status) {
      renderStatus(message.status);
    }
  });

  try {
    const res = await chrome.runtime.sendMessage({ type: 'get-status' });
    if (res?.status) renderStatus(res.status);
  } catch {}
}

init();
