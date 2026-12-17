import {
  readDomBoardSnapshot,
  readMoveListPlyCount,
  buildFenFromDomSnapshot,
  computeArrowGeometry,
  squareToCenter,
  computeAutoMoveDelay,
  isValidPlacement,
  isBoardDragging,
  normalizeFenCacheKey,
} from './board-parser.js';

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

const MAX_LOCAL_CACHE = 64;

const ARROW_STYLES = [
  {
    fill: 'rgba(34, 197, 94, 0.88)',
    stroke: 'rgba(13, 45, 29, 0.72)',
    scale: 1.0,
    badgeBg: '#166534',
    badgeText: '#ecfdf5',
  },
  {
    fill: 'rgba(56, 189, 248, 0.62)',
    stroke: 'rgba(12, 74, 110, 0.55)',
    scale: 0.78,
    badgeBg: '#075985',
    badgeText: '#e0f2fe',
  },
  {
    fill: 'rgba(245, 158, 11, 0.52)',
    stroke: 'rgba(120, 53, 15, 0.45)',
    scale: 0.66,
    badgeBg: '#92400e',
    badgeText: '#fef3c7',
  },
];

const SVG_NS = 'http://www.w3.org/2000/svg';

let settings = { ...DEFAULT_SETTINGS };
let boardEl = null;
let overlayRoot = null;
let svgEl = null;
let arrowsLayerEl = null;
let hudEl = null;
let evalBarEl = null;
let uiRefs = null;
let boardObserver = null;
let resizeObserver = null;

let bridgeState = null;
let prevDomTracked = null;
let lastAnalyzedFen = null;
let inFlightFen = null;
let lastAnalysis = null;
let lastFlipped = false;
let lastPlayingAs = null;
let lastPositionMissing = false;
let engineStatus = { state: 'idle' };
let loadTriggered = false;

let syncTimer = null;
let positionRaf = null;
let lastRectSig = '';
let lastArrowSig = '';
let autoMoveTimer = null;
let pendingAutoMoveFen = null;
let pendingAutoMoveDelay = null;
let lastAutoMovedFen = null;
let requestSeq = 0;

let offscreenPort = null;
let nextPortReqId = 0;
const pendingPortReqs = new Map();

const localAnalysisCache = new Map();

function ensureOffscreenPort() {
  if (offscreenPort) return offscreenPort;
  if (typeof chrome?.runtime?.connect !== 'function') return null;
  try {
    const port = chrome.runtime.connect({ name: 'pawnstar-offscreen' });
    port.onMessage.addListener((msg) => {
      const entry = pendingPortReqs.get(msg?.id);
      if (!entry) return;
      pendingPortReqs.delete(msg.id);
      entry.resolve(msg);
    });
    port.onDisconnect.addListener(() => {
      offscreenPort = null;
      for (const entry of pendingPortReqs.values()) {
        entry.reject(new Error('Offscreen port disconnected'));
      }
      pendingPortReqs.clear();
    });
    offscreenPort = port;
    return port;
  } catch {
    offscreenPort = null;
    return null;
  }
}

async function requestAnalysis(fen, topK) {
  if (engineStatus.state === 'ready') {
    const port = ensureOffscreenPort();
    if (port) {
      try {
        return await new Promise((resolve, reject) => {
          const id = ++nextPortReqId;
          pendingPortReqs.set(id, { resolve, reject });
          port.postMessage({ id, action: 'analyze', fen, topK });
        });
      } catch {
        // Offscreen document may have been recycled; fall back to background SW -> offscreen recreation.
      }
    }
  }
  return chrome.runtime.sendMessage({
    type: 'analyze-fen',
    fen,
    topK,
  });
}

function localCacheGet(key) {
  const hit = localAnalysisCache.get(key);
  if (hit !== undefined) {
    localAnalysisCache.delete(key);
    localAnalysisCache.set(key, hit);
  }
  return hit;
}

function localCacheSet(key, value) {
  localAnalysisCache.set(key, value);
  if (localAnalysisCache.size > MAX_LOCAL_CACHE) {
    const oldest = localAnalysisCache.keys().next().value;
    localAnalysisCache.delete(oldest);
  }
}

function cancelAutoMove() {
  if (autoMoveTimer) {
    clearTimeout(autoMoveTimer);
    autoMoveTimer = null;
  }
  pendingAutoMoveFen = null;
  pendingAutoMoveDelay = null;
}

function isMyTurn(analysis) {
  if (!analysis?.turn) return false;
  const mySide = lastPlayingAs || (lastFlipped ? 'b' : 'w');
  return analysis.turn === mySide;
}

function maybeScheduleAutoMove(analysis, fen) {
  if (
    !settings.enabled ||
    !settings.autoMove ||
    !analysis ||
    analysis.gameOver ||
    !analysis.bestMove ||
    !isMyTurn(analysis)
  ) {
    cancelAutoMove();
    return;
  }

  if (fen === lastAutoMovedFen || fen === pendingAutoMoveFen) {
    return;
  }

  cancelAutoMove();
  const delayMs = computeAutoMoveDelay(settings.autoMoveDelayMs, settings.autoMoveRandomizerMs);
  pendingAutoMoveFen = fen;
  pendingAutoMoveDelay = delayMs;
  const move = analysis.bestMove;

  const fire = () => {
    autoMoveTimer = null;
    const expectedFen = pendingAutoMoveFen;
    pendingAutoMoveFen = null;
    pendingAutoMoveDelay = null;

    if (!settings.enabled || !settings.autoMove) return;
    if (lastAnalyzedFen !== expectedFen) return;

    lastAutoMovedFen = expectedFen;
    window.postMessage(
      {
        source: 'pawnstar-ext',
        type: 'execute-move',
        payload: {
          from: move.from,
          to: move.to,
          promotion: move.promotion || null,
          flipped: lastFlipped,
          expectedFen,
        },
      },
      '*'
    );
    renderOverlay();
  };

  if (delayMs <= 0) {
    autoMoveTimer = setTimeout(fire, 0);
  } else {
    autoMoveTimer = setTimeout(fire, delayMs);
  }
}

function findBoard() {
  const selectors = ['wc-chess-board', 'chess-board', '.board'];
  for (const sel of selectors) {
    const nodes = document.querySelectorAll(sel);
    let best = null;
    let bestArea = 0;
    for (const el of nodes) {
      const rect = el.getBoundingClientRect();
      const area = rect.width * rect.height;
      if (rect.width >= 120 && rect.height >= 120 && area > bestArea) {
        best = el;
        bestArea = area;
      }
    }
    if (best) return best;
  }
  return null;
}

function ensureOverlayMounted() {
  if (overlayRoot && overlayRoot.isConnected) return;

  overlayRoot = document.createElement('div');
  overlayRoot.id = 'pawnstar-overlay-root';
  overlayRoot.setAttribute('aria-hidden', 'true');

  // Vertical slim win-probability bar along left edge of board
  evalBarEl = document.createElement('div');
  evalBarEl.className = 'pawnstar-eval-bar';
  evalBarEl.innerHTML = '<div class="pawnstar-eval-fill"></div>';

  svgEl = document.createElementNS(SVG_NS, 'svg');
  svgEl.setAttribute('viewBox', '0 0 800 800');
  svgEl.setAttribute('class', 'pawnstar-svg');

  // Mount persistent <defs> once so arrow updates never recreate SVG filter state.
  const defs = createSvgEl('defs');
  const filter = createSvgEl('filter', {
    id: 'pawnstar-arrow-shadow',
    x: '-20%',
    y: '-20%',
    width: '140%',
    height: '140%',
  });
  filter.append(
    createSvgEl('feDropShadow', {
      dx: '0',
      dy: '3',
      stdDeviation: '3.5',
      'flood-color': '#091410',
      'flood-opacity': '0.42',
    })
  );
  defs.append(filter);
  arrowsLayerEl = createSvgEl('g', { class: 'pawnstar-arrows-layer' });
  svgEl.append(defs, arrowsLayerEl);

  hudEl = document.createElement('div');
  hudEl.className = 'pawnstar-hud';
  hudEl.innerHTML = `
    <div class="pawnstar-hud-row">
      <span class="pawnstar-dot"></span>
      <span class="pawnstar-move">—</span>
      <span class="pawnstar-prob"></span>
      <span class="pawnstar-eval"></span>
      <button type="button" class="pawnstar-toggle" title="Toggle overlay (Alt+P)">×</button>
    </div>
    <div class="pawnstar-progress" hidden>
      <div class="pawnstar-progress-track"><div class="pawnstar-progress-fill"></div></div>
      <div class="pawnstar-progress-text">Loading chess.kjt.lol…</div>
    </div>
  `;

  uiRefs = {
    evalFillEl: evalBarEl.querySelector('.pawnstar-eval-fill'),
    dotEl: hudEl.querySelector('.pawnstar-dot'),
    moveEl: hudEl.querySelector('.pawnstar-move'),
    probEl: hudEl.querySelector('.pawnstar-prob'),
    evalEl: hudEl.querySelector('.pawnstar-eval'),
    progWrap: hudEl.querySelector('.pawnstar-progress'),
    progFill: hudEl.querySelector('.pawnstar-progress-fill'),
    progText: hudEl.querySelector('.pawnstar-progress-text'),
  };

  hudEl.querySelector('.pawnstar-toggle').addEventListener('click', (e) => {
    e.stopPropagation();
    const nextEnabled = !settings.enabled;
    settings.enabled = nextEnabled;
    chrome.storage.sync.set({ enabled: nextEnabled }).catch(() => {});
    renderOverlay();
  });

  lastRectSig = '';
  lastArrowSig = '';
  overlayRoot.append(evalBarEl, svgEl, hudEl);
  document.documentElement.append(overlayRoot);
}

function positionOverlay() {
  if (!overlayRoot) return;
  if (!boardEl || !boardEl.isConnected) {
    if (lastRectSig !== 'hidden') {
      lastRectSig = 'hidden';
      overlayRoot.style.display = 'none';
    }
    return;
  }

  const rect = boardEl.getBoundingClientRect();
  if (rect.width < 120 || rect.height < 120) {
    if (lastRectSig !== 'hidden') {
      lastRectSig = 'hidden';
      overlayRoot.style.display = 'none';
    }
    return;
  }

  const x = Math.round((rect.left + window.scrollX) * 2) / 2;
  const y = Math.round((rect.top + window.scrollY) * 2) / 2;
  const w = Math.round(rect.width * 2) / 2;
  const h = Math.round(rect.height * 2) / 2;
  const sig = `${x}|${y}|${w}|${h}`;
  if (sig === lastRectSig) return;
  lastRectSig = sig;

  overlayRoot.style.display = 'block';
  overlayRoot.style.transform = `translate3d(${x}px, ${y}px, 0)`;
  overlayRoot.style.width = `${w}px`;
  overlayRoot.style.height = `${h}px`;
}

function schedulePositionOverlay() {
  if (positionRaf !== null) return;
  positionRaf = requestAnimationFrame(() => {
    positionRaf = null;
    positionOverlay();
  });
}

function formatProgressLabel(status) {
  if (!status) return '';
  const pct =
    status.total > 0 ? Math.min(100, Math.round((status.loaded / status.total) * 100)) : 0;
  if (status.phase === 'discover') return 'Checking chess.kjt.lol…';
  if (status.phase === 'wasm') {
    return status.cached
      ? 'Loading runtime cache…'
      : `Downloading ORT WASM (${pct}%)`;
  }
  if (status.phase === 'model') {
    return status.cached
      ? 'Loading model cache…'
      : `Downloading Pawnstar (${pct}%)`;
  }
  if (status.phase === 'initializing') return 'Initializing neural net…';
  return 'Loading…';
}

function createSvgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function clearArrows() {
  if (lastArrowSig === 'empty') return;
  lastArrowSig = 'empty';
  if (arrowsLayerEl) arrowsLayerEl.replaceChildren();
}

function renderArrows(analysis, flipped) {
  if (!analysis || analysis.gameOver || !analysis.topMoves?.length) {
    clearArrows();
    return;
  }

  const count = Math.max(1, Math.min(3, Number(settings.topMovesCount) || 1));
  const movesToDraw = analysis.topMoves.slice(0, count);

  let sig = `${flipped ? 1 : 0}|${count}`;
  for (let i = 0; i < movesToDraw.length; i++) {
    const m = movesToDraw[i];
    sig += `|${m.uci}:${Math.round((m.prob || 0) * 100)}`;
  }
  if (sig === lastArrowSig) return;
  lastArrowSig = sig;

  const frag = document.createDocumentFragment();

  // Subtle square highlights for the #1 best move
  const primary = movesToDraw[0];
  if (primary) {
    const fromCenter = squareToCenter(primary.from, flipped);
    const toCenter = squareToCenter(primary.to, flipped);
    if (fromCenter) {
      frag.append(
        createSvgEl('rect', {
          x: fromCenter.col * 100 + 3,
          y: fromCenter.row * 100 + 3,
          width: 94,
          height: 94,
          rx: 10,
          fill: 'rgba(34, 197, 94, 0.14)',
          stroke: 'rgba(34, 197, 94, 0.65)',
          'stroke-width': 4,
        })
      );
    }
    if (toCenter) {
      frag.append(
        createSvgEl('rect', {
          x: toCenter.col * 100 + 3,
          y: toCenter.row * 100 + 3,
          width: 94,
          height: 94,
          rx: 10,
          fill: 'rgba(34, 197, 94, 0.22)',
          stroke: 'rgba(74, 222, 128, 0.9)',
          'stroke-width': 5,
        })
      );
    }
  }

  // Draw secondary arrows first so the primary arrow sits cleanly on top
  for (let i = movesToDraw.length - 1; i >= 0; i--) {
    const move = movesToDraw[i];
    const style = ARROW_STYLES[i] || ARROW_STYLES[2];
    const geom = computeArrowGeometry(move.from, move.to, flipped, style.scale);
    if (!geom) continue;

    const group = createSvgEl('g', { filter: 'url(#pawnstar-arrow-shadow)' });

    group.append(
      createSvgEl('circle', {
        cx: geom.start.x,
        cy: geom.start.y,
        r: 13 * style.scale,
        fill: style.fill,
        stroke: style.stroke,
        'stroke-width': 2.5,
      })
    );

    group.append(
      createSvgEl('polygon', {
        points: geom.polygonPoints,
        fill: style.fill,
        stroke: style.stroke,
        'stroke-width': 2.5,
        'stroke-linejoin': 'round',
      })
    );

    // Show promotion piece badge or multi-candidate percentage pill
    if (move.promotion) {
      const bx = geom.end.x + 26;
      const by = geom.end.y - 26;
      group.append(
        createSvgEl('circle', {
          cx: bx,
          cy: by,
          r: 17,
          fill: style.badgeBg,
          stroke: '#ffffff',
          'stroke-width': 2.5,
        })
      );
      const txt = createSvgEl('text', {
        x: bx,
        y: by + 6,
        'text-anchor': 'middle',
        fill: style.badgeText,
        'font-size': '19',
        'font-weight': '700',
        'font-family': 'system-ui, -apple-system, sans-serif',
      });
      txt.textContent = move.promotion.toUpperCase();
      group.append(txt);
    } else if (count > 1) {
      const pctText = `${Math.round(move.prob * 100)}%`;
      const pillW = 46;
      const pillH = 22;
      group.append(
        createSvgEl('rect', {
          x: geom.labelX - pillW / 2,
          y: geom.labelY - pillH / 2,
          width: pillW,
          height: pillH,
          rx: 11,
          fill: style.badgeBg,
          stroke: 'rgba(255,255,255,0.65)',
          'stroke-width': 1.5,
        })
      );
      const txt = createSvgEl('text', {
        x: geom.labelX,
        y: geom.labelY + 5,
        'text-anchor': 'middle',
        fill: style.badgeText,
        'font-size': '13',
        'font-weight': '700',
        'font-family': 'system-ui, -apple-system, sans-serif',
      });
      txt.textContent = pctText;
      group.append(txt);
    }

    frag.append(group);
  }
  arrowsLayerEl.replaceChildren(frag);
}

function shouldShowForTurn(analysis) {
  if (!settings.onlyMyTurn) return true;
  if (!analysis?.turn) return true;
  const mySide = lastPlayingAs || (lastFlipped ? 'b' : 'w');
  return analysis.turn === mySide;
}

function renderOverlay() {
  ensureOverlayMounted();
  positionOverlay();

  if (!boardEl || !boardEl.isConnected) return;

  if (!settings.enabled) {
    clearArrows();
    evalBarEl.hidden = true;
    hudEl.hidden = true;
    return;
  }

  hudEl.hidden = !settings.showHud;
  evalBarEl.hidden = !settings.showEvalBar;

  const { dotEl, moveEl, probEl, evalEl, progWrap, progFill, progText, evalFillEl } = uiRefs;

  if (engineStatus.state === 'loading') {
    dotEl.dataset.state = 'loading';
    moveEl.textContent = 'Pawnstar';
    probEl.textContent = '';
    evalEl.textContent = '';
    progWrap.hidden = false;
    const pct =
      engineStatus.total > 0
        ? Math.min(100, Math.round((engineStatus.loaded / engineStatus.total) * 100))
        : 12;
    progFill.style.width = `${pct}%`;
    progText.textContent = formatProgressLabel(engineStatus);
    clearArrows();
    return;
  }

  if (engineStatus.state === 'error') {
    dotEl.dataset.state = 'error';
    moveEl.textContent = 'Engine error';
    probEl.textContent = '';
    evalEl.textContent = '';
    progWrap.hidden = false;
    progFill.style.width = '100%';
    progText.textContent = engineStatus.error || 'Failed to load chess.kjt.lol';
    clearArrows();
    return;
  }

  progWrap.hidden = true;
  dotEl.dataset.state = engineStatus.state === 'ready' ? 'ready' : 'idle';

  if (!lastAnalysis) {
    moveEl.textContent = inFlightFen
      ? 'Thinking…'
      : lastPositionMissing
        ? 'Waiting for board…'
        : 'Ready';
    probEl.textContent = '';
    evalEl.textContent = '';
    clearArrows();
    return;
  }

  // Update slim win-probability bar using GPU-composited scaleY
  const whiteProb = Math.max(0, Math.min(1, lastAnalysis.whiteWinProb ?? 0.5));
  const whitePct = Math.round(whiteProb * 100);
  evalFillEl.style.transform = `scaleY(${whiteProb.toFixed(4)})`;
  evalBarEl.classList.toggle('is-flipped', lastFlipped);
  evalEl.textContent = `W ${whitePct}%`;

  if (lastAnalysis.gameOver) {
    moveEl.textContent = lastAnalysis.reason || 'Game over';
    probEl.textContent = '';
    clearArrows();
    return;
  }

  if (!shouldShowForTurn(lastAnalysis)) {
    moveEl.textContent = 'Opponent turn';
    probEl.textContent = '';
    clearArrows();
    return;
  }

  const best = lastAnalysis.bestMove;
  if (best) {
    moveEl.textContent = best.san || best.uci;
    const probText = `${Math.round(best.prob * 100)}%`;
    probEl.textContent =
      pendingAutoMoveFen && pendingAutoMoveDelay !== null
        ? `${probText} · auto ${pendingAutoMoveDelay}ms`
        : probText;
    renderArrows(lastAnalysis, lastFlipped);
  } else {
    moveEl.textContent = '—';
    probEl.textContent = '';
    clearArrows();
  }
}

function queryBridge() {
  window.postMessage({ source: 'pawnstar-ext', type: 'query-board' }, '*');
}

function resolveCurrentPosition() {
  if (!boardEl || !boardEl.isConnected) return null;

  // Fast path: when the MAIN-world bridge provides a valid authoritative FEN,
  // avoid scanning all 32 piece DOM nodes + highlights + coordinates.
  if (bridgeState?.found && bridgeState.fen) {
    if (isBoardDragging(boardEl)) return null;
    const fen = bridgeState.fen;
    const sp = fen.indexOf(' ');
    const bridgePlacement = sp > 0 ? fen.slice(0, sp) : fen;
    if (isValidPlacement(bridgePlacement)) {
      const flipped =
        typeof bridgeState.flipped === 'boolean'
          ? bridgeState.flipped
          : boardEl.classList.contains('flipped');
      return {
        fen,
        flipped,
        playingAs: bridgeState.playingAs || null,
      };
    }
  }

  // Fallback path: pure DOM snapshot parsing when bridge is unavailable.
  const domSnap = readDomBoardSnapshot(boardEl, { includeHighlights: !prevDomTracked });
  if (!domSnap || domSnap.dragging) {
    return null;
  }

  const plyCount = prevDomTracked ? null : readMoveListPlyCount(document);
  const tracked = buildFenFromDomSnapshot(domSnap, prevDomTracked, plyCount);
  prevDomTracked = tracked;
  const fen = tracked.fen;
  if (!fen || !isValidPlacement(domSnap.placement)) return null;
  return {
    fen,
    flipped: domSnap.flipped,
    playingAs: bridgeState?.playingAs || null,
  };
}

async function syncPosition(forceAnalyze = false) {
  if (!boardEl || !boardEl.isConnected) {
    const currentBoard = findBoard();
    if (currentBoard !== boardEl) {
      attachBoard(currentBoard);
    }
  }

  positionOverlay();
  if (!boardEl || !settings.enabled) {
    renderOverlay();
    return;
  }

  // Trigger non-blocking engine load first so long downloads never time out analyze-fen.
  if (engineStatus.state !== 'ready') {
    if (!loadTriggered && engineStatus.state !== 'loading') {
      loadTriggered = true;
      chrome.runtime
        .sendMessage({ type: 'load-engine' })
        .then((res) => {
          if (res?.status) {
            engineStatus = res.status;
            renderOverlay();
            if (engineStatus.state === 'ready') {
              syncPosition(true);
            }
          }
        })
        .catch(() => {
          loadTriggered = false;
        });
    }
    renderOverlay();
    return;
  }

  const pos = resolveCurrentPosition();
  if (!pos) {
    // Board may be mid-animation or resetting (e.g. king temporarily absent); retry shortly without erroring.
    if (!lastAnalysis) {
      lastPositionMissing = true;
      renderOverlay();
    }
    scheduleSync(80, false);
    return;
  }
  lastPositionMissing = false;

  const orientationChanged = pos.flipped !== lastFlipped;
  lastFlipped = pos.flipped;
  lastPlayingAs = pos.playingAs;

  if (pendingAutoMoveFen && pendingAutoMoveFen !== pos.fen) {
    cancelAutoMove();
  }

  // Skip wasting NN inference on opponent turns when user enabled onlyMyTurn and hid the eval bar.
  if (settings.onlyMyTurn && !settings.showEvalBar) {
    const turn = pos.fen.split(/\s+/)[1];
    const mySide = lastPlayingAs || (lastFlipped ? 'b' : 'w');
    if (turn && turn !== mySide) {
      lastAnalyzedFen = pos.fen;
      inFlightFen = null;
      lastAnalysis = { fen: pos.fen, turn, gameOver: false, bestMove: null, topMoves: [], whiteWinProb: 0.5 };
      renderOverlay();
      return;
    }
  }

  if (!forceAnalyze && pos.fen === lastAnalyzedFen && lastAnalysis) {
    if (orientationChanged) renderOverlay();
    return;
  }

  // Check instant local content-script cache first (zero Chrome IPC round trips!).
  const topK = Math.max(1, Math.min(3, Number(settings.topMovesCount) || 1));
  const modeKey = topK > 1 ? 3 : 1;
  const normFen = normalizeFenCacheKey(pos.fen);
  const localKey = `${normFen}|${modeKey}`;
  if (!forceAnalyze) {
    const localHit = localCacheGet(localKey) || (modeKey === 1 ? localCacheGet(`${normFen}|3`) : undefined);
    if (localHit) {
      inFlightFen = null;
      lastAnalyzedFen = pos.fen;
      lastAnalysis = { ...localHit, fen: pos.fen };
      maybeScheduleAutoMove(lastAnalysis, pos.fen);
      renderOverlay();
      return;
    }
  }

  // Do not cancel or duplicate an identical in-flight request for the exact same FEN.
  if (pos.fen === inFlightFen) {
    if (orientationChanged) renderOverlay();
    return;
  }

  inFlightFen = pos.fen;
  const seq = ++requestSeq;
  if (!lastAnalysis) renderOverlay();

  try {
    const response = await requestAnalysis(pos.fen, topK);

    if (seq !== requestSeq) return;
    inFlightFen = null;
    if (response?.status) engineStatus = response.status;
    if (response?.aborted) {
      return;
    }
    if (response?.ok && response.result) {
      lastAnalyzedFen = pos.fen;
      lastAnalysis = response.result;
      localCacheSet(localKey, response.result);
      maybeScheduleAutoMove(lastAnalysis, pos.fen);
    } else if (response?.error) {
      cancelAutoMove();
      const isTransientFenError = /invalid fen/i.test(response.error);
      if (isTransientFenError && response?.status?.state === 'ready') {
        // Transient board snapshot issue: keep engine ready and re-sync once DOM settles.
        scheduleSync(100, true);
      } else {
        engineStatus = { ...engineStatus, state: 'error', error: response.error };
      }
    }
  } catch (err) {
    if (seq !== requestSeq) return;
    inFlightFen = null;
    cancelAutoMove();
    engineStatus = { ...engineStatus, state: 'error', error: err?.message || String(err) };
  }

  renderOverlay();
}

function scheduleSync(delayMs = 16, forceAnalyze = false) {
  if (syncTimer) clearTimeout(syncTimer);
  syncTimer = setTimeout(() => {
    syncTimer = null;
    queryBridge();
    // If bridge does not respond synchronously via postMessage, fall back to DOM sync on next microtask/frame.
    syncPosition(forceAnalyze);
  }, delayMs);
}

function isRelevantBoardMutation(mutations) {
  for (let i = 0; i < mutations.length; i++) {
    const m = mutations[i];
    if (m.type === 'childList') {
      if (m.addedNodes.length || m.removedNodes.length) return true;
    } else if (m.type === 'attributes') {
      const target = m.target;
      if (target === boardEl) return true;
      const cl = target?.classList;
      if (!cl) continue;
      if (cl.contains('piece') || cl.contains('board')) {
        if (!cl.contains('dragging')) return true;
      }
    }
  }
  return false;
}

function attachBoard(nextBoard) {
  cancelAutoMove();
  if (boardObserver) {
    boardObserver.disconnect();
    boardObserver = null;
  }
  if (resizeObserver) {
    resizeObserver.disconnect();
    resizeObserver = null;
  }

  boardEl = nextBoard;
  prevDomTracked = null;
  lastAnalyzedFen = null;
  lastAutoMovedFen = null;
  inFlightFen = null;
  lastAnalysis = null;
  lastRectSig = '';
  lastArrowSig = '';

  if (!boardEl) {
    renderOverlay();
    return;
  }

  ensureOverlayMounted();
  positionOverlay();

  const observeTarget = boardEl.shadowRoot || boardEl;
  boardObserver = new MutationObserver((mutations) => {
    if (!isRelevantBoardMutation(mutations)) return;
    scheduleSync(16);
  });
  boardObserver.observe(observeTarget, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ['class', 'flipped'],
  });
  if (observeTarget !== boardEl) {
    boardObserver.observe(boardEl, {
      attributes: true,
      attributeFilter: ['class', 'flipped'],
    });
  }

  resizeObserver = new ResizeObserver(() => {
    schedulePositionOverlay();
  });
  resizeObserver.observe(boardEl);

  queryBridge();
  scheduleSync(30, true);
}

// Listen to MAIN-world bridge messages
window.addEventListener('message', (event) => {
  if (event.source !== window) return;
  const msg = event.data;
  if (!msg || msg.source !== 'pawnstar-page' || msg.type !== 'board-state') return;
  const prevFen = bridgeState?.fen;
  const prevFlipped = bridgeState?.flipped;
  bridgeState = msg.payload;
  if (bridgeState?.fen !== prevFen || bridgeState?.flipped !== prevFlipped || !lastAnalysis) {
    if (syncTimer) {
      clearTimeout(syncTimer);
      syncTimer = null;
    }
    syncPosition(false);
  }
});

// Listen to engine status pushes and popup actions from background
chrome.runtime.onMessage.addListener((message) => {
  if (message?.type === 'engine-status' && message.status) {
    const wasReady = engineStatus.state === 'ready';
    const prevModel = engineStatus.modelUrl;
    engineStatus = message.status;
    if (engineStatus.state === 'error' || engineStatus.state === 'idle') {
      loadTriggered = false;
    }
    if (engineStatus.state === 'idle' || (engineStatus.modelUrl && prevModel && engineStatus.modelUrl !== prevModel)) {
      localAnalysisCache.clear();
    }
    renderOverlay();
    if (!wasReady && engineStatus.state === 'ready') {
      scheduleSync(16, true);
    }
  } else if (message?.type === 'refresh-overlay') {
    scheduleSync(16, true);
  }
});

// Sync settings changes immediately
chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName !== 'sync') return;
  for (const [key, { newValue }] of Object.entries(changes)) {
    if (key in DEFAULT_SETTINGS && newValue !== undefined) {
      settings[key] = newValue;
    }
  }
  if (!settings.enabled || !settings.autoMove) {
    cancelAutoMove();
  } else if (lastAnalysis && lastAnalyzedFen) {
    lastAutoMovedFen = null;
    maybeScheduleAutoMove(lastAnalysis, lastAnalyzedFen);
  }
  renderOverlay();
  if (settings.enabled) {
    scheduleSync(30, !lastAnalysis);
  }
});

// Keyboard shortcut: Alt+P toggles overlay visibility
window.addEventListener('keydown', (e) => {
  if (e.altKey && !e.ctrlKey && !e.metaKey && e.key.toLowerCase() === 'p') {
    e.preventDefault();
    const nextEnabled = !settings.enabled;
    settings.enabled = nextEnabled;
    if (!nextEnabled) cancelAutoMove();
    chrome.storage.sync.set({ enabled: nextEnabled }).catch(() => {});
    renderOverlay();
    if (nextEnabled) scheduleSync(20, !lastAnalysis);
  }
});

window.addEventListener('scroll', schedulePositionOverlay, { passive: true });
window.addEventListener('resize', schedulePositionOverlay, { passive: true });

// Initial bootstrap
async function init() {
  try {
    const stored = await chrome.storage.sync.get(DEFAULT_SETTINGS);
    settings = { ...DEFAULT_SETTINGS, ...stored };
  } catch {}

  try {
    const res = await chrome.runtime.sendMessage({ type: 'get-status' });
    if (res?.status) engineStatus = res.status;
  } catch {}

  attachBoard(findBoard());

  // Handle Chess.com SPA page transitions and self-heal if board/engine becomes ready later.
  setInterval(() => {
    if (!boardEl || !boardEl.isConnected) {
      const current = findBoard();
      if (current !== boardEl) {
        attachBoard(current);
      }
      return;
    }
    schedulePositionOverlay();
    if (settings.enabled && engineStatus.state === 'ready' && !lastAnalysis && !inFlightFen) {
      queryBridge();
      syncPosition(true);
    }
  }, 1500);
}

init();
