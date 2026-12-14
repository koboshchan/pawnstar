/**
 * Runs in the page's MAIN world on chess.com.
 * Read-only bridge that inspects Chess.com's <wc-chess-board> / <chess-board>
 * custom element state (`board.game.getFEN()`, orientation, playing side)
 * and replies to the extension's isolated content script via window.postMessage.
 */
(() => {
  if (window.__pawnstarPageBridgeInstalled) return;
  window.__pawnstarPageBridgeInstalled = true;

  const EXT_SOURCE = 'pawnstar-ext';
  const PAGE_SOURCE = 'pawnstar-page';
  let hookedGame = null;
  let cachedBoard = null;
  let lastEmittedSig = null;
  let emitQueued = false;

  function findBoardElement() {
    if (cachedBoard && cachedBoard.isConnected) {
      return cachedBoard;
    }
    const candidates = document.querySelectorAll('wc-chess-board, chess-board');
    let best = null;
    let bestArea = 0;
    for (let i = 0; i < candidates.length; i++) {
      const el = candidates[i];
      const rect = el.getBoundingClientRect();
      const area = rect.width * rect.height;
      if (rect.width >= 120 && rect.height >= 120 && area > bestArea) {
        best = el;
        bestArea = area;
      }
    }
    cachedBoard = best || candidates[0] || null;
    return cachedBoard;
  }

  function normalizeColor(value) {
    if (value === 1 || value === 'w' || value === 'white') return 'w';
    if (value === 2 || value === 'b' || value === 'black') return 'b';
    return null;
  }

  function readBoardState() {
    const board = findBoardElement();
    if (!board) return { found: false };

    const game = board.game || board._game || null;
    let fen = null;
    let turn = null;
    let playingAs = null;
    let flipped = board.classList.contains('flipped');
    let gameOver = false;

    if (game) {
      try {
        if (typeof game.getFEN === 'function') {
          fen = game.getFEN();
        } else if (typeof game.fen === 'string') {
          fen = game.fen;
        }
      } catch {
        // Ignore internal Chess.com getters that throw before game init.
      }

      try {
        if (typeof game.getTurn === 'function') {
          turn = normalizeColor(game.getTurn());
        }
      } catch {}

      try {
        if (typeof game.getPlayingAs === 'function') {
          playingAs = normalizeColor(game.getPlayingAs());
        }
      } catch {}

      try {
        if (typeof game.getOptions === 'function') {
          const opts = game.getOptions();
          if (opts && typeof opts.flipped === 'boolean') {
            flipped = opts.flipped;
          }
        }
      } catch {}

      try {
        if (typeof game.isGameOver === 'function') {
          gameOver = Boolean(game.isGameOver());
        }
      } catch {}

      attachGameHooks(game);
    }

    if (!turn && typeof fen === 'string') {
      const parts = fen.split(/\s+/);
      if (parts[1] === 'w' || parts[1] === 'b') turn = parts[1];
    }

    return {
      found: true,
      fen: typeof fen === 'string' && fen.includes('/') ? fen : null,
      turn,
      playingAs,
      flipped,
      gameOver,
    };
  }

  function emitBoardState(force = false) {
    const payload = readBoardState();
    const sig = `${payload.found ? 1 : 0}|${payload.fen || ''}|${payload.turn || ''}|${payload.playingAs || ''}|${payload.flipped ? 1 : 0}|${payload.gameOver ? 1 : 0}`;
    if (!force && sig === lastEmittedSig) return;
    lastEmittedSig = sig;
    window.postMessage(
      {
        source: PAGE_SOURCE,
        type: 'board-state',
        payload,
      },
      '*'
    );
  }

  function scheduleEmit() {
    if (emitQueued) return;
    emitQueued = true;
    queueMicrotask(() => {
      emitQueued = false;
      emitBoardState(false);
    });
  }

  function attachGameHooks(game) {
    if (!game || hookedGame === game || typeof game.on !== 'function') return;
    hookedGame = game;
    for (const eventName of ['Move', 'ResetPosition', 'ModeChanged', 'UpdateOptions', 'Load']) {
      try {
        game.on(eventName, scheduleEmit);
      } catch {
        // Event name unsupported on this board version; ignore.
      }
    }
  }

  function squareToClientPoint(board, sq, flipped) {
    const files = 'abcdefgh';
    const file = files.indexOf(sq[0]);
    const rank = Number(sq[1]);
    if (file < 0 || rank < 1 || rank > 8) return null;
    const rect = board.getBoundingClientRect();
    if (rect.width < 80 || rect.height < 80) return null;
    const col = flipped ? 7 - file : file;
    const row = flipped ? rank - 1 : 8 - rank;
    return {
      x: rect.left + ((col + 0.5) * rect.width) / 8,
      y: rect.top + ((row + 0.5) * rect.height) / 8,
    };
  }

  function dispatchClickAt(target, x, y) {
    const base = {
      bubbles: true,
      cancelable: true,
      composed: true,
      view: window,
      clientX: x,
      clientY: y,
      button: 0,
      buttons: 1,
    };
    target.dispatchEvent(new PointerEvent('pointerdown', { ...base, pointerId: 1, pointerType: 'mouse', isPrimary: true }));
    target.dispatchEvent(new MouseEvent('mousedown', base));
    target.dispatchEvent(new PointerEvent('pointerup', { ...base, buttons: 0, pointerId: 1, pointerType: 'mouse', isPrimary: true }));
    target.dispatchEvent(new MouseEvent('mouseup', { ...base, buttons: 0 }));
    target.dispatchEvent(new MouseEvent('click', { ...base, buttons: 0 }));
  }

  function executeMove({ from, to, promotion, flipped, expectedFen }) {
    const board = findBoardElement();
    if (!board || !from || !to) return false;

    const game = board.game || board._game || null;
    const beforeFen = typeof game?.getFEN === 'function' ? game.getFEN() : null;
    if (expectedFen && beforeFen && beforeFen.split(/\s+/)[0] !== expectedFen.split(/\s+/)[0]) {
      return false;
    }

    // Strategy 1: Use Chess.com's board.game.move API if available.
    if (game && typeof game.move === 'function') {
      try {
        let movePayload = { from, to, animate: true, userGenerated: true };
        if (promotion) movePayload.promotion = promotion;

        if (typeof game.getLegalMoves === 'function') {
          const legal = game.getLegalMoves() || [];
          const match = legal.find(
            (m) =>
              m.from === from &&
              m.to === to &&
              (!promotion || m.promotion === promotion)
          );
          if (match) {
            movePayload = { ...match, animate: true, userGenerated: true };
          }
        }

        game.move(movePayload);
        const afterFen = typeof game.getFEN === 'function' ? game.getFEN() : null;
        if (!beforeFen || (afterFen && afterFen !== beforeFen)) {
          setTimeout(emitBoardState, 24);
          return true;
        }
      } catch {
        // Fall through to pointer click fallback.
      }
    }

    // Strategy 2: Pointer click-to-move fallback on the board squares.
    const isFlipped =
      typeof flipped === 'boolean' ? flipped : board.classList.contains('flipped');
    const fromPt = squareToClientPoint(board, from, isFlipped);
    const toPt = squareToClientPoint(board, to, isFlipped);
    if (!fromPt || !toPt) return false;

    const fromTarget = document.elementFromPoint(fromPt.x, fromPt.y) || board;
    dispatchClickAt(fromTarget, fromPt.x, fromPt.y);

    setTimeout(() => {
      const toTarget = document.elementFromPoint(toPt.x, toPt.y) || board;
      dispatchClickAt(toTarget, toPt.x, toPt.y);

      if (promotion) {
        setTimeout(() => {
          const root = board.shadowRoot || board;
          const promoEl =
            root.querySelector(`.promotion-piece[class*="${promotion}"]`) ||
            document.querySelector(`.promotion-piece[class*="${promotion}"]`);
          if (promoEl) {
            const r = promoEl.getBoundingClientRect();
            dispatchClickAt(promoEl, r.left + r.width / 2, r.top + r.height / 2);
          }
          setTimeout(emitBoardState, 40);
        }, 50);
      } else {
        setTimeout(emitBoardState, 40);
      }
    }, 25);

    return true;
  }

  window.addEventListener('message', (event) => {
    if (event.source !== window) return;
    const msg = event.data;
    if (!msg || msg.source !== EXT_SOURCE) return;
    if (msg.type === 'query-board') {
      emitBoardState(true);
    } else if (msg.type === 'execute-move' && msg.payload) {
      executeMove(msg.payload);
    }
  });

  // Emit initial state shortly after mount in case content.js queried before bridge loaded.
  queueMicrotask(() => emitBoardState(true));
})();
