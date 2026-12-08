const FILES = 'abcdefgh';

const PIECE_CLASS_TO_FEN = {
  wp: 'P',
  wn: 'N',
  wb: 'B',
  wr: 'R',
  wq: 'Q',
  wk: 'K',
  bp: 'p',
  bn: 'n',
  bb: 'b',
  br: 'r',
  bq: 'q',
  bk: 'k',
};

/**
 * Converts an 8x8 board matrix (row 0 = rank 8, row 7 = rank 1; col 0 = file a)
 * into a FEN piece-placement string.
 */
export function gridToPlacement(grid) {
  const rows = [];
  for (let r = 0; r < 8; r++) {
    let row = '';
    let empty = 0;
    for (let c = 0; c < 8; c++) {
      const piece = grid[r][c];
      if (!piece) {
        empty++;
      } else {
        if (empty > 0) {
          row += String(empty);
          empty = 0;
        }
        row += piece;
      }
    }
    if (empty > 0) row += String(empty);
    rows.push(row);
  }
  return rows.join('/');
}

/**
 * Parses a FEN piece-placement string into an 8x8 matrix.
 */
export function placementToGrid(placement) {
  const grid = Array.from({ length: 8 }, () => Array(8).fill(null));
  const ranks = placement.split('/');
  if (ranks.length !== 8) return null;
  for (let r = 0; r < 8; r++) {
    let c = 0;
    for (const ch of ranks[r]) {
      if (ch >= '1' && ch <= '8') {
        c += Number(ch);
      } else {
        if (c >= 8) return null;
        grid[r][c++] = ch;
      }
    }
    if (c !== 8) return null;
  }
  return grid;
}

/**
 * Returns true if an 8x8 grid contains exactly one white king and one black king.
 */
export function hasBothKings(grid) {
  if (!grid || grid.length !== 8) return false;
  let whiteKings = 0;
  let blackKings = 0;
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const p = grid[r][c];
      if (p === 'K') whiteKings++;
      else if (p === 'k') blackKings++;
    }
  }
  return whiteKings === 1 && blackKings === 1;
}

/**
 * Validates that a FEN piece-placement string parses to an 8x8 board with both kings.
 */
export function isValidPlacement(placement) {
  if (typeof placement !== 'string') return false;
  const grid = placementToGrid(placement);
  return hasBothKings(grid);
}

/**
 * Parses Chess.com piece descriptors ({ pieceClass, squareClass }) into an 8x8 grid.
 * Returns null if the board snapshot is incomplete (e.g., mid-animation missing a king).
 */
export function parsePiecesToGrid(pieces) {
  const grid = Array.from({ length: 8 }, () => Array(8).fill(null));
  let count = 0;

  for (const item of pieces) {
    const fenChar = PIECE_CLASS_TO_FEN[item.pieceCode];
    if (!fenChar) continue;
    const fileIdx = item.file - 1;
    const rankIdx = 8 - item.rank;
    if (fileIdx < 0 || fileIdx > 7 || rankIdx < 0 || rankIdx > 7) continue;
    grid[rankIdx][fileIdx] = fenChar;
    count++;
  }

  return count >= 2 && hasBothKings(grid) ? grid : null;
}

/**
 * Extracts piece tokens and highlighted squares from a Chess.com board DOM element.
 */
export function readDomBoardSnapshot(boardEl) {
  if (!boardEl) return null;

  const root = boardEl.shadowRoot || boardEl;
  const pieceEls = root.querySelectorAll('.piece');
  const pieces = [];
  let dragging = false;

  for (const el of pieceEls) {
    if (el.classList.contains('dragging')) {
      dragging = true;
    }
    let pieceCode = null;
    let file = 0;
    let rank = 0;
    for (const cls of el.classList) {
      if (PIECE_CLASS_TO_FEN[cls]) {
        pieceCode = cls;
      } else if (cls.startsWith('square-')) {
        const m = cls.match(/^square-([1-8])([1-8])$/);
        if (m) {
          file = Number(m[1]);
          rank = Number(m[2]);
        }
      }
    }
    if (pieceCode && file && rank) {
      pieces.push({ pieceCode, file, rank });
    }
  }

  const grid = parsePiecesToGrid(pieces);
  if (!grid) return null;

  const highlights = [];
  for (const el of root.querySelectorAll('.highlight')) {
    for (const cls of el.classList) {
      if (cls.startsWith('square-')) {
        const m = cls.match(/^square-([1-8])([1-8])$/);
        if (m) {
          highlights.push({ file: Number(m[1]), rank: Number(m[2]) });
        }
      }
    }
  }

  const flipped = detectFlipped(boardEl);
  return {
    grid,
    placement: gridToPlacement(grid),
    highlights,
    flipped,
    dragging,
  };
}

export function detectFlipped(boardEl) {
  if (!boardEl) return false;
  const root = boardEl.shadowRoot || boardEl;
  if (boardEl.classList.contains('flipped')) return true;
  if (boardEl.getAttribute('flipped') === 'true') return true;
  const innerBoard = root.querySelector?.('.board');
  if (innerBoard?.classList.contains('flipped')) return true;
  const coords = root.querySelectorAll('svg.coordinates text, .coordinates text');
  if (coords.length > 0) {
    // First rank coordinate in DOM is top-left: '8' for white-at-bottom, '1' for black-at-bottom.
    const firstText = coords[0].textContent?.trim();
    if (firstText === '1') return true;
    if (firstText === '8') return false;
  }
  return false;
}

/**
 * Infers castling rights from current home-square pieces intersected with previous rights.
 */
export function inferCastlingRights(grid, prevRights = 'KQkq') {
  let rights = '';
  const hasK = grid[7][4] === 'K';
  const hask = grid[0][4] === 'k';
  if (prevRights.includes('K') && hasK && grid[7][7] === 'R') rights += 'K';
  if (prevRights.includes('Q') && hasK && grid[7][0] === 'R') rights += 'Q';
  if (prevRights.includes('k') && hask && grid[0][7] === 'r') rights += 'k';
  if (prevRights.includes('q') && hask && grid[0][0] === 'r') rights += 'q';
  return rights || '-';
}

/**
 * Diffs two 8x8 grids to determine who just moved and whether a double pawn push
 * created an en passant square.
 */
export function inferTransitionFromGrids(prevGrid, nextGrid) {
  if (!prevGrid || !nextGrid) return null;

  const vacated = [];
  const arrived = [];

  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const before = prevGrid[r][c];
      const after = nextGrid[r][c];
      if (before === after) continue;
      if (before && !after) {
        vacated.push({ r, c, piece: before });
      } else if (after) {
        arrived.push({ r, c, piece: after, captured: before });
      }
    }
  }

  if (arrived.length === 0) return null;

  const isWhite = (p) => p === p.toUpperCase();
  const movedColor = isWhite(arrived[0].piece) ? 'w' : 'b';
  const nextTurn = movedColor === 'w' ? 'b' : 'w';

  let epSquare = '-';
  if (vacated.length === 1 && arrived.length === 1) {
    const v = vacated[0];
    const a = arrived[0];
    if (v.piece === 'P' && a.piece === 'P' && v.c === a.c && v.r === 6 && a.r === 4) {
      epSquare = `${FILES[v.c]}3`;
    } else if (v.piece === 'p' && a.piece === 'p' && v.c === a.c && v.r === 1 && a.r === 3) {
      epSquare = `${FILES[v.c]}6`;
    }
  }

  return { movedColor, nextTurn, epSquare };
}

/**
 * Infers whose turn it is on an initial DOM snapshot (no prior state).
 */
export function inferTurnFromDom(grid, highlights, movePlyCount = null) {
  if (typeof movePlyCount === 'number' && movePlyCount >= 0) {
    return movePlyCount % 2 === 0 ? 'w' : 'b';
  }

  // Starting position always has White to move.
  if (gridToPlacement(grid) === 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR') {
    return 'w';
  }

  // Check if one of the highlighted last-move squares contains a piece.
  for (const sq of highlights || []) {
    const piece = grid[8 - sq.rank]?.[sq.file - 1];
    if (piece) {
      const movedWhite = piece === piece.toUpperCase();
      return movedWhite ? 'b' : 'w';
    }
  }

  return 'w';
}

/**
 * Counts plies currently listed in Chess.com's move list (if visible).
 */
export function readMoveListPlyCount(doc = document) {
  const nodes = doc.querySelectorAll(
    'wc-simple-move-list .node[data-ply], .move-list .node[data-ply], [data-whole-move-number] [data-ply]'
  );
  if (nodes.length > 0) {
    const selected = doc.querySelector(
      'wc-simple-move-list .node.selected[data-ply], .move-list .node.selected[data-ply], [data-ply].selected'
    );
    if (selected) {
      const ply = Number(selected.getAttribute('data-ply'));
      if (Number.isFinite(ply) && ply >= 0) return ply;
    }
    let maxPly = 0;
    for (const node of nodes) {
      const ply = Number(node.getAttribute('data-ply'));
      if (Number.isFinite(ply) && ply > maxPly) maxPly = ply;
    }
    if (maxPly > 0) return maxPly;
  }
  return null;
}

/**
 * Builds a complete FEN string from a DOM snapshot + optional previous tracked state.
 */
export function buildFenFromDomSnapshot(snapshot, prevState = null, movePlyCount = null) {
  const { grid, placement, highlights } = snapshot;

  // Reset tracking when board returns to the initial position.
  if (placement === 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR') {
    return {
      fen: `${placement} w KQkq - 0 1`,
      turn: 'w',
      castling: 'KQkq',
      ep: '-',
      grid,
      placement,
    };
  }

  let turn = 'w';
  let ep = '-';
  let castling;

  const transition =
    prevState && prevState.placement !== placement
      ? inferTransitionFromGrids(prevState.grid, grid)
      : null;

  if (transition) {
    turn = transition.nextTurn;
    ep = transition.epSquare;
    castling = inferCastlingRights(grid, prevState.castling || 'KQkq');
  } else if (prevState && prevState.placement === placement) {
    turn = prevState.turn;
    ep = prevState.ep;
    castling = prevState.castling;
  } else {
    turn = inferTurnFromDom(grid, highlights, movePlyCount);
    castling = inferCastlingRights(grid, 'KQkq');
  }

  return {
    fen: `${placement} ${turn} ${castling} ${ep} 0 1`,
    turn,
    castling,
    ep,
    grid,
    placement,
  };
}

/**
 * Maps an algebraic square (e.g. 'e4') to SVG center coordinates in an 800x800 board viewBox.
 */
export function squareToCenter(square, flipped = false) {
  const file = FILES.indexOf(square[0]);
  const rank = Number(square[1]);
  if (file < 0 || rank < 1 || rank > 8) return null;
  const col = flipped ? 7 - file : file;
  const row = flipped ? rank - 1 : 8 - rank;
  return {
    x: col * 100 + 50,
    y: row * 100 + 50,
    col,
    row,
  };
}

/**
 * Computes SVG polygon points for a clean chess arrow from `fromSq` to `toSq`
 * in an 800x800 viewBox.
 */
export function computeArrowGeometry(fromSq, toSq, flipped = false, scale = 1) {
  const start = squareToCenter(fromSq, flipped);
  const end = squareToCenter(toSq, flipped);
  if (!start || !end) return null;

  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const dist = Math.hypot(dx, dy);
  if (dist < 1) return null;

  const ux = dx / dist;
  const uy = dy / dist;
  const px = -uy;
  const py = ux;

  const startOffset = 22 * scale;
  const headLength = Math.min(44 * scale, dist * 0.45);
  const shaftHalf = 10.5 * scale;
  const headHalf = 25 * scale;

  const sx = start.x + ux * startOffset;
  const sy = start.y + uy * startOffset;
  const tipX = end.x - ux * 6;
  const tipY = end.y - uy * 6;
  const neckX = tipX - ux * headLength;
  const neckY = tipY - uy * headLength;

  const points = [
    [sx + px * shaftHalf, sy + py * shaftHalf],
    [neckX + px * shaftHalf, neckY + py * shaftHalf],
    [neckX + px * headHalf, neckY + py * headHalf],
    [tipX, tipY],
    [neckX - px * headHalf, neckY - py * headHalf],
    [neckX - px * shaftHalf, neckY - py * shaftHalf],
    [sx - px * shaftHalf, sy - py * shaftHalf],
  ];

  return {
    start,
    end,
    polygonPoints: points.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' '),
    labelX: (sx + neckX) / 2,
    labelY: (sy + neckY) / 2,
  };
}

/**
 * Computes randomized auto-move delay in milliseconds:
 * delayMs ± randomizerMs, clamped to >= 0 ms.
 */
export function computeAutoMoveDelay(delayMs, randomizerMs, random = Math.random) {
  const base = Math.max(0, Number(delayMs) || 0);
  const jitter = Math.max(0, Number(randomizerMs) || 0);
  if (jitter === 0) return Math.round(base);
  const offset = (random() * 2 - 1) * jitter;
  return Math.max(0, Math.round(base + offset));
}

