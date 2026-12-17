import { encodeFen, encodeFenInto, encodeGameInto, canonicalUci } from './encoding.js';

export const DEFAULT_SIMULATIONS = 32;
export const DEFAULT_CPUCT = 1.5;
export const DEFAULT_FPU_REDUCTION = 0.10;
export const DEFAULT_LEAF_BATCH = 4;

const UNSET = Symbol('unset');
const vocabCache = new WeakMap();
const vocabTableCache = new WeakMap();

const LUT_MAX = 512;
const SQRT_LUT = new Float64Array(LUT_MAX);
const INV_1PV_LUT = new Float64Array(LUT_MAX);
for (let i = 0; i < LUT_MAX; i++) {
  SQRT_LUT[i] = Math.sqrt(i > 1 ? i : 1);
  INV_1PV_LUT[i] = 1.0 / (1 + i);
}

const FILES = 'abcdefgh';
const PROMO_CODE = { n: 1, b: 2, r: 3, q: 4 };

// Precomputed 0x88 -> algebraic square string table (for root verbose fallback/formatting)
const ALGEBRAIC_0X88 = new Array(128);
const SQ64_FROM_0X88 = new Int8Array(128).fill(-1);
for (let r = 0; r < 8; r++) {
  for (let f = 0; f < 8; f++) {
    const idx88 = (r << 4) | f;
    const rankNum = 8 - r;
    ALGEBRAIC_0X88[idx88] = FILES[f] + rankNum;
    SQ64_FROM_0X88[idx88] = ((7 - r) << 3) | f;
  }
}

function getVocabMap(vocabulary) {
  let map = vocabCache.get(vocabulary);
  if (!map) {
    map = new Map(vocabulary.map((m, i) => [m, i]));
    vocabCache.set(vocabulary, map);
  }
  return map;
}

/**
 * O(1) numeric move-ID lookup table keyed by (from64 << 9) | (to64 << 3) | promoCode.
 */
function getVocabTable(vocabulary) {
  let table = vocabTableCache.get(vocabulary);
  if (!table) {
    table = new Int32Array(64 * 64 * 8).fill(-1);
    for (let i = 0; i < vocabulary.length; i++) {
      const uci = vocabulary[i];
      const f0 = uci.charCodeAt(0) - 97;
      const r0 = uci.charCodeAt(1) - 49;
      const f1 = uci.charCodeAt(2) - 97;
      const r1 = uci.charCodeAt(3) - 49;
      const promo = uci.length > 4 ? (PROMO_CODE[uci[4]] || 0) : 0;
      const from64 = (r0 << 3) | f0;
      const to64 = (r1 << 3) | f1;
      table[(from64 << 9) | (to64 << 3) | promo] = i;
    }
    vocabTableCache.set(vocabulary, table);
  }
  return table;
}

export function tokensToCacheKey(tokens) {
  // 69 small ints in [1..24]; pack as a fast V8 one-byte ASCII string (chars 64..88).
  let s = '';
  for (let i = 0; i < 69; i++) {
    s += String.fromCharCode(64 + tokens[i]);
  }
  return s;
}

export function sigmoid(x) {
  const clamped = Math.max(-20, Math.min(20, Number(x) || 0));
  return 1 / (1 + Math.exp(-clamped));
}

function hasFastChessInternals(game) {
  return (
    game != null &&
    game._board != null &&
    typeof game._moves === 'function' &&
    typeof game._makeMove === 'function' &&
    typeof game._undoMove === 'function' &&
    typeof game._incPositionCount === 'function' &&
    typeof game._decPositionCount === 'function'
  );
}

/**
 * Zero-allocation early-exit insufficient-material detector matching chess.js bit-for-bit.
 * Exits on the very first pawn, rook, queen, or winning minor combination instead of scanning all 64 squares.
 */
function fastIsInsufficientMaterial(board) {
  let knights = 0;
  let bishops = 0;
  let bishopColorMask = 0; // bit 1 = light, bit 2 = dark
  for (let r = 0; r < 8; r++) {
    const base = r << 4;
    for (let f = 0; f < 8; f++) {
      const p = board[base | f];
      if (!p) continue;
      const t = p.type;
      if (t === 'k') continue;
      if (t === 'p' || t === 'r' || t === 'q') return false;
      if (t === 'n') {
        knights += 1;
        if (knights + bishops > 1) return false;
      } else if (t === 'b') {
        if (knights > 0) return false;
        bishops += 1;
        bishopColorMask |= ((r + f) & 1) ? 2 : 1;
        if (bishopColorMask === 3) return false;
      }
    }
  }
  return true;
}

/**
 * Exact terminal value in side-to-move win probability (draw = 0.5, checkmated = 0.0).
 * Returns null if the position is non-terminal.
 */
export function terminalValue(game, precomputedMoves = null) {
  const fast = hasFastChessInternals(game);
  if (precomputedMoves !== null) {
    if (precomputedMoves.length === 0) {
      return game.isCheck() ? 0.0 : 0.5;
    }
    if (fast) {
      if (game._halfMoves >= 100) return 0.5;
      if (game._halfMoves >= 4 && game._positionCount && (game._positionCount.get(game._hash) || 0) >= 3) {
        return 0.5;
      }
      if (fastIsInsufficientMaterial(game._board)) return 0.5;
      return null;
    }
    if (
      game.isDrawByFiftyMoves() ||
      game.isThreefoldRepetition() ||
      game.isInsufficientMaterial()
    ) {
      return 0.5;
    }
    return null;
  }
  if (fast) {
    const moves = game._moves();
    if (moves.length === 0) {
      return game.isCheck() ? 0.0 : 0.5;
    }
    if (game._halfMoves >= 100) return 0.5;
    if (game._halfMoves >= 4 && game._positionCount && (game._positionCount.get(game._hash) || 0) >= 3) {
      return 0.5;
    }
    if (fastIsInsufficientMaterial(game._board)) return 0.5;
    return null;
  }
  if (game.isCheckmate()) return 0.0;
  if (game.isDraw()) return 0.5;
  return null;
}

function makeNode(prior = 1.0, move = null, logit = 0.0, rawMove = null) {
  return {
    prior,
    move,
    rawMove,
    logit,
    visits: 0,
    total: 0.0,
    children: null,
    term: UNSET,
  };
}

function selectChild(node, cPuct, fpuReduction) {
  const vis = node.visits;
  const parentQ = vis > 0 ? node.total / vis : 0.5;
  const fpu = fpuReduction != null ? Math.max(0.0, parentQ - fpuReduction) : 0.5;
  const cScale = cPuct * (vis < LUT_MAX ? SQRT_LUT[vis] : Math.sqrt(vis));
  let best = null;
  let bestScore = -Infinity;
  const children = node.children;
  for (let i = 0, len = children.length; i < len; i++) {
    const child = children[i];
    const v = child.visits;
    let score;
    if (v > 0) {
      const q = 1.0 - child.total / v;
      // Exact terminal nodes have zero uncertainty once visited once; do not waste
      // exploration bonus re-evaluating solved draws while winning.
      const solved = child.term !== UNSET && child.term !== null;
      score = solved
        ? q
        : q + cScale * child.prior * (v < LUT_MAX ? INV_1PV_LUT[v] : 1.0 / (1 + v));
    } else {
      score = fpu + cScale * child.prior;
    }
    if (score > bestScore) {
      bestScore = score;
      best = child;
    }
  }
  return best;
}

function backup(path, value) {
  let v = value;
  for (let i = path.length - 1; i >= 0; i--) {
    const node = path[i];
    node.visits += 1;
    node.total += v;
    v = 1.0 - v;
  }
}

function applyVirtualLoss(path) {
  path[0].visits += 1;
  for (let i = 1; i < path.length; i++) {
    path[i].visits += 1;
    path[i].total += 1.0;
  }
}

function revertVirtualLoss(path) {
  path[0].visits -= 1;
  for (let i = 1; i < path.length; i++) {
    path[i].visits -= 1;
    path[i].total -= 1.0;
  }
}

function expandNodeFast(node, rawMoves, black, logits, vocabTable) {
  const n = rawMoves.length;
  if (n === 0) {
    node.children = [];
    return;
  }
  const xor = black ? 56 : 0;
  const rawLogits = new Float64Array(n);
  let maxLogit = -Infinity;
  for (let i = 0; i < n; i++) {
    const m = rawMoves[i];
    const from64 = SQ64_FROM_0X88[m.from] ^ xor;
    const to64 = SQ64_FROM_0X88[m.to] ^ xor;
    const promo = m.promotion ? (PROMO_CODE[m.promotion] || 0) : 0;
    const id = vocabTable[(from64 << 9) | (to64 << 3) | promo];
    if (id < 0) {
      throw new Error('Legal move missing from vocabulary');
    }
    const val = Number(logits[id]);
    rawLogits[i] = val;
    if (val > maxLogit) maxLogit = val;
  }

  let sumExp = 0.0;
  const weights = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const w = Math.exp(rawLogits[i] - maxLogit);
    weights[i] = w;
    sumExp += w;
  }

  const invSum = sumExp > 0 ? 1.0 / sumExp : 1.0 / n;
  const children = new Array(n);
  for (let i = 0; i < n; i++) {
    children[i] = makeNode(weights[i] * invSum, null, rawLogits[i], rawMoves[i]);
  }
  node.children = children;
}

function expandNode(node, game, logits, vocabMap) {
  const moves = game.moves({ verbose: true });
  if (!moves.length) {
    node.children = [];
    return;
  }
  const black = game.turn() === 'b';
  const rawLogits = new Float64Array(moves.length);
  let maxLogit = -Infinity;
  for (let i = 0; i < moves.length; i++) {
    const id = vocabMap.get(canonicalUci(moves[i], black));
    if (id === undefined) {
      throw new Error('Legal move missing from vocabulary');
    }
    const val = Number(logits[id]);
    rawLogits[i] = val;
    if (val > maxLogit) maxLogit = val;
  }

  let sumExp = 0.0;
  const weights = new Float64Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const w = Math.exp(rawLogits[i] - maxLogit);
    weights[i] = w;
    sumExp += w;
  }

  const invSum = sumExp > 0 ? 1.0 / sumExp : 1.0 / moves.length;
  const children = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    children[i] = makeNode(weights[i] * invSum, moves[i], rawLogits[i], null);
  }
  node.children = children;
}

function resolveFastMove(game, child, rootRawMoves, verboseByUci) {
  if (child.move) return child.move;
  const raw = child.rawMove;
  const from = ALGEBRAIC_0X88[raw.from];
  const to = ALGEBRAIC_0X88[raw.to];
  if (typeof game._moveToSan === 'function' && rootRawMoves) {
    const san = game._moveToSan(raw, rootRawMoves);
    return {
      from,
      to,
      promotion: raw.promotion,
      piece: raw.piece,
      color: raw.color,
      san,
    };
  }
  const uci = `${from}${to}${raw.promotion || ''}`;
  return (verboseByUci && verboseByUci.get(uci)) || {
    from,
    to,
    promotion: raw.promotion,
    piece: raw.piece,
    san: uci,
  };
}

function formatMove(child, sumVisits, fallbackQ, game, rootRawMoves, verboseByUci) {
  const move = child.move || resolveFastMove(game, child, rootRawMoves, verboseByUci);
  const q = child.visits > 0 ? 1.0 - child.total / child.visits : fallbackQ;
  const prob = sumVisits > 0 ? child.visits / sumVisits : child.prior;
  return {
    move,
    from: move.from,
    to: move.to,
    promotion: move.promotion || null,
    uci: `${move.from}${move.to}${move.promotion || ''}`,
    san: move.san,
    prob,
    visits: child.visits,
    q,
    prior: child.prior,
    logit: child.logit,
  };
}

function findImmediateMateFast(game, rawMoves) {
  for (let i = 0; i < rawMoves.length; i++) {
    const m = rawMoves[i];
    game._makeMove(m);
    const mated = game.isCheck() && game._moves().length === 0;
    game._undoMove();
    if (mated) {
      const from = ALGEBRAIC_0X88[m.from];
      const to = ALGEBRAIC_0X88[m.to];
      if (typeof game._moveToSan === 'function') {
        return {
          from,
          to,
          promotion: m.promotion,
          piece: m.piece,
          color: m.color,
          san: game._moveToSan(m, rawMoves),
        };
      }
      const targetUci = `${from}${to}${m.promotion || ''}`;
      const verbose = game.moves({ verbose: true });
      return (
        verbose.find((vm) => `${vm.from}${vm.to}${vm.promotion || ''}` === targetUci) ||
        verbose[0]
      );
    }
  }
  return null;
}

function findImmediateMate(game) {
  const moves = game.moves({ verbose: true });
  for (let i = 0; i < moves.length; i++) {
    if (moves[i].san && moves[i].san.endsWith('#')) return moves[i];
  }
  for (let i = 0; i < moves.length; i++) {
    game.move(moves[i]);
    const mated = game.isCheckmate();
    game.undo();
    if (mated) return moves[i];
  }
  return null;
}

function cacheGet(evalCache, key) {
  if (!evalCache) return undefined;
  const hit = evalCache.get(key);
  if (hit !== undefined) {
    // Refresh LRU order
    evalCache.delete(key);
    evalCache.set(key, hit);
  }
  return hit;
}

function cachePut(evalCache, key, pred, maxEntries) {
  if (!evalCache) return;
  evalCache.set(key, pred);
  if (evalCache.size > maxEntries) {
    const oldest = evalCache.keys().next().value;
    evalCache.delete(oldest);
  }
}

/**
 * PUCT search matching Pawnstar's benchmarked AlphaZero-style search
 * (c_puct=1.5, fpu_reduction=0.10, side-to-move win prob in [0, 1], draw=0.5).
 *
 * Supports optional virtual-loss leaf batching (`evaluateBatch` + `leafBatch > 1`),
 * canonical-token NN evaluation caching (`evalCache`), and cooperative cancellation (`shouldAbort`).
 *
 * @param {import('chess.js').Chess} game - Non-terminal chess.js instance (restored before returning).
 * @param {(tokens: number[] | Uint8Array) => Promise<{policy: ArrayLike<number>, value: number}>} evaluate
 * @param {string[]} vocabulary
 * @param {object} [options]
 */
function computeEarlyStopPlan(children, remaining, maxBatch) {
  // Exact mathematical clinch test: if best non-draw child already has strictly more visits
  // than (secondHighestVisits + remaining), no move can ever catch it.
  let bestNonDraw = null;
  let bestVisits = -1;
  let secondVisits = -1;
  for (let i = 0, len = children.length; i < len; i++) {
    const c = children[i];
    const v = c.visits;
    if (c.term !== 0.5 && v > bestVisits) {
      if (bestVisits > secondVisits) secondVisits = bestVisits;
      bestVisits = v;
      bestNonDraw = c;
    } else if (v > secondVisits) {
      secondVisits = v;
    }
  }
  if (!bestNonDraw || bestVisits <= 0) {
    return { clinched: false, nextBatch: Math.min(maxBatch, remaining) };
  }
  const gap = secondVisits + remaining - bestVisits;
  if (gap < 0) {
    return { clinched: true, nextBatch: 0 };
  }
  let nextBatch = Math.min(maxBatch, remaining);
  // Only shrink the final batch when #1 is dominating (>= 3x #2) and needs <= 2 visits to clinch,
  // avoiding splitting a contested race into multiple small dispatches.
  if (maxBatch > 2) {
    const minToClinch = (gap >> 1) + 1;
    if (minToClinch <= 2 && minToClinch < nextBatch && bestVisits >= Math.max(6, secondVisits * 3)) {
      nextBatch = minToClinch;
    }
  }
  return { clinched: false, nextBatch };
}

export async function puctSearch(game, evaluate, vocabulary, options = {}) {
  const simulations = options.simulations ?? DEFAULT_SIMULATIONS;
  const cPuct = options.cPuct ?? DEFAULT_CPUCT;
  const fpuReduction = options.fpuReduction ?? DEFAULT_FPU_REDUCTION;
  const topK = options.topK ?? 3;
  const leafBatch = Math.max(1, Number(options.leafBatch) || 1);
  const evaluateBatch = options.evaluateBatch || null;
  const evalCache = options.evalCache || null;
  const maxCacheEntries = options.maxCacheEntries ?? 2048;
  const shouldAbort = options.shouldAbort || null;
  const earlyStop = Boolean(options.earlyStop);
  const rootFen = options.rootFen || game.fen({ forceEnpassantSquare: true });

  if (simulations < 1 || cPuct <= 0) {
    throw new Error('Invalid PUCT search parameters');
  }

  const fast = hasFastChessInternals(game);
  const vocabMap = fast ? null : getVocabMap(vocabulary);
  const vocabTable = fast ? getVocabTable(vocabulary) : null;
  const rootRawMoves = fast ? game._moves() : null;

  // Instant mate-in-1 safeguard: never miss a forced mate even if raw policy prior is low.
  const mateMove = fast ? findImmediateMateFast(game, rootRawMoves) : findImmediateMate(game);
  if (mateMove) {
    const entry = {
      move: mateMove,
      from: mateMove.from,
      to: mateMove.to,
      promotion: mateMove.promotion || null,
      uci: `${mateMove.from}${mateMove.to}${mateMove.promotion || ''}`,
      san: mateMove.san,
      prob: 1.0,
      visits: simulations,
      q: 1.0,
      prior: 1.0,
      logit: 100.0,
    };
    return {
      bestMove: entry,
      topMoves: [entry],
      rootWinProb: 1.0,
      rawRootWinProb: 1.0,
      simulations,
      totalVisits: simulations,
      nodesEvaluated: 0,
      cacheHits: 0,
    };
  }

  let nodesEvaluated = 0;
  let cacheHits = 0;

  async function evalSingleTokens(tokens) {
    if (evalCache) {
      const key = tokensToCacheKey(tokens);
      const cached = cacheGet(evalCache, key);
      if (cached !== undefined) {
        cacheHits += 1;
        return cached;
      }
      const pred = await evaluate(tokens);
      nodesEvaluated += 1;
      cachePut(evalCache, key, pred, maxCacheEntries);
      return pred;
    }
    const pred = await evaluate(tokens);
    nodesEvaluated += 1;
    return pred;
  }

  const rootTokens = encodeFen(rootFen);
  const root = makeNode(1.0);
  const rootPred = await evalSingleTokens(rootTokens);
  if (shouldAbort && shouldAbort()) {
    return { aborted: true };
  }

  const rawRootWinProb = sigmoid(rootPred.value);
  if (fast) {
    expandNodeFast(root, rootRawMoves, game._turn === 'b', rootPred.policy, vocabTable);
  } else {
    expandNode(root, game, rootPred.policy, vocabMap);
  }
  root.visits = 1;
  root.total = rawRootWinProb;

  if (!root.children || root.children.length === 0) {
    return {
      bestMove: null,
      topMoves: [],
      rootWinProb: rawRootWinProb,
      rawRootWinProb,
      simulations,
      totalVisits: 0,
      nodesEvaluated,
      cacheHits,
    };
  }

  function buildVerboseMap() {
    if (!fast || typeof game._moveToSan === 'function') return null;
    const map = new Map();
    const verbose = game.moves({ verbose: true });
    for (let i = 0; i < verbose.length; i++) {
      const vm = verbose[i];
      map.set(`${vm.from}${vm.to}${vm.promotion || ''}`, vm);
    }
    return map;
  }

  // Fast path: only 1 legal move — no need to burn 32 simulations.
  if (root.children.length === 1) {
    const only = root.children[0];
    only.visits = simulations;
    only.total = simulations * (1.0 - rawRootWinProb);
    const entry = formatMove(only, simulations, rawRootWinProb, game, rootRawMoves, buildVerboseMap());
    return {
      bestMove: entry,
      topMoves: [entry],
      rootWinProb: rawRootWinProb,
      rawRootWinProb,
      simulations,
      totalVisits: simulations,
      nodesEvaluated,
      cacheHits,
    };
  }

  const stepMake = fast
    ? (child) => {
        game._makeMove(child.rawMove);
        game._incPositionCount();
      }
    : (child) => {
        game.move(child.move);
      };

  const stepUndo = fast
    ? () => {
        const h = game._hash;
        game._undoMove();
        game._decPositionCount(h);
      }
    : () => {
        game.undo();
      };

  if (leafBatch <= 1 || !evaluateBatch) {
    const leafTokens = new Uint8Array(69);
    for (let sim = 0; sim < simulations; sim++) {
      if (shouldAbort && shouldAbort()) return { aborted: true };
      if (earlyStop && sim > 0) {
        const plan = computeEarlyStopPlan(root.children, simulations - sim, 1);
        if (plan.clinched) break;
      }
      let node = root;
      const path = [root];
      let pushed = 0;
      try {
        while (node.children && node.children.length > 0) {
          const child = selectChild(node, cPuct, fpuReduction);
          stepMake(child);
          pushed += 1;
          node = child;
          path.push(node);
        }

        let term = node.term;
        let leafRawMoves = null;
        if (term === UNSET) {
          if (fast) {
            leafRawMoves = game._moves();
            term = terminalValue(game, leafRawMoves);
          } else {
            term = terminalValue(game);
          }
          node.term = term;
        }

        if (term !== null) {
          backup(path, term);
        } else {
          const toks = fast
            ? encodeGameInto(game, leafTokens, 0)
            : encodeFenInto(game.fen({ forceEnpassantSquare: true }), leafTokens, 0);
          const pred = await evalSingleTokens(toks);
          if (fast) {
            expandNodeFast(node, leafRawMoves || game._moves(), game._turn === 'b', pred.policy, vocabTable);
          } else {
            expandNode(node, game, pred.policy, vocabMap);
          }
          backup(path, sigmoid(pred.value));
        }
      } finally {
        while (pushed > 0) {
          stepUndo();
          pushed -= 1;
        }
      }
    }
  } else {
    // Virtual-loss batched leaf evaluation (amortizes ORT WebGPU/WASM dispatch & weight reads)
    let simsDone = 0;
    while (simsDone < simulations) {
      if (shouldAbort && shouldAbort()) return { aborted: true };
      const remaining = simulations - simsDone;
      let stepBatch = Math.min(leafBatch, remaining);
      if (earlyStop && simsDone > 0) {
        const plan = computeEarlyStopPlan(root.children, remaining, leafBatch);
        if (plan.clinched) break;
        stepBatch = plan.nextBatch;
      }
      simsDone += stepBatch;

      const pendingUncached = []; // { tokens, key, rawMoves, black, node, path, fen }
      const nodeToPendingIdx = new Map();
      const dupPaths = []; // { node, path }
      const vlossPaths = [];

      for (let b = 0; b < stepBatch; b++) {
        let node = root;
        const path = [root];
        let pushed = 0;
        try {
          while (node.children && node.children.length > 0) {
            const child = selectChild(node, cPuct, fpuReduction);
            stepMake(child);
            pushed += 1;
            node = child;
            path.push(node);
          }

          let term = node.term;
          let leafRawMoves = null;
          if (term === UNSET) {
            if (fast) {
              leafRawMoves = game._moves();
              term = terminalValue(game, leafRawMoves);
            } else {
              term = terminalValue(game);
            }
            node.term = term;
          }

          if (term !== null) {
            backup(path, term);
          } else if (nodeToPendingIdx.has(node)) {
            applyVirtualLoss(path);
            vlossPaths.push(path);
            dupPaths.push({ node, path });
          } else {
            const toks = new Uint8Array(69);
            if (fast) {
              encodeGameInto(game, toks, 0);
            } else {
              encodeFenInto(game.fen({ forceEnpassantSquare: true }), toks, 0);
            }
            const key = evalCache ? tokensToCacheKey(toks) : null;
            const cached = key ? cacheGet(evalCache, key) : undefined;
            if (cached !== undefined) {
              // Cache hit! Expand & back up immediately so subsequent leaves in the same batch
              // see the real expanded subtree instead of wasting a virtual-loss slot.
              cacheHits += 1;
              if (fast) {
                expandNodeFast(node, leafRawMoves || game._moves(), game._turn === 'b', cached.policy, vocabTable);
              } else {
                expandNode(node, game, cached.policy, vocabMap);
              }
              backup(path, sigmoid(cached.value));
            } else {
              applyVirtualLoss(path);
              vlossPaths.push(path);
              nodeToPendingIdx.set(node, pendingUncached.length);
              pendingUncached.push({
                tokens: toks,
                key,
                rawMoves: leafRawMoves || (fast ? game._moves() : null),
                black: fast ? game._turn === 'b' : game.turn() === 'b',
                fen: fast ? null : game.fen({ forceEnpassantSquare: true }),
                node,
                path,
              });
            }
          }
        } finally {
          while (pushed > 0) {
            stepUndo();
            pushed -= 1;
          }
        }
      }

      if (pendingUncached.length > 0) {
        // Deduplicate identical canonical token keys within the same batch
        const uniqueRows = [];
        const uniqueKeys = [];
        const itemToUnique = new Int32Array(pendingUncached.length);
        const keyToUnique = new Map();
        for (let i = 0; i < pendingUncached.length; i++) {
          const item = pendingUncached[i];
          const k = item.key || tokensToCacheKey(item.tokens);
          let uIdx = keyToUnique.get(k);
          if (uIdx === undefined) {
            uIdx = uniqueRows.length;
            keyToUnique.set(k, uIdx);
            uniqueRows.push(item.tokens);
            uniqueKeys.push(k);
          }
          itemToUnique[i] = uIdx;
        }

        let batchPreds;
        try {
          batchPreds =
            uniqueRows.length === 1
              ? [await evaluate(uniqueRows[0])]
              : await evaluateBatch(uniqueRows);
        } catch (err) {
          for (let i = 0; i < vlossPaths.length; i++) revertVirtualLoss(vlossPaths[i]);
          throw err;
        }
        for (let i = 0; i < vlossPaths.length; i++) revertVirtualLoss(vlossPaths[i]);

        if (shouldAbort && shouldAbort()) return { aborted: true };

        nodesEvaluated += uniqueRows.length;
        if (evalCache) {
          for (let u = 0; u < uniqueRows.length; u++) {
            cachePut(evalCache, uniqueKeys[u], batchPreds[u], maxCacheEntries);
          }
        }

        const valueByNode = new Map();
        for (let i = 0; i < pendingUncached.length; i++) {
          const item = pendingUncached[i];
          const pred = batchPreds[itemToUnique[i]];
          if (fast) {
            expandNodeFast(item.node, item.rawMoves, item.black, pred.policy, vocabTable);
          } else {
            const tempGame = new game.constructor(item.fen);
            expandNode(item.node, tempGame, pred.policy, vocabMap);
          }
          const val = sigmoid(pred.value);
          valueByNode.set(item.node, val);
          backup(item.path, val);
        }
        for (let i = 0; i < dupPaths.length; i++) {
          backup(dupPaths[i].path, valueByNode.get(dupPaths[i].node));
        }
      }
    }
  }

  const rootWinProb = root.visits > 0 ? root.total / root.visits : rawRootWinProb;
  const fallbackQ = Math.max(0.0, rootWinProb - (fpuReduction ?? 0));
  const avoidDraw = rootWinProb >= 0.60;
  let sumVisits = 0;
  for (let i = 0; i < root.children.length; i++) {
    sumVisits += root.children[i].visits;
  }

  const ranked = root.children.slice().sort((a, b) => {
    if (avoidDraw) {
      const penA = a.term === 0.5 ? 1 : 0;
      const penB = b.term === 0.5 ? 1 : 0;
      if (penA !== penB) return penA - penB;
    }
    if (b.visits !== a.visits) return b.visits - a.visits;
    const qa = a.visits > 0 ? 1.0 - a.total / a.visits : fallbackQ;
    const qb = b.visits > 0 ? 1.0 - b.total / b.visits : fallbackQ;
    if (Math.abs(qb - qa) > 1e-9) return qb - qa;
    return b.prior - a.prior;
  });

  const k = Math.max(1, Math.min(ranked.length, topK));
  const verboseByUci = buildVerboseMap();
  const topMoves = ranked
    .slice(0, k)
    .map((c) => formatMove(c, sumVisits, fallbackQ, game, rootRawMoves, verboseByUci));

  return {
    bestMove: topMoves[0] || null,
    topMoves,
    rootWinProb,
    rawRootWinProb,
    simulations,
    totalVisits: sumVisits,
    nodesEvaluated,
    cacheHits,
  };
}
