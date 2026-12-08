import { encodeFen, canonicalUci } from './encoding.js';

export const DEFAULT_SIMULATIONS = 32;
export const DEFAULT_CPUCT = 1.5;
export const DEFAULT_FPU_REDUCTION = 0.10;

const UNSET = Symbol('unset');
const vocabCache = new WeakMap();

function getVocabMap(vocabulary) {
  let map = vocabCache.get(vocabulary);
  if (!map) {
    map = new Map(vocabulary.map((m, i) => [m, i]));
    vocabCache.set(vocabulary, map);
  }
  return map;
}

export function sigmoid(x) {
  const clamped = Math.max(-20, Math.min(20, Number(x) || 0));
  return 1 / (1 + Math.exp(-clamped));
}

/**
 * Exact terminal value in side-to-move win probability (draw = 0.5, checkmated = 0.0).
 * Returns null if the position is non-terminal.
 */
export function terminalValue(game) {
  if (game.isCheckmate()) return 0.0;
  if (
    game.isStalemate() ||
    game.isThreefoldRepetition() ||
    game.isInsufficientMaterial() ||
    game.isDraw()
  ) {
    return 0.5;
  }
  return null;
}

function makeNode(prior = 1.0, move = null, logit = 0.0) {
  return {
    prior,
    move,
    logit,
    visits: 0,
    total: 0.0,
    children: null,
    term: UNSET,
  };
}

function selectChild(node, cPuct, fpuReduction) {
  const parentQ = node.visits > 0 ? node.total / node.visits : 0.5;
  const fpu = fpuReduction != null ? Math.max(0.0, parentQ - fpuReduction) : 0.5;
  const scale = Math.sqrt(Math.max(1, node.visits));
  let best = null;
  let bestScore = -Infinity;
  const children = node.children;
  for (let i = 0; i < children.length; i++) {
    const child = children[i];
    const v = child.visits;
    const q = v > 0 ? 1.0 - child.total / v : fpu;
    // Exact terminal nodes have zero uncertainty once visited once; do not waste
    // exploration bonus re-evaluating solved draws while winning.
    const solved = v > 0 && child.term !== UNSET && child.term !== null;
    const u = solved ? 0.0 : (cPuct * child.prior * scale) / (1 + v);
    const score = q + u;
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
    children[i] = makeNode(weights[i] * invSum, moves[i], rawLogits[i]);
  }
  node.children = children;
}

function formatMove(child, sumVisits, fallbackQ) {
  const move = child.move;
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

function findImmediateMate(game) {
  const moves = game.moves({ verbose: true });
  for (let i = 0; i < moves.length; i++) {
    game.move(moves[i]);
    const mated = game.isCheckmate();
    game.undo();
    if (mated) return moves[i];
  }
  return null;
}

/**
 * PUCT search matching Pawnstar's benchmarked AlphaZero-style search
 * (c_puct=1.5, fpu_reduction=0.10, side-to-move win prob in [0, 1], draw=0.5).
 *
 * @param {import('chess.js').Chess} game - Non-terminal chess.js instance (restored before returning).
 * @param {(tokens: number[]) => Promise<{policy: ArrayLike<number>, value: number}>} evaluate
 * @param {string[]} vocabulary
 * @param {object} [options]
 */
export async function puctSearch(game, evaluate, vocabulary, options = {}) {
  const simulations = options.simulations ?? DEFAULT_SIMULATIONS;
  const cPuct = options.cPuct ?? DEFAULT_CPUCT;
  const fpuReduction = options.fpuReduction ?? DEFAULT_FPU_REDUCTION;
  const topK = options.topK ?? 3;
  const rootFen = options.rootFen || game.fen({ forceEnpassantSquare: true });

  if (simulations < 1 || cPuct <= 0) {
    throw new Error('Invalid PUCT search parameters');
  }

  const vocabMap = getVocabMap(vocabulary);

  // Instant mate-in-1 safeguard: never miss a forced mate even if raw policy prior is low.
  const mateMove = findImmediateMate(game);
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
    };
  }

  const root = makeNode(1.0);
  const rootPred = await evaluate(encodeFen(rootFen));
  let nodesEvaluated = 1;
  const rawRootWinProb = sigmoid(rootPred.value);
  expandNode(root, game, rootPred.policy, vocabMap);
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
    };
  }

  // Fast path: only 1 legal move — no need to burn 32 simulations.
  if (root.children.length === 1) {
    const only = root.children[0];
    only.visits = simulations;
    only.total = simulations * (1.0 - rawRootWinProb);
    const entry = formatMove(only, simulations, rawRootWinProb);
    return {
      bestMove: entry,
      topMoves: [entry],
      rootWinProb: rawRootWinProb,
      rawRootWinProb,
      simulations,
      totalVisits: simulations,
      nodesEvaluated,
    };
  }

  for (let sim = 0; sim < simulations; sim++) {
    let node = root;
    const path = [root];
    let pushed = 0;
    try {
      while (node.children && node.children.length > 0) {
        const child = selectChild(node, cPuct, fpuReduction);
        game.move(child.move);
        pushed += 1;
        node = child;
        path.push(node);
      }

      let term = node.term;
      if (term === UNSET) {
        term = terminalValue(game);
        node.term = term;
      }

      if (term !== null) {
        backup(path, term);
      } else {
        const fen = game.fen({ forceEnpassantSquare: true });
        const pred = await evaluate(encodeFen(fen));
        nodesEvaluated += 1;
        expandNode(node, game, pred.policy, vocabMap);
        backup(path, sigmoid(pred.value));
      }
    } finally {
      while (pushed > 0) {
        game.undo();
        pushed -= 1;
      }
    }
  }

  const rootWinProb = root.visits > 0 ? root.total / root.visits : rawRootWinProb;
  const fallbackQ = Math.max(0.0, rootWinProb - (fpuReduction ?? 0));
  let sumVisits = 0;
  for (let i = 0; i < root.children.length; i++) {
    sumVisits += root.children[i].visits;
  }

  const ranked = root.children.slice().sort((a, b) => {
    if (b.visits !== a.visits) return b.visits - a.visits;
    const qa = a.visits > 0 ? 1.0 - a.total / a.visits : fallbackQ;
    const qb = b.visits > 0 ? 1.0 - b.total / b.visits : fallbackQ;
    if (Math.abs(qb - qa) > 1e-9) return qb - qa;
    return b.prior - a.prior;
  });

  const k = Math.max(1, Math.min(ranked.length, topK));
  const topMoves = ranked.slice(0, k).map((c) => formatMove(c, sumVisits, fallbackQ));

  return {
    bestMove: topMoves[0] || null,
    topMoves,
    rootWinProb,
    rawRootWinProb,
    simulations,
    totalVisits: sumVisits,
    nodesEvaluated,
  };
}
