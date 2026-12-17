import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { Chess } from 'chess.js';
import {
  puctSearch,
  terminalValue,
  DEFAULT_SIMULATIONS,
} from '../src/puct.js';

const vocabulary = JSON.parse(
  fs.readFileSync(new URL('../src/moves.json', import.meta.url), 'utf8')
);
const vocabIds = new Map(vocabulary.map((m, i) => [m, i]));

function uniformEvaluator(valueLogit = 0.0) {
  const zeros = new Float32Array(vocabulary.length);
  return async () => ({ policy: zeros, value: valueLogit });
}

test('terminalValue handles checkmate, stalemate, and repetition', () => {
  const mated = new Chess();
  for (const m of ['f3', 'e5', 'g4', 'Qh4']) mated.move(m);
  assert.equal(terminalValue(mated), 0.0);

  const stalemate = new Chess('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1');
  assert.equal(terminalValue(stalemate), 0.5);

  const rep = new Chess();
  for (const m of ['Nf3', 'Nf6', 'Ng1', 'Ng8', 'Nf3', 'Nf6', 'Ng1', 'Ng8']) rep.move(m);
  assert.equal(terminalValue(rep), 0.5);

  assert.equal(terminalValue(new Chess()), null);
});

test('puctSearch finds immediate mate-in-1 and restores board', async () => {
  const game = new Chess('7k/8/5KQ1/8/8/8/8/8 w - - 0 1');
  const before = game.fen();
  const res = await puctSearch(game, uniformEvaluator(0.0), vocabulary, {
    simulations: DEFAULT_SIMULATIONS,
  });
  assert.equal(game.fen(), before);
  assert.ok(res.bestMove);
  const check = new Chess(before);
  check.move({ from: res.bestMove.from, to: res.bestMove.to, promotion: res.bestMove.promotion || undefined });
  assert.equal(check.isCheckmate(), true);
  assert.equal(res.rootWinProb, 1.0);
});

test('puctSearch runs 32 simulations, preserves board, and respects policy + value', async () => {
  const game = new Chess();
  const before = game.fen();
  const preferredId = vocabIds.get('e2e4');
  let evals = 0;
  const evaluator = async () => {
    evals += 1;
    const logits = new Float32Array(vocabulary.length);
    logits[preferredId] = 6.0;
    return { policy: logits, value: 0.4 };
  };

  const res = await puctSearch(game, evaluator, vocabulary, {
    simulations: 32,
    topK: 3,
  });
  assert.equal(game.fen(), before);
  assert.equal(res.simulations, 32);
  assert.equal(res.totalVisits, 32);
  assert.equal(evals, 33);
  assert.equal(res.bestMove.uci, 'e2e4');
  assert.equal(res.topMoves.length, 3);
  assert.ok(res.bestMove.prob > 0.5);
});

test('puctSearch avoids threefold repetition when winning', async () => {
  const game = new Chess();
  // Build up two repetitions; from here Nf3 followed by Nf6/Ng1/Ng8 or immediate Ng1 repeats.
  for (const m of ['Nf3', 'Nf6', 'Ng1', 'Ng8', 'Nf3', 'Nf6']) game.move(m);
  // White has Ng1 -> Nf6->Ng8 would repeat, let's test immediate 3rd repetition on Ng1 -> Ng8:
  game.move('Ng1');
  // Now it's Black's move: Ng8 immediately triggers threefold repetition (value 0.5).
  // Suppose Black is strongly winning (+3.0 for Black, -3.0 for White), even though prior strongly favors Ng8!
  const before = game.fen();
  const ng8Canonical = vocabIds.get('f3g1'); // mirrored g8<-f6 is f3->g1
  const evaluator = async () => {
    const logits = new Float32Array(vocabulary.length);
    logits[ng8Canonical] = 3.0;
    return { policy: logits, value: game.turn() === 'b' ? 3.0 : -3.0 };
  };

  const res = await puctSearch(game, evaluator, vocabulary, {
    simulations: 32,
    topK: 3,
  });
  assert.equal(game.fen(), before);
  assert.notEqual(res.bestMove.uci, 'f6g8');
  assert.ok(res.rootWinProb > 0.7);
});

test('puctSearch supports virtual-loss leaf batching, evalCache reuse, and cooperative abort', async () => {
  const game = new Chess();
  const before = game.fen();
  const preferredId = vocabIds.get('e2e4');
  let singleCalls = 0;
  let batchCalls = 0;
  const makePred = () => {
    const logits = new Float32Array(vocabulary.length);
    logits[preferredId] = 6.0;
    return { policy: logits, value: 0.4 };
  };
  const evalSingle = async () => {
    singleCalls += 1;
    return makePred();
  };
  const evalBatch = async (rows) => {
    batchCalls += 1;
    return rows.map(() => makePred());
  };

  // 1) leafBatch=1 with cache matches uncached search bit-for-bit and hits 100% cache on repeat
  const cache1 = new Map();
  let calls1 = 0;
  const evalCounted = async () => {
    calls1 += 1;
    return makePred();
  };
  const first1 = await puctSearch(game, evalCounted, vocabulary, {
    simulations: 32,
    leafBatch: 1,
    evalCache: cache1,
    topK: 3,
  });
  const callsAfterFirst = calls1;
  const second1 = await puctSearch(game, evalCounted, vocabulary, {
    simulations: 32,
    leafBatch: 1,
    evalCache: cache1,
    topK: 3,
  });
  assert.equal(calls1, callsAfterFirst);
  assert.equal(second1.nodesEvaluated, 0);
  assert.equal(second1.bestMove.uci, first1.bestMove.uci);
  assert.equal(second1.rootWinProb, first1.rootWinProb);

  // 2) Virtual-loss batched search with cache reuses cached leaves cleanly
  const cache4 = new Map();
  const batched = await puctSearch(game, evalSingle, vocabulary, {
    simulations: 32,
    leafBatch: 4,
    evaluateBatch: evalBatch,
    evalCache: cache4,
    topK: 3,
  });
  assert.equal(game.fen(), before);
  assert.equal(batched.bestMove.uci, 'e2e4');
  assert.equal(batched.totalVisits, 32);
  assert.ok(batchCalls >= 1 && batchCalls <= 9);
  assert.ok(cache4.size > 0);

  const cachedBatched = await puctSearch(game, evalSingle, vocabulary, {
    simulations: 32,
    leafBatch: 4,
    evaluateBatch: evalBatch,
    evalCache: cache4,
    topK: 3,
  });
  assert.equal(cachedBatched.bestMove.uci, 'e2e4');
  assert.ok(cachedBatched.cacheHits >= 20);
  assert.ok(cachedBatched.nodesEvaluated < batched.nodesEvaluated);

  // 3) Cooperative abort returns aborted: true and preserves board
  let ticks = 0;
  const aborted = await puctSearch(game, evalSingle, vocabulary, {
    simulations: 32,
    shouldAbort: () => ++ticks > 2,
  });
  assert.equal(aborted.aborted, true);
  assert.equal(game.fen(), before);
});

test('puctSearch earlyStop clinches exact inevitable winner with fewer evaluations', async () => {
  const game = new Chess();
  const preferredId = vocabIds.get('e2e4');
  const makePred = () => {
    const logits = new Float32Array(vocabulary.length);
    logits[preferredId] = 6.0;
    return { policy: logits, value: 0.4 };
  };
  let fullEvals = 0;
  let earlyEvals = 0;
  const fullRes = await puctSearch(
    game,
    async () => {
      fullEvals += 1;
      return makePred();
    },
    vocabulary,
    {
      simulations: 32,
      leafBatch: 6,
      evaluateBatch: async (rows) => {
        fullEvals += rows.length;
        return rows.map(() => makePred());
      },
      earlyStop: false,
    }
  );
  const earlyRes = await puctSearch(
    game,
    async () => {
      earlyEvals += 1;
      return makePred();
    },
    vocabulary,
    {
      simulations: 32,
      leafBatch: 6,
      evaluateBatch: async (rows) => {
        earlyEvals += rows.length;
        return rows.map(() => makePred());
      },
      earlyStop: true,
    }
  );
  assert.equal(earlyRes.bestMove.uci, fullRes.bestMove.uci);
  assert.equal(earlyRes.bestMove.san, 'e4');
  assert.ok(earlyEvals < fullEvals, `expected earlyEvals (${earlyEvals}) < fullEvals (${fullEvals})`);
});

test('terminalValue insufficient-material fast path matches chess.js across edge cases', () => {
  const cases = [
    ['8/8/8/4k3/8/8/8/4K3 w - - 0 1', 0.5],          // K vs K
    ['8/8/8/4k3/8/8/2B5/4K3 w - - 0 1', 0.5],        // KB vs K
    ['8/8/8/4k3/8/8/2N5/4K3 w - - 0 1', 0.5],        // KN vs K
    ['8/8/8/4k3/2b5/8/2B5/4K3 w - - 0 1', 0.5],      // KB vs KB same color (c4 + c2, both light)
    ['8/8/8/4k3/3b4/8/2B5/4K3 w - - 0 1', null],     // KB vs KB opposite color (d4 dark + c2 light)
    ['8/8/8/4k3/8/2N5/2B5/4K3 w - - 0 1', null],     // KBN vs K (non-draw)
    ['8/8/8/4k3/8/8/2P5/4K3 w - - 0 1', null],       // KP vs K (non-draw)
  ];
  for (const [fen, expected] of cases) {
    const g = new Chess(fen);
    const refExpected = g.isGameOver() ? (g.isCheckmate() ? 0.0 : 0.5) : null;
    assert.equal(refExpected, expected, fen);
    assert.equal(terminalValue(g), expected, fen);
    assert.equal(terminalValue(g, g._moves()), expected, `${fen} (precomputed)`);
  }
});
