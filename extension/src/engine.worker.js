import * as ort from 'onnxruntime-web/webgpu';
import { Chess } from 'chess.js';
import vocabulary from '../../web/src/moves.json';
import { encodeGameInto, canonicalUci } from '../../web/src/encoding.js';
import {
  puctSearch,
  tokensToCacheKey,
  DEFAULT_SIMULATIONS,
  DEFAULT_CPUCT,
  DEFAULT_FPU_REDUCTION,
} from '../../web/src/puct.js';
import {
  discoverLatestModelUrl,
  getCachedModelUrl,
  setCachedModelUrl,
  extractModelName,
  fetchModel,
  fetchOrtWasm,
  clearResourceCache,
} from './resources.js';

// Extension offscreen pages are not cross-origin isolated, so use single-threaded SIMD WASM.
// Keep ort.env.wasm.wasmPaths UNSET so ort.webgpu.bundle.min.mjs uses its bundled JS loader
// (required by Chrome MV3 CSP) while loading the 28.7 MB .wasm binary from chess.kjt.lol via wasmBinary.
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;
ort.env.logLevel = 'error';

const MAX_EVAL_CACHE = 2048;
const BIGINT_LUT = Array.from({ length: 32 }, (_, i) => BigInt(i));
const vocabMap = new Map(vocabulary.map((m, i) => [m, i]));

let session = null;
let backend = null;
let loadedModelUrl = null;
let wasmLoaded = false;

const evalCache = new Map();
let tokenBuf = new BigInt64Array(69 * 8);
let latestAnalyzeSeq = 0;
let analyzeChain = Promise.resolve();

function postProgress(id, phase, loaded, total, extra = {}) {
  self.postMessage({
    id,
    progress: true,
    phase,
    loaded,
    total,
    ...extra,
  });
}

async function createSession(modelBytes) {
  let webgpuErr = null;
  if (typeof navigator !== 'undefined' && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        const s = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ['webgpu', 'wasm'],
          graphOptimizationLevel: 'all',
          logSeverityLevel: 3,
        });
        return { session: s, backend: 'WebGPU + WASM' };
      }
    } catch (err) {
      webgpuErr = err;
      // If WASM runtime initialization itself failed, retrying with ['wasm'] will only hide the real error.
      if (/initWasm|initializeWebAssembly|wasm/i.test(err?.message || '')) {
        throw err;
      }
    }
  }

  try {
    const s = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
      logSeverityLevel: 3,
    });
    return { session: s, backend: 'WASM' };
  } catch (wasmErr) {
    throw webgpuErr || wasmErr;
  }
}

async function loadEngine(id, explicitModelUrl, force = false) {
  evalCache.clear();
  postProgress(id, 'discover', 0, 1);

  let modelUrl = explicitModelUrl || null;
  let usedCachedDiscovery = false;
  if (!modelUrl && !force) {
    modelUrl = await getCachedModelUrl();
    usedCachedDiscovery = Boolean(modelUrl);
  }

  let wasmResult = null;
  let modelResult = null;

  if (modelUrl) {
    const modelName = extractModelName(modelUrl);
    // Load WASM + model concurrently so Cache API reads / network streams overlap.
    const wasmPromise = wasmLoaded
      ? Promise.resolve(null)
      : fetchOrtWasm(({ loaded, total, cached }) => {
          postProgress(id, 'wasm', loaded, total, { cached, modelName });
        });
    const modelPromise = fetchModel(modelUrl, ({ loaded, total, cached }) => {
      postProgress(id, 'model', loaded, total, { cached, modelName });
    });
    [wasmResult, modelResult] = await Promise.all([wasmPromise, modelPromise]);
  } else {
    // Overlap model URL discovery (2 HTTP RTTs) with ORT WASM fetch/cache read.
    const [discoveredUrl, fetchedWasm] = await Promise.all([
      discoverLatestModelUrl(),
      wasmLoaded
        ? Promise.resolve(null)
        : fetchOrtWasm(({ loaded, total, cached }) => {
            postProgress(id, 'wasm', loaded, total, { cached });
          }),
    ]);
    modelUrl = discoveredUrl;
    wasmResult = fetchedWasm;
    const modelName = extractModelName(modelUrl);
    modelResult = await fetchModel(modelUrl, ({ loaded, total, cached }) => {
      postProgress(id, 'model', loaded, total, { cached, modelName });
    });
  }

  const modelName = extractModelName(modelUrl);
  let wasmMs = 0;
  let wasmCached = wasmLoaded;
  if (wasmResult) {
    ort.env.wasm.wasmBinary = wasmResult.bytes.buffer;
    wasmLoaded = true;
    wasmMs = wasmResult.durationMs;
    wasmCached = wasmResult.cached;
  }

  setCachedModelUrl(modelUrl).catch(() => {});

  // If startup fast-pathed from cached discovery, refresh latest model metadata in background for next launch.
  if (usedCachedDiscovery) {
    discoverLatestModelUrl().catch(() => {});
  }

  postProgress(id, 'initializing', modelResult.bytes.byteLength, modelResult.bytes.byteLength, {
    cached: modelResult.cached,
    modelName,
  });

  const initStarted = performance.now();
  if (session) {
    await session.release();
    session = null;
  }

  let bytes = modelResult.bytes;
  const created = await createSession(bytes);
  session = created.session;
  backend = created.backend;
  loadedModelUrl = modelUrl;
  bytes = null;

  return {
    backend,
    modelUrl,
    modelName,
    timings: {
      wasmMs,
      wasmCached,
      modelMs: modelResult.durationMs,
      modelCached: modelResult.cached,
      sessionMs: Math.round(performance.now() - initStarted),
    },
  };
}

function parseChessPosition(rawFen) {
  try {
    return { game: new Chess(rawFen), literalFen: rawFen };
  } catch {
    // Some board snapshots may contain an invalid ep target; retry with '-'.
    const parts = String(rawFen).trim().split(/\s+/);
    if (parts.length >= 4) {
      parts[3] = '-';
      const sanitized = parts.slice(0, 6).join(' ');
      return { game: new Chess(sanitized), literalFen: sanitized };
    }
    throw new Error(`Invalid FEN: ${rawFen}`);
  }
}

function packTokenRows(rows) {
  const bs = rows.length;
  const needed = bs * 69;
  if (tokenBuf.length < needed) {
    tokenBuf = new BigInt64Array(needed);
  }
  const view = tokenBuf.subarray(0, needed);
  for (let b = 0; b < bs; b++) {
    const row = rows[b];
    const base = b * 69;
    for (let j = 0; j < 69; j++) {
      const v = row[j];
      view[base + j] = v < 32 ? BIGINT_LUT[v] : BigInt(v);
    }
  }
  return view;
}

async function runTokensBatch(rows) {
  const bs = rows.length;
  const input = new ort.Tensor('int64', packTokenRows(rows), [bs, 69]);
  let outputs = null;
  try {
    try {
      outputs = await session.run({ tokens: input });
    } catch (err) {
      if (backend === 'WASM') throw err;
      // Fall back to pure WASM if a WebGPU operator fails at runtime.
      await session.release();
      const { bytes } = await fetchModel(loadedModelUrl);
      session = await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
        logSeverityLevel: 3,
      });
      backend = 'WASM';
      outputs = await session.run({ tokens: input });
    }
    const polData = outputs.policy.data;
    const valData = outputs.value.data;
    const stride = polData.length / bs;
    const results = new Array(bs);
    for (let b = 0; b < bs; b++) {
      results[b] = {
        policy: polData.slice(b * stride, (b + 1) * stride),
        value: Number(valData[b]),
      };
    }
    return results;
  } finally {
    input.dispose();
    if (outputs) {
      for (const tensor of Object.values(outputs)) {
        tensor.dispose();
      }
    }
  }
}

async function runTokens(tokens) {
  return (await runTokensBatch([tokens]))[0];
}

function storeEvalCache(key, pred) {
  evalCache.set(key, pred);
  if (evalCache.size > MAX_EVAL_CACHE) {
    const oldest = evalCache.keys().next().value;
    evalCache.delete(oldest);
  }
}

/**
 * Idle speculative pre-warming: while the human/opponent is thinking after we emit the
 * current best move, pre-evaluate the predicted next board state + top opponent replies
 * into `evalCache`. Aborts immediately if a new board position arrives.
 */
async function prewarmNextPly(fen, bestMove, seq) {
  if (!session || !bestMove || seq !== latestAnalyzeSeq) return;
  try {
    const nextGame = new Chess(fen);
    nextGame.move({
      from: bestMove.from,
      to: bestMove.to,
      promotion: bestMove.promotion || undefined,
    });
    if (nextGame.isGameOver() || seq !== latestAnalyzeSeq) return;

    const rootToks = encodeGameInto(nextGame, new Uint8Array(69), 0);
    const rootKey = tokensToCacheKey(rootToks);
    let rootPred = evalCache.get(rootKey);
    if (!rootPred) {
      rootPred = await runTokens(rootToks);
      if (seq !== latestAnalyzeSeq) return;
      storeEvalCache(rootKey, rootPred);
    }

    // Score legal opponent replies using rootPred.policy and prewarm top 3 uncached replies in 1 batch
    const oppMoves = nextGame.moves({ verbose: true });
    if (oppMoves.length === 0 || seq !== latestAnalyzeSeq) return;
    const oppBlack = nextGame.turn() === 'b';
    const scored = [];
    for (let i = 0; i < oppMoves.length; i++) {
      const id = vocabMap.get(canonicalUci(oppMoves[i], oppBlack));
      if (id !== undefined) {
        scored.push({ move: oppMoves[i], logit: rootPred.policy[id] });
      }
    }
    scored.sort((a, b) => b.logit - a.logit);

    const pendingRows = [];
    const pendingKeys = [];
    const limit = Math.min(3, scored.length);
    for (let i = 0; i < limit; i++) {
      nextGame.move(scored[i].move);
      if (!nextGame.isGameOver()) {
        const toks = encodeGameInto(nextGame, new Uint8Array(69), 0);
        const key = tokensToCacheKey(toks);
        if (!evalCache.has(key) && !pendingKeys.includes(key)) {
          pendingRows.push(toks);
          pendingKeys.push(key);
        }
      }
      nextGame.undo();
    }

    if (pendingRows.length > 0 && seq === latestAnalyzeSeq) {
      const preds = await runTokensBatch(pendingRows);
      for (let i = 0; i < pendingKeys.length; i++) {
        storeEvalCache(pendingKeys[i], preds[i]);
      }
    }
  } catch {
    // Speculative prewarm errors are non-fatal and silently ignored.
  }
}

async function analyzePosition(rawFen, topK = 1, simulations = DEFAULT_SIMULATIONS, seq = 0) {
  if (!session) throw new Error('Engine not loaded');
  if (seq && seq !== latestAnalyzeSeq) {
    return { aborted: true };
  }
  const started = performance.now();
  const { game, literalFen } = parseChessPosition(rawFen);

  if (game.isGameOver()) {
    let reason = 'Game over';
    if (game.isCheckmate()) reason = 'Checkmate';
    else if (game.isStalemate()) reason = 'Stalemate';
    else if (game.isInsufficientMaterial()) reason = 'Insufficient material';
    else if (game.isThreefoldRepetition()) reason = 'Repetition';
    else if (game.isDraw()) reason = 'Draw';
    return {
      fen: literalFen,
      turn: game.turn(),
      gameOver: true,
      reason,
      bestMove: null,
      topMoves: [],
      whiteWinProb: game.isCheckmate() ? (game.turn() === 'w' ? 0 : 1) : 0.5,
      sideWinProb: game.isCheckmate() ? 0 : 0.5,
      simulations,
      backend,
      inferenceMs: 0,
    };
  }

  const requestedTopK = Math.max(1, Math.min(5, Number(topK) || 1));
  const leafBatch = backend === 'WebGPU + WASM' ? 8 : 6;
  const searchResult = await puctSearch(game, runTokens, vocabulary, {
    simulations,
    cPuct: DEFAULT_CPUCT,
    fpuReduction: DEFAULT_FPU_REDUCTION,
    rootFen: literalFen,
    topK: Math.max(3, requestedTopK),
    earlyStop: requestedTopK <= 1,
    evaluateBatch: runTokensBatch,
    leafBatch,
    evalCache,
    maxCacheEntries: MAX_EVAL_CACHE,
    shouldAbort: seq ? () => seq !== latestAnalyzeSeq : null,
  });

  if (searchResult.aborted) {
    return { aborted: true };
  }

  const topMoves = searchResult.topMoves.map(({ move: _move, ...rest }) => rest);
  const sideWinProb = searchResult.rootWinProb;
  const whiteWinProb = game.turn() === 'w' ? sideWinProb : 1 - sideWinProb;

  return {
    fen: literalFen,
    turn: game.turn(),
    gameOver: false,
    bestMove: topMoves[0] || null,
    topMoves,
    whiteWinProb,
    sideWinProb,
    simulations: searchResult.simulations,
    nodesEvaluated: searchResult.nodesEvaluated,
    cacheHits: searchResult.cacheHits,
    backend,
    inferenceMs: Math.round(performance.now() - started),
  };
}

self.onmessage = ({ data }) => {
  const { id, type } = data;
  if (type === 'analyze') {
    const seq = ++latestAnalyzeSeq;
    // Serialize ORT session.run() calls while immediately preempting superseded searches.
    analyzeChain = analyzeChain
      .then(async () => {
        if (seq !== latestAnalyzeSeq) {
          self.postMessage({ id, aborted: true });
          return;
        }
        const result = await analyzePosition(data.fen, data.topK, data.simulations || DEFAULT_SIMULATIONS, seq);
        if (result?.aborted) {
          self.postMessage({ id, aborted: true });
        } else {
          self.postMessage({ id, result });
          // Pre-warm opponent reply states into evalCache while idle (zero impact on current move latency).
          if (seq === latestAnalyzeSeq && !result.gameOver && result.bestMove && data.prewarm !== false) {
            await prewarmNextPly(result.fen, result.bestMove, seq);
          }
        }
      })
      .catch((err) => {
        self.postMessage({ id, error: err?.message || String(err) });
      });
    return;
  }

  // Serialize load / clearCache after any in-flight ORT run finishes cleanly.
  latestAnalyzeSeq += 1;
  analyzeChain = analyzeChain
    .then(async () => {
      if (type === 'load') {
        const info = await loadEngine(id, data.modelUrl, !!data.force);
        self.postMessage({ id, ready: true, ...info });
      } else if (type === 'clearCache') {
        evalCache.clear();
        if (session) {
          await session.release();
          session = null;
        }
        backend = null;
        loadedModelUrl = null;
        wasmLoaded = false;
        await clearResourceCache();
        self.postMessage({ id, cleared: true });
      } else {
        throw new Error(`Unknown worker message type: ${type}`);
      }
    })
    .catch((err) => {
      self.postMessage({ id, error: err?.message || String(err) });
    });
};
