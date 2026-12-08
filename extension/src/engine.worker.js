import * as ort from 'onnxruntime-web/webgpu';
import { Chess } from 'chess.js';
import vocabulary from '../../web/src/moves.json';
import {
  puctSearch,
  DEFAULT_SIMULATIONS,
  DEFAULT_CPUCT,
  DEFAULT_FPU_REDUCTION,
} from '../../web/src/puct.js';
import {
  discoverLatestModelUrl,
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

let session = null;
let backend = null;
let loadedModelUrl = null;
let wasmLoaded = false;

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
          graphOptimizationLevel: 'basic',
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
      graphOptimizationLevel: 'basic',
      logSeverityLevel: 3,
    });
    return { session: s, backend: 'WASM' };
  } catch (wasmErr) {
    throw webgpuErr || wasmErr;
  }
}

async function loadEngine(id, explicitModelUrl) {
  postProgress(id, 'discover', 0, 1);
  const modelUrl = explicitModelUrl || (await discoverLatestModelUrl());
  const modelName = extractModelName(modelUrl);

  let wasmMs = 0;
  let wasmCached = wasmLoaded;
  if (!wasmLoaded) {
    const wasmResult = await fetchOrtWasm(({ loaded, total, cached }) => {
      postProgress(id, 'wasm', loaded, total, { cached, modelName });
    });
    ort.env.wasm.wasmBinary = wasmResult.bytes.buffer;
    wasmLoaded = true;
    wasmMs = wasmResult.durationMs;
    wasmCached = wasmResult.cached;
  }

  const modelResult = await fetchModel(modelUrl, ({ loaded, total, cached }) => {
    postProgress(id, 'model', loaded, total, { cached, modelName });
  });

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

async function runTokens(tokens) {
  const input = new ort.Tensor('int64', BigInt64Array.from(tokens, BigInt), [1, 69]);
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
        graphOptimizationLevel: 'basic',
        logSeverityLevel: 3,
      });
      backend = 'WASM';
      outputs = await session.run({ tokens: input });
    }
    return {
      policy: Float32Array.from(outputs.policy.data),
      value: Number(outputs.value.data[0]),
    };
  } finally {
    input.dispose();
    if (outputs) {
      for (const tensor of Object.values(outputs)) {
        tensor.dispose();
      }
    }
  }
}

async function analyzePosition(rawFen, topK = 3, simulations = DEFAULT_SIMULATIONS) {
  if (!session) throw new Error('Engine not loaded');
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

  const searchResult = await puctSearch(game, runTokens, vocabulary, {
    simulations,
    cPuct: DEFAULT_CPUCT,
    fpuReduction: DEFAULT_FPU_REDUCTION,
    rootFen: literalFen,
    topK: Math.max(1, Math.min(5, topK)),
  });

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
    backend,
    inferenceMs: Math.round(performance.now() - started),
  };
}

self.onmessage = async ({ data }) => {
  const { id, type } = data;
  try {
    if (type === 'load') {
      const info = await loadEngine(id, data.modelUrl);
      self.postMessage({ id, ready: true, ...info });
    } else if (type === 'analyze') {
      const result = await analyzePosition(data.fen, data.topK);
      self.postMessage({ id, result });
    } else if (type === 'clearCache') {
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
  } catch (err) {
    self.postMessage({ id, error: err?.message || String(err) });
  }
};
