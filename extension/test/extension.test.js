import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Chess } from 'chess.js';

import {
  gridToPlacement,
  placementToGrid,
  parsePiecesToGrid,
  inferCastlingRights,
  inferTransitionFromGrids,
  buildFenFromDomSnapshot,
  squareToCenter,
  computeArrowGeometry,
  computeAutoMoveDelay,
  isValidPlacement,
  isBoardDragging,
  normalizeFenCacheKey,
} from '../src/board-parser.js';
import {
  ORT_WASM_URL,
  discoverLatestModelUrl,
  extractModelName,
} from '../src/resources.js';
import { encodeFen, legalPolicy } from '../../web/src/encoding.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const vocabulary = JSON.parse(
  await readFile(path.join(__dirname, '../../web/src/moves.json'), 'utf8')
);

test('parsePiecesToGrid reconstructs starting position placement', () => {
  const startPieces = [
    // White back rank
    { pieceCode: 'wr', file: 1, rank: 1 },
    { pieceCode: 'wn', file: 2, rank: 1 },
    { pieceCode: 'wb', file: 3, rank: 1 },
    { pieceCode: 'wq', file: 4, rank: 1 },
    { pieceCode: 'wk', file: 5, rank: 1 },
    { pieceCode: 'wb', file: 6, rank: 1 },
    { pieceCode: 'wn', file: 7, rank: 1 },
    { pieceCode: 'wr', file: 8, rank: 1 },
    // Black back rank
    { pieceCode: 'br', file: 1, rank: 8 },
    { pieceCode: 'bn', file: 2, rank: 8 },
    { pieceCode: 'bb', file: 3, rank: 8 },
    { pieceCode: 'bq', file: 4, rank: 8 },
    { pieceCode: 'bk', file: 5, rank: 8 },
    { pieceCode: 'bb', file: 6, rank: 8 },
    { pieceCode: 'bn', file: 7, rank: 8 },
    { pieceCode: 'br', file: 8, rank: 8 },
  ];
  for (let f = 1; f <= 8; f++) {
    startPieces.push({ pieceCode: 'wp', file: f, rank: 2 });
    startPieces.push({ pieceCode: 'bp', file: f, rank: 7 });
  }

  const grid = parsePiecesToGrid(startPieces);
  assert.equal(
    gridToPlacement(grid),
    'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR'
  );
});

test('inferTransitionFromGrids detects double pawn push and en passant square', () => {
  const start = placementToGrid('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR');
  const afterE4 = placementToGrid('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR');
  const transition = inferTransitionFromGrids(start, afterE4);
  assert.deepEqual(transition, {
    movedColor: 'w',
    nextTurn: 'b',
    epSquare: 'e3',
  });

  const afterC5 = placementToGrid('rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR');
  const transition2 = inferTransitionFromGrids(afterE4, afterC5);
  assert.deepEqual(transition2, {
    movedColor: 'b',
    nextTurn: 'w',
    epSquare: 'c6',
  });
});

test('buildFenFromDomSnapshot tracks turn, en passant, and castling rights across moves', () => {
  const startGrid = placementToGrid('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR');
  const state0 = buildFenFromDomSnapshot({
    grid: startGrid,
    placement: gridToPlacement(startGrid),
    highlights: [],
  });
  assert.equal(state0.fen, 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1');

  const e4Grid = placementToGrid('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR');
  const state1 = buildFenFromDomSnapshot(
    {
      grid: e4Grid,
      placement: gridToPlacement(e4Grid),
      highlights: [
        { file: 5, rank: 2 },
        { file: 5, rank: 4 },
      ],
    },
    state0
  );
  assert.equal(state1.fen, 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1');

  // Verify Pawnstar encoder and chess.js legalPolicy accept the tracked FEN cleanly
  const tokens = encodeFen(state1.fen);
  assert.equal(tokens.length, 69);
  const game = new Chess(state1.fen);
  const legal = legalPolicy(game, vocabulary);
  assert.equal(legal.length, 20);
});

test('inferCastlingRights strips rights when king or rook leaves home square', () => {
  const noQueenRook = placementToGrid('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR');
  assert.equal(inferCastlingRights(noQueenRook, 'KQkq'), 'Kkq');

  const movedWhiteKing = placementToGrid('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQ1KNR');
  assert.equal(inferCastlingRights(movedWhiteKing, 'KQkq'), 'kq');
});

test('squareToCenter and computeArrowGeometry respect board flip orientation', () => {
  assert.deepEqual(squareToCenter('a1', false), { x: 50, y: 750, col: 0, row: 7 });
  assert.deepEqual(squareToCenter('a1', true), { x: 750, y: 50, col: 7, row: 0 });
  assert.deepEqual(squareToCenter('e2', false), { x: 450, y: 650, col: 4, row: 6 });
  assert.deepEqual(squareToCenter('e4', false), { x: 450, y: 450, col: 4, row: 4 });

  const geom = computeArrowGeometry('e2', 'e4', false);
  assert.ok(geom);
  assert.equal(geom.polygonPoints.split(' ').length, 7);
});

test('parsePiecesToGrid and isValidPlacement reject transient snapshots missing a king', () => {
  const missingBlackKing = [
    { pieceCode: 'wk', file: 5, rank: 1 },
    { pieceCode: 'wp', file: 5, rank: 4 },
    { pieceCode: 'bq', file: 4, rank: 8 },
  ];
  assert.equal(parsePiecesToGrid(missingBlackKing), null);

  const missingWhiteKing = [
    { pieceCode: 'bk', file: 5, rank: 8 },
    { pieceCode: 'wp', file: 5, rank: 4 },
  ];
  assert.equal(parsePiecesToGrid(missingWhiteKing), null);

  const bothKings = [
    { pieceCode: 'wk', file: 5, rank: 1 },
    { pieceCode: 'bk', file: 5, rank: 8 },
  ];
  assert.ok(parsePiecesToGrid(bothKings));

  assert.equal(isValidPlacement('rnbq1bnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR'), false);
  assert.equal(isValidPlacement('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQ1BNR'), false);
  assert.equal(isValidPlacement('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR'), true);
  assert.equal(isValidPlacement('rnbqkbnr/pppppppp/9/8/8/8/PPPPPPPP/RNBQKBNR'), false);
  assert.equal(isValidPlacement('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBXR'), false);
});

test('normalizeFenCacheKey strips move counters below 50-move threshold and preserves >=68', () => {
  assert.equal(
    normalizeFenCacheKey('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1'),
    'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3'
  );
  assert.equal(
    normalizeFenCacheKey('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 12 24'),
    'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3'
  );
  assert.equal(
    normalizeFenCacheKey('8/8/4k3/8/8/4K3/8/R7 w - - 70 60'),
    '8/8/4k3/8/8/4K3/8/R7 w - - 70'
  );
  assert.equal(isBoardDragging({ querySelector: (sel) => (sel === '.piece.dragging' ? {} : null) }), true);
  assert.equal(isBoardDragging({ querySelector: () => null }), false);
});

test('computeAutoMoveDelay applies delay ± randomizer and clamps to 0 ms', () => {
  assert.equal(computeAutoMoveDelay(400, 0, () => 0.25), 400);
  assert.equal(computeAutoMoveDelay(0, 0, () => 0.5), 0);
  // Extremes: random=0 -> delay - randomizer, random=1 -> delay + randomizer
  assert.equal(computeAutoMoveDelay(400, 150, () => 0), 250);
  assert.equal(computeAutoMoveDelay(400, 150, () => 0.5), 400);
  assert.equal(computeAutoMoveDelay(400, 150, () => 1), 550);
  // Clamps down to 0 ms when randomizer exceeds delay
  assert.equal(computeAutoMoveDelay(100, 300, () => 0), 0);
  assert.equal(computeAutoMoveDelay(100, 300, () => 1), 400);
  assert.equal(computeAutoMoveDelay(-50, 100, () => 0), 0);
});

test('chess.kjt.lol live model discovery and ORT WASM version match', async () => {
  const modelUrl = await discoverLatestModelUrl();
  assert.ok(modelUrl.startsWith('https://chess.kjt.lol/models/pawnstar-'));
  assert.ok(modelUrl.endsWith('.onnx'));
  assert.ok(extractModelName(modelUrl).endsWith('.onnx'));

  const [modelHead, wasmHead, localWasmStat] = await Promise.all([
    fetch(modelUrl, { method: 'HEAD' }),
    fetch(ORT_WASM_URL, { method: 'HEAD' }),
    stat(
      path.join(
        __dirname,
        '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm'
      )
    ),
  ]);

  assert.equal(modelHead.status, 200);
  assert.equal(wasmHead.status, 200);
  assert.equal(
    Number(wasmHead.headers.get('content-length')),
    localWasmStat.size,
    'chess.kjt.lol ORT 1.31.1 WASM binary should match bundled ORT 1.31.1 JS version byte-for-byte'
  );
});
