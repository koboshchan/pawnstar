/** Exact preprocess/core.py encoding. FEN must preserve literal en passant. */
const FEN_WHITE_POV = new Int8Array(128);
const FEN_BLACK_POV = new Int8Array(128);
FEN_WHITE_POV[80] = 2; FEN_WHITE_POV[78] = 3; FEN_WHITE_POV[66] = 4; FEN_WHITE_POV[82] = 5; FEN_WHITE_POV[81] = 6; FEN_WHITE_POV[75] = 7; // PNBRQK
FEN_WHITE_POV[112] = 8; FEN_WHITE_POV[110] = 9; FEN_WHITE_POV[98] = 10; FEN_WHITE_POV[114] = 11; FEN_WHITE_POV[113] = 12; FEN_WHITE_POV[107] = 13; // pnbrqk
FEN_BLACK_POV[112] = 2; FEN_BLACK_POV[110] = 3; FEN_BLACK_POV[98] = 4; FEN_BLACK_POV[114] = 5; FEN_BLACK_POV[113] = 6; FEN_BLACK_POV[107] = 7; // pnbrqk
FEN_BLACK_POV[80] = 8; FEN_BLACK_POV[78] = 9; FEN_BLACK_POV[66] = 10; FEN_BLACK_POV[82] = 11; FEN_BLACK_POV[81] = 12; FEN_BLACK_POV[75] = 13; // PNBRQK

const PIECE_IDX = { p: 0, n: 1, b: 2, r: 3, q: 4, k: 5 };

/**
 * Writes the 69 canonical tokens for a FEN into `out` starting at `offset`.
 * Supports number[], Uint8Array, Int32Array, etc.
 */
export function encodeFenInto(fen, out, offset = 0) {
  const sp1 = fen.indexOf(' ');
  const sp2 = fen.indexOf(' ', sp1 + 1);
  const sp3 = fen.indexOf(' ', sp2 + 1);
  const sp4 = fen.indexOf(' ', sp3 + 1);
  const black = fen.charCodeAt(sp1 + 1) === 98; // 'b'
  const lut = black ? FEN_BLACK_POV : FEN_WHITE_POV;

  for (let i = 0; i < 64; i++) out[offset + i] = 1;

  let rank = 7;
  let file = 0;
  for (let i = 0; i < sp1; i++) {
    const ch = fen.charCodeAt(i);
    if (ch === 47) { // '/'
      rank--;
      file = 0;
    } else if (ch >= 49 && ch <= 56) { // '1'..'8'
      file += ch - 48;
    } else {
      const sq = ((black ? 7 - rank : rank) << 3) + file++;
      out[offset + sq] = lut[ch];
    }
  }

  let hasWK = 0, hasWQ = 0, hasBK = 0, hasBQ = 0;
  for (let i = sp2 + 1; i < sp3; i++) {
    const ch = fen.charCodeAt(i);
    if (ch === 75) hasWK = 1;       // 'K'
    else if (ch === 81) hasWQ = 1;  // 'Q'
    else if (ch === 107) hasBK = 1; // 'k'
    else if (ch === 113) hasBQ = 1; // 'q'
  }
  if (black) {
    out[offset + 64] = 14 + hasBK;
    out[offset + 65] = 14 + hasBQ;
    out[offset + 66] = 14 + hasWK;
    out[offset + 67] = 14 + hasWQ;
  } else {
    out[offset + 64] = 14 + hasWK;
    out[offset + 65] = 14 + hasWQ;
    out[offset + 66] = 14 + hasBK;
    out[offset + 67] = 14 + hasBQ;
  }

  const epStart = sp3 + 1;
  const epEnd = sp4 === -1 ? fen.length : sp4;
  const epCh = epStart < epEnd ? fen.charCodeAt(epStart) : 45;
  out[offset + 68] = epCh === 45 ? 16 : 17 + (epCh - 97); // '-' -> 16, 'a'..'h' -> 17..24
  return out;
}

export function encodeFen(fen) {
  return encodeFenInto(fen, new Array(69), 0);
}

/**
 * Fast direct 69-token encoder from a chess.js instance's internal 0x88 board,
 * matching encodeFen(game.fen({ forceEnpassantSquare: true })) bit-for-bit.
 */
export function encodeGameInto(game, out, offset = 0) {
  if (!game || !game._board || !game._castling) {
    return encodeFenInto(game.fen({ forceEnpassantSquare: true }), out, offset);
  }
  for (let i = 0; i < 64; i++) out[offset + i] = 1;
  const black = game._turn === 'b';
  const board = game._board;
  for (let r = 0; r < 8; r++) {
    const base = r << 4;
    const dstRow = offset + ((black ? r : 7 - r) << 3);
    for (let f = 0; f < 8; f++) {
      const p = board[base + f];
      if (p) {
        const own = (p.color === 'b') === black;
        out[dstRow + f] = 2 + PIECE_IDX[p.type] + (own ? 0 : 6);
      }
    }
  }
  const us = black ? game._castling.b : game._castling.w;
  const them = black ? game._castling.w : game._castling.b;
  out[offset + 64] = (us & 32) ? 15 : 14;
  out[offset + 65] = (us & 64) ? 15 : 14;
  out[offset + 66] = (them & 32) ? 15 : 14;
  out[offset + 67] = (them & 64) ? 15 : 14;
  out[offset + 68] = game._epSquare === -1 ? 16 : 17 + (game._epSquare & 7);
  return out;
}

export const mirror = sq => sq[0]+(9-Number(sq[1]));
export function canonicalUci(move, black) {
  let from=move.from, to=move.to;
  // Accept king-to-rook notation; chess.js normally returns king destination.
  if (move.piece==='k' && from[0]==='e' && to[1]===from[1]) {
    if (to[0]==='h') to='g'+to[1];
    if (to[0]==='a') to='c'+to[1];
  }
  return (black ? mirror(from)+mirror(to) : from+to)+(move.promotion || '');
}
export function legalPolicy(game, vocabulary) {
  const ids = new Map(vocabulary.map((m,i)=>[m,i]));
  return game.moves({verbose:true}).map(move=>{
    const id = ids.get(canonicalUci(move,game.turn()==='b'));
    if (id===undefined) throw new Error('Legal move missing from vocabulary');
    return {move,id};
  });
}
export function choose(legal, logits, temperature=0, random=Math.random) {
  if (!legal.length) return null;
  if (!temperature) return legal.reduce((a,b)=>logits[b.id]>logits[a.id]?b:a).move;
  const max = Math.max(...legal.map(x=>logits[x.id]));
  const weights=legal.map(x=>Math.exp((logits[x.id]-max)/temperature));
  let r=random()*weights.reduce((a,b)=>a+b,0);
  for (let i=0;i<legal.length;i++) if ((r-=weights[i])<=0) return legal[i].move;
  return legal.at(-1).move;
}
