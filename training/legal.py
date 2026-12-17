"""Legal masks for canonical white-to-move 69-token positions."""
import chess
import numpy as np
from preprocess.core import MOVE_ID

_MOVE_ID_BY_TUPLE = {}
for _uci, _mid in MOVE_ID.items():
    _m = chess.Move.from_uci(_uci)
    _MOVE_ID_BY_TUPLE[(_m.from_square, _m.to_square, _m.promotion)] = _mid


def _board_from_tokens(tokens, validate=True):
    if validate:
        if len(tokens) < 69 or np.any((tokens[:64] < 1) | (tokens[:64] > 13)):
            raise ValueError("Invalid board tokens")
        if np.any((tokens[64:68] < 14) | (tokens[64:68] > 15)) or not 16 <= int(tokens[68]) <= 24:
            raise ValueError("Invalid state tokens")
    board = chess.Board(None)
    pawns = knights = bishops = rooks = queens = kings = 0
    occ_w = occ_b = 0
    for sq in range(64):
        t = int(tokens[sq])
        if t == 1:
            continue
        bit = 1 << sq
        if t < 8:
            occ_w |= bit
            pt = t - 1
        else:
            occ_b |= bit
            pt = t - 7
        if pt == 1:
            pawns |= bit
        elif pt == 2:
            knights |= bit
        elif pt == 3:
            bishops |= bit
        elif pt == 4:
            rooks |= bit
        elif pt == 5:
            queens |= bit
        else:
            kings |= bit
    board.pawns = pawns
    board.knights = knights
    board.bishops = bishops
    board.rooks = rooks
    board.queens = queens
    board.kings = kings
    board.occupied_co[chess.WHITE] = occ_w
    board.occupied_co[chess.BLACK] = occ_b
    board.occupied = occ_w | occ_b
    board.turn = chess.WHITE
    cr = 0
    if int(tokens[64]) == 15:
        cr |= chess.BB_H1
    if int(tokens[65]) == 15:
        cr |= chess.BB_A1
    if int(tokens[66]) == 15:
        cr |= chess.BB_H8
    if int(tokens[67]) == 15:
        cr |= chess.BB_A8
    board.castling_rights = cr
    ep_tok = int(tokens[68])
    board.ep_square = None if ep_tok == 16 else chess.square(ep_tok - 17, 5)
    if validate and not board.is_valid():
        raise ValueError("Invalid canonical board")
    return board


def mask_from_tokens(tokens):
    board = _board_from_tokens(tokens, validate=True)
    mask = np.zeros(1968, dtype=np.bool_)
    for move in board.legal_moves:
        mask[_MOVE_ID_BY_TUPLE[(move.from_square, move.to_square, move.promotion)]] = True
    return mask


def packed_mask_from_tokens(tokens, validate=False):
    board = _board_from_tokens(tokens, validate=validate)
    packed = np.zeros(246, dtype=np.uint8)
    for move in board.legal_moves:
        mid = _MOVE_ID_BY_TUPLE[(move.from_square, move.to_square, move.promotion)]
        packed[mid >> 3] |= 1 << (mid & 7)
    return packed


def legal_masks(tokens, labels, packed=None):
    if packed is not None:
        packed = np.asarray(packed)
        if packed.dtype != np.uint8 or packed.shape != (len(tokens), 246):
            raise ValueError("Invalid packed legal masks")
        masks = np.unpackbits(packed, axis=1, bitorder="little").astype(np.bool_)
    else:
        masks = np.stack([mask_from_tokens(row) for row in tokens])
    if not masks[np.arange(len(labels)), labels].all():
        raise ValueError("Policy target missing from legal mask")
    return masks
