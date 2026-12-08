#!/usr/bin/env python3
"""Pawnstar ONNX UCI engine, orthodox chess only."""
import math
import os
import sys
import time
from pathlib import Path

import chess
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess.core import MOVE_ID

_PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def tokens_for(board):
    canonical = board.mirror() if board.turn == chess.BLACK else board
    t = np.ones((1, 69), dtype=np.int64)
    for sq, piece in canonical.piece_map().items():
        t[0, sq] = 1 + piece.piece_type + (0 if piece.color else 6)
    for i, right in enumerate((
        canonical.has_kingside_castling_rights(chess.WHITE),
        canonical.has_queenside_castling_rights(chess.WHITE),
        canonical.has_kingside_castling_rights(chess.BLACK),
        canonical.has_queenside_castling_rights(chess.BLACK),
    )):
        t[0, 64+i] = 14 + int(right)
    t[0, 68] = 16 if canonical.ep_square is None else 17 + chess.square_file(canonical.ep_square)
    return t


def policy_id(move, black):
    if black:
        move = chess.Move(chess.square_mirror(move.from_square),
                          chess.square_mirror(move.to_square), move.promotion)
    return MOVE_ID[move.uci()]


def parse_position(command):
    parts = command.split()
    if len(parts) < 2:
        raise ValueError("position missing board")
    if parts[1] == "startpos":
        board, pos = chess.Board(), 2
    elif parts[1] == "fen":
        board, pos = chess.Board(" ".join(parts[2:8])), 8
    else:
        raise ValueError("unknown position")
    if pos < len(parts):
        if parts[pos] != "moves":
            raise ValueError("expected moves")
        for move in parts[pos+1:]:
            board.push_uci(move)
    return board


def material_diff(board):
    us = board.turn
    diff = 0
    for piece in board.piece_map().values():
        val = _PIECE_VALUES[piece.piece_type]
        diff += val if piece.color == us else -val
    return diff


def choose_move(board, logits, value_logit=None):
    """Select legal move with value-aware repetition, stalemate, and mate-in-1 handling."""
    legal = list(board.legal_moves)
    if not legal:
        return None
    is_black = board.turn == chess.BLACK
    if value_logit is None:
        win_prob = 0.5
    else:
        v = max(-20.0, min(20.0, float(value_logit)))
        win_prob = 1.0 / (1.0 + math.exp(-v))
    mat = material_diff(board)
    winning = (win_prob >= 0.55) or (mat >= 2 and win_prob >= 0.45)
    losing = (win_prob <= 0.30) and (mat <= -2)

    best_move, best_score = None, -1e18
    for move in legal:
        score = float(logits[policy_id(move, is_black)])
        board.push(move)
        try:
            if board.is_checkmate():
                score += 1000.0
            else:
                is_draw_now = (
                    board.is_stalemate()
                    or board.is_repetition(3)
                    or board.can_claim_threefold_repetition()
                    or board.is_fifty_moves()
                    or board.can_claim_fifty_moves()
                    or board.is_insufficient_material()
                )
                is_rep2 = (not is_draw_now) and board.is_repetition(2)
                if winning:
                    if is_draw_now:
                        score -= 25.0
                    elif is_rep2:
                        score -= 6.0
                elif losing:
                    if is_draw_now:
                        score += 8.0
                    elif is_rep2:
                        score += 1.5
                else:
                    if is_draw_now:
                        score -= 2.0
                    elif is_rep2:
                        score -= 0.75
        finally:
            board.pop()
        if score > best_score:
            best_score = score
            best_move = move
    return best_move


def main():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("PAWNSTAR_THREADS", "2"))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    model = os.environ.get("PAWNSTAR_MODEL", str(Path(__file__).resolve().parents[1] / "models" / "medium.onnx"))
    start = time.perf_counter()
    session = ort.InferenceSession(model, sess_options=opts, providers=["CPUExecutionProvider"])
    out_names = [o.name for o in session.get_outputs()]
    has_value = "value" in out_names
    run_outputs = ["policy", "value"] if has_value else ["policy"]
    print(f"model_init_ms={(time.perf_counter()-start)*1000:.1f} providers={session.get_providers()} outputs={run_outputs}", file=sys.stderr, flush=True)
    board = chess.Board()
    for line in sys.stdin:
        command = line.strip()
        try:
            if command == "uci":
                print("id name Pawnstar medium int8\nid author koboshchan\nuciok", flush=True)
            elif command == "isready":
                print("readyok", flush=True)
            elif command == "ucinewgame":
                board = chess.Board()
            elif command.startswith("position "):
                board = parse_position(command)
            elif command.startswith("go"):
                start = time.perf_counter()
                if not any(board.legal_moves):
                    print("bestmove 0000", flush=True)
                    continue
                outs = session.run(run_outputs, {"tokens": tokens_for(board)})
                logits = outs[0].reshape(-1)
                value_logit = float(outs[1].reshape(-1)[0]) if has_value else None
                move = choose_move(board, logits, value_logit)
                elapsed = (time.perf_counter() - start)*1000
                print(f"move_ms={elapsed:.1f}", file=sys.stderr, flush=True)
                print("bestmove " + (move.uci() if move else "0000"), flush=True)
            elif command == "quit":
                return
        except Exception as exc:
            print(f"engine error: {exc}", file=sys.stderr, flush=True)
            raise


if __name__ == "__main__":
    main()
