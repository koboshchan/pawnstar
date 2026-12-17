"""Searchless legal-move inference and minimal UCI protocol."""
import argparse
import math
import sys
import chess
import numpy as np
import torch
from preprocess.core import MOVE_ID
from training.model import PolicyValue, Config

_MOVE_ID_WHITE = {}
_MOVE_ID_BLACK = {}
for _uci, _mid in MOVE_ID.items():
    _m = chess.Move.from_uci(_uci)
    _MOVE_ID_WHITE[(_m.from_square, _m.to_square, _m.promotion)] = _mid
    _MOVE_ID_BLACK[(_m.from_square ^ 56, _m.to_square ^ 56, _m.promotion)] = _mid

_PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def encode_board(board):
    """Bit-exact fast board encoder matching preprocess.core.encode[:69]."""
    tokens = np.ones(69, dtype=np.uint8)
    turn = board.turn
    us = board.occupied_co[turn]
    them = board.occupied_co[not turn]
    xor = 56 if turn == chess.BLACK else 0
    for pt, bb in (
        (2, board.pawns),
        (3, board.knights),
        (4, board.bishops),
        (5, board.rooks),
        (6, board.queens),
        (7, board.kings),
    ):
        u = bb & us
        while u:
            lsb = u & -u
            tokens[(lsb.bit_length() - 1) ^ xor] = pt
            u ^= lsb
        t = bb & them
        while t:
            lsb = t & -t
            tokens[(lsb.bit_length() - 1) ^ xor] = pt + 6
            t ^= lsb
    tokens[64] = 14 + int(board.has_kingside_castling_rights(turn))
    tokens[65] = 14 + int(board.has_queenside_castling_rights(turn))
    tokens[66] = 14 + int(board.has_kingside_castling_rights(not turn))
    tokens[67] = 14 + int(board.has_queenside_castling_rights(not turn))
    ep = board.ep_square
    tokens[68] = 16 if ep is None else 17 + (ep & 7)
    return tokens


def legal_ids(board):
    lut = _MOVE_ID_BLACK if board.turn == chess.BLACK else _MOVE_ID_WHITE
    return [(m, lut[(m.from_square, m.to_square, m.promotion)]) for m in board.legal_moves]


def _non_mate_adjustment(board, winning: bool, losing: bool) -> float:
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
            return -25.0
        if is_rep2:
            return -6.0
    elif losing:
        if is_draw_now:
            return 8.0
        if is_rep2:
            return 1.5
    else:
        if is_draw_now:
            return -2.0
        if is_rep2:
            return -0.75
    return 0.0


class Player:
    def __init__(self, checkpoint, device="cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = PolicyValue(Config(**ckpt["config"])).to(self.device)
        self.model.load_state_dict(ckpt.get("ema", ckpt["model"]))
        self.model.eval()

    @torch.inference_mode()
    def move(self, board):
        legal = legal_ids(board)
        if not legal:
            return None
        if len(legal) == 1:
            return legal[0][0]
        tokens = torch.from_numpy(encode_board(board).astype(np.int64))[None].to(self.device)
        use_amp = self.device.type == "cuda"
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, value = self.model(tokens)
        row = logits[0].float().cpu().numpy()
        v = max(-20.0, min(20.0, float(value[0].item())))
        win_prob = 1.0 / (1.0 + math.exp(-v))
        us = board.turn
        occ_us = board.occupied_co[us]
        occ_them = board.occupied_co[not us]
        mat = (
            ((board.pawns & occ_us).bit_count() - (board.pawns & occ_them).bit_count())
            + 3 * ((board.knights & occ_us).bit_count() - (board.knights & occ_them).bit_count())
            + 3 * ((board.bishops & occ_us).bit_count() - (board.bishops & occ_them).bit_count())
            + 5 * ((board.rooks & occ_us).bit_count() - (board.rooks & occ_them).bit_count())
            + 9 * ((board.queens & occ_us).bit_count() - (board.queens & occ_them).bit_count())
        )
        winning = (win_prob >= 0.55) or (mat >= 2 and win_prob >= 0.45)
        losing = (win_prob <= 0.30) and (mat <= -2)

        best_move, best_score, best_idx = None, -1e18, 10**9
        unevaluated = []
        for idx, (move, mid) in enumerate(legal):
            raw = float(row[mid])
            if board.gives_check(move):
                board.push(move)
                try:
                    if not any(board.legal_moves):
                        score = raw + 1000.0
                    else:
                        score = raw + _non_mate_adjustment(board, winning, losing)
                finally:
                    board.pop()
                if score > best_score or (score == best_score and idx < best_idx):
                    best_score, best_idx, best_move = score, idx, move
            else:
                unevaluated.append((idx, move, raw))

        unevaluated.sort(key=lambda item: (-item[2], item[0]))
        max_bonus = 8.0 if losing else 0.0
        for idx, move, raw in unevaluated:
            upper = raw + max_bonus
            if upper < best_score:
                break
            if upper == best_score and idx > best_idx:
                continue
            board.push(move)
            try:
                score = raw + _non_mate_adjustment(board, winning, losing)
            finally:
                board.pop()
            if score > best_score or (score == best_score and idx < best_idx):
                best_score, best_idx, best_move = score, idx, move
        return best_move


def uci(player):
    board = chess.Board()
    for line in sys.stdin:
        parts = line.strip().split()
        if not parts:
            continue
        command = parts[0]
        if command == "uci":
            print("id name pawnstar\nid author koboshchan\nuciok", flush=True)
        elif command == "isready":
            print("readyok", flush=True)
        elif command == "ucinewgame":
            board = chess.Board()
        elif command == "position":
            try:
                m = parts.index("moves") if "moves" in parts else len(parts)
                board = chess.Board() if parts[1] == "startpos" else chess.Board(" ".join(parts[2:m]))
                for move in parts[m+1:]:
                    board.push_uci(move)
            except (ValueError, IndexError) as exc:
                print(f"info string invalid position {exc}", flush=True)
        elif command == "go":
            move = player.move(board)
            print(f"bestmove {move.uci() if move else '0000'}", flush=True)
        elif command == "quit":
            break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--device", default="cpu")
    p.add_argument("--fen")
    args = p.parse_args()
    player = Player(args.checkpoint, args.device)
    if args.fen:
        move = player.move(chess.Board(args.fen))
        print(move.uci() if move else "0000")
    else:
        uci(player)


if __name__ == "__main__":
    main()
