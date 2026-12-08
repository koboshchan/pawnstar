import json
import unittest
from pathlib import Path
import chess
import numpy as np
from pawnstar_uci import tokens_for, policy_id, parse_position, choose_move, puct_choose_move

ROOT = Path(__file__).resolve().parents[1]


class Tests(unittest.TestCase):
    def test_website_parity(self):
        fixtures = json.loads((ROOT / "web/test/parity.json").read_text())
        for f in fixtures:
            board = chess.Board(f["fen"])
            self.assertEqual(tokens_for(board)[0].tolist(), f["tokens"], f["fen"])
            legal = {m.uci(): policy_id(m, board.turn == chess.BLACK) for m in board.legal_moves}
            self.assertEqual(legal, {x["uci"]: x["id"] for x in f["legal"]}, f["fen"])
            best = max(legal, key=lambda m: f["logits"][legal[m]])
            self.assertEqual(best, f["argmax"], f["fen"])

    def test_position(self):
        expected = chess.Board()
        for move in ("e2e4", "e7e5", "g1f3"):
            expected.push_uci(move)
        self.assertEqual(parse_position("position startpos moves e2e4 e7e5 g1f3").fen(), expected.fen())
        self.assertEqual(parse_position("position fen " + expected.fen(en_passant="fen")).fen(), expected.fen())

    def test_avoids_threefold_repetition_when_winning(self):
        # White is up a bishop + 2 pawns (+5) and about to repeat Ra7+ for a threefold draw
        board = chess.Board("8/1R5p/8/k7/8/5B2/1PK3P1/7r w - - 0 36")
        for uci in ("b7a7", "a5b4", "a7b7", "b4a5", "b7a7", "a5b4", "a7b7", "b4a5"):
            board.push_uci(uci)
        logits = np.zeros(1968, dtype=np.float32)
        logits[policy_id(chess.Move.from_uci("b7a7"), False)] = 5.0
        logits[policy_id(chess.Move.from_uci("b7h7"), False)] = 1.0
        chosen = choose_move(board, logits, value_logit=3.0)
        self.assertNotEqual(chosen.uci(), "b7a7")
        self.assertEqual(chosen.uci(), "b7h7")

    def test_takes_repetition_draw_when_losing(self):
        # White is down a queen and rook, should gladly claim perpetual draw via repetition
        board = chess.Board("4k3/1R6/8/8/8/6q1/2K5/7r w - - 0 1")
        for uci in ("b7b8", "e8e7", "b8b7", "e7e8", "b7b8", "e8e7", "b8b7", "e7e8"):
            board.push_uci(uci)
        logits = np.zeros(1968, dtype=np.float32)
        logits[policy_id(chess.Move.from_uci("b7b8"), False)] = 0.0
        logits[policy_id(chess.Move.from_uci("b7a7"), False)] = 2.0
        chosen = choose_move(board, logits, value_logit=-3.5)
        self.assertEqual(chosen.uci(), "b7b8")

    def test_avoids_stalemate_and_takes_mate_in_one(self):
        # Mate in 1 available alongside stalemate trap (Qf6 has highest policy logit)
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        logits = np.zeros(1968, dtype=np.float32)
        logits[policy_id(chess.Move.from_uci("f7f6"), False)] = 5.0  # stalemate!
        logits[policy_id(chess.Move.from_uci("f7g7"), False)] = 1.0  # checkmate!
        chosen = choose_move(board, logits, value_logit=4.0)
        board.push(chosen)
        self.assertTrue(board.is_checkmate())

    def test_puct_finds_mate_and_preserves_board(self):
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        before = board.fen()
        zeros = np.zeros(1968, dtype=np.float32)
        move, win_prob, _ = puct_choose_move(board, lambda b: (zeros, 0.0), simulations=64)
        self.assertEqual(board.fen(), before)
        self.assertEqual(win_prob, 1.0)
        board.push(move)
        self.assertTrue(board.is_checkmate())

    def test_puct_avoids_threefold_repetition_when_winning(self):
        board = chess.Board("8/1R5p/8/k7/8/5B2/1PK3P1/7r w - - 0 36")
        for uci in ("b7a7", "a5b4", "a7b7", "b4a5", "b7a7", "a5b4", "a7b7", "b4a5"):
            board.push_uci(uci)
        before = board.fen()
        rep_id = policy_id(chess.Move.from_uci("b7a7"), False)

        def evaluator(b):
            logits = np.zeros(1968, dtype=np.float32)
            if b.turn == chess.WHITE:
                logits[rep_id] = 3.0
                return logits, 3.0
            return logits, -3.0

        move, root_q, evals = puct_choose_move(board, evaluator, simulations=64)
        self.assertEqual(board.fen(), before)
        self.assertNotEqual(move.uci(), "b7a7")
        self.assertGreater(root_q, 0.7)
        self.assertGreater(evals, 1)

    def test_puct_takes_repetition_draw_when_losing(self):
        board = chess.Board("4k3/1R6/8/8/8/6q1/2K5/7r w - - 0 1")
        for uci in ("b7b8", "e8e7", "b8b7", "e7e8", "b7b8", "e8e7", "b8b7", "e7e8"):
            board.push_uci(uci)
        before = board.fen()
        alt_id = policy_id(chess.Move.from_uci("b7a7"), False)

        def evaluator(b):
            logits = np.zeros(1968, dtype=np.float32)
            if b.turn == chess.WHITE:
                logits[alt_id] = 2.0
                return logits, -3.5
            return logits, 3.5

        move, _, _ = puct_choose_move(board, evaluator, simulations=64)
        self.assertEqual(board.fen(), before)
        self.assertEqual(move.uci(), "b7b8")


if __name__ == "__main__":
    unittest.main()
