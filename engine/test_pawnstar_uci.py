import json
import math
import random
import unittest
from pathlib import Path
import chess
import numpy as np
from pawnstar_uci import (
    canonical_board_key,
    tokens_for,
    tokens_into,
    policy_id,
    parse_position,
    material_diff,
    choose_move,
    puct_choose_move,
    _terminal_value,
    _EvalCache,
)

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

    def test_fast_terminal_value_matches_python_chess_outcome(self):
        cases = [
            chess.Board(),
            chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"),  # stalemate
            chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"),  # checkmate
            chess.Board("8/8/8/4k3/8/8/8/4K3 w - - 0 1"),  # K vs K
            chess.Board("8/8/8/4k3/8/8/2B5/4K3 w - - 0 1"),  # KB vs K
            chess.Board("8/8/8/4k3/2b5/8/2B5/4K3 w - - 0 1"),  # KB vs KB opp color (not draw)
            chess.Board("8/8/8/4k3/3b4/8/2B5/4K3 w - - 0 1"),  # KB vs KB same color (draw)
            chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 99 60"),  # claimable 50-move
            chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 100 60"),  # 50-move
        ]
        # 2-fold claimable 3-fold (7 plies) and actual 3-fold (8 plies)
        b_rep = chess.Board()
        for uci in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"):
            b_rep.push_uci(uci)
            cases.append(b_rep.copy())
        b_rep.push_uci("f6g8")
        cases.append(b_rep.copy())

        for b in cases:
            outcome = b.outcome(claim_draw=True)
            expected = None if outcome is None else (0.5 if outcome.winner is None else float(outcome.winner == b.turn))
            self.assertEqual(_terminal_value(b), expected, b.fen())
            self.assertEqual(_terminal_value(b, legal=list(b.legal_moves)), expected, b.fen())

    def test_eval_cache_lru(self):
        cache = _EvalCache(max_entries=2)
        p1, p2, p3 = np.ones(4, dtype=np.float32), np.full(4, 2.0, dtype=np.float32), np.full(4, 3.0, dtype=np.float32)
        cache.put(b"a", p1, 0.1)
        cache.put(b"b", p2, 0.2)
        self.assertIsNotNone(cache.get(b"a"))  # refresh 'a' so 'b' is LRU
        cache.put(b"c", p3, 0.3)
        self.assertIsNone(cache.get(b"b"))
        self.assertEqual(cache.get(b"a")[1], 0.1)
        self.assertEqual(cache.get(b"c")[1], 0.3)

    def test_canonical_board_key_bijection_with_tokens(self):
        rng = random.Random(12345)
        key_to_toks = {}
        toks_to_key = {}
        # Include mirrored White/Black pairs, castling rights permutations, and en-passant positions
        fens = [
            chess.STARTING_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "rnbqkbnr/pppp1ppp/8/8/3pPp2/8/PPP1P1PP/RNBQKBNR b KQkq e3 0 3",
        ]
        boards = [chess.Board(f) for f in fens]
        for b in list(boards):
            boards.append(b.mirror())
        for _ in range(25):
            b = chess.Board()
            for _ply in range(rng.randint(1, 40)):
                legal = list(b.legal_moves)
                if not legal:
                    break
                b.push(rng.choice(legal))
                boards.append(b.copy(stack=False))
                boards.append(b.mirror())
        for b in boards:
            k = canonical_board_key(b)
            t = tokens_for(b)[0].tobytes()
            if k in key_to_toks:
                self.assertEqual(key_to_toks[k], t)
            else:
                key_to_toks[k] = t
            if t in toks_to_key:
                self.assertEqual(toks_to_key[t], k)
            else:
                toks_to_key[t] = k

    def test_incremental_parse_position_parity_and_rollback(self):
        cmds = [
            "position startpos",
            "position startpos moves e2e4",
            "position startpos moves e2e4 e7e5 g1f3",
            "position startpos moves e2e4 e7e5 g1f3 b8c6 f1b5",
            "position startpos moves d2d4 d7d5",  # divergent branch resets cleanly
            "position fen r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "position fen r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1 moves e1g1 e8c8",
        ]
        inc_board, prev_parts = None, None
        for cmd in cmds:
            fresh = parse_position(cmd)
            if prev_parts is None:
                inc_board = parse_position(cmd)
                prev_parts = cmd.split()
            else:
                inc_board, prev_parts = parse_position(cmd, prev_board=inc_board, prev_parts=prev_parts)
            self.assertEqual(inc_board.fen(), fresh.fen(), cmd)
            self.assertEqual([m.uci() for m in inc_board.move_stack], [m.uci() for m in fresh.move_stack], cmd)

        before_fen = inc_board.fen()
        before_stack = len(inc_board.move_stack)
        bad_cmd = cmds[-1] + " a1d1 z9z9"
        with self.assertRaises(ValueError):
            parse_position(bad_cmd, prev_board=inc_board, prev_parts=prev_parts)
        self.assertEqual(inc_board.fen(), before_fen)
        self.assertEqual(len(inc_board.move_stack), before_stack)

    def test_choose_move_bit_exact_parity_with_exhaustive_reference(self):
        def exhaustive_ref(board, logits, value_logit):
            legal = list(board.legal_moves)
            if not legal:
                return None
            win_prob = 0.5 if value_logit is None else (1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(value_logit))))))
            mat = material_diff(board)
            winning = (win_prob >= 0.55) or (mat >= 2 and win_prob >= 0.45)
            losing = (win_prob <= 0.30) and (mat <= -2)
            black = board.turn == chess.BLACK
            best_move, best_score = None, -1e18
            for move in legal:
                score = float(logits[policy_id(move, black)])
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

        rng = np.random.default_rng(2026)
        py_rng = random.Random(2026)
        test_boards = [
            chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"),
            chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 99 60"),
            chess.Board("8/8/8/4k3/8/8/2B5/4K3 w - - 0 1"),
        ]
        b_rep = chess.Board("8/1R5p/8/k7/8/5B2/1PK3P1/7r w - - 0 36")
        for uci in ("b7a7", "a5b4", "a7b7", "b4a5", "b7a7", "a5b4", "a7b7", "b4a5"):
            b_rep.push_uci(uci)
            test_boards.append(b_rep.copy())
        for _ in range(35):
            b = chess.Board()
            for _ply in range(py_rng.randint(1, 55)):
                legal = list(b.legal_moves)
                if not legal:
                    break
                b.push(py_rng.choice(legal))
            if any(b.legal_moves):
                test_boards.append(b)

        for b in test_boards:
            for v_logit in (-4.0, -1.5, 0.0, None, 1.5, 4.0):
                logits = rng.standard_normal(1968).astype(np.float32)
                self.assertEqual(choose_move(b, logits, v_logit), exhaustive_ref(b, logits, v_logit), b.fen())
            # Also test exact ties across all legal moves
            tie_logits = np.zeros(1968, dtype=np.float32)
            for v_logit in (-4.0, 0.0, 4.0):
                self.assertEqual(choose_move(b, tie_logits, v_logit), exhaustive_ref(b, tie_logits, v_logit), b.fen())

    def test_puct_early_stop_and_backend_zero_copy_parity(self):
        class MockBackend:
            def __init__(self):
                self._cache = _EvalCache(1024)
                self._batch_buf = np.empty((8, 69), dtype=np.uint8)
                self.raw_calls = 0

            def _eval_tok_row(self, row):
                # Deterministic pseudo-logits & value solely from canonical 69 tokens
                seed = int(np.sum(row.astype(np.int64) * np.arange(1, 70, dtype=np.int64))) & 0xFFFFFFFF
                r = np.random.default_rng(seed)
                pol = r.standard_normal(1968).astype(np.float32) * 1.8
                val = float(r.uniform(-1.5, 1.5))
                return pol, val

            def _run_tokens_raw(self, toks):
                self.raw_calls += len(toks)
                pols = np.empty((len(toks), 1968), dtype=np.float32)
                vals = np.empty((len(toks),), dtype=np.float32)
                for i in range(len(toks)):
                    pols[i], vals[i] = self._eval_tok_row(toks[i])
                return pols, vals

            def evaluate(self, board):
                key = canonical_board_key(board)
                hit = self._cache.get(key)
                if hit is not None:
                    return hit
                buf = np.empty((1, 69), dtype=np.uint8)
                tokens_into(board, buf, 0)
                p, v = self._run_tokens_raw(buf)
                res = (p[0], float(v[0]))
                self._cache.put(key, res[0], res[1])
                return res

            def evaluate_batch(self, boards):
                pols = np.empty((len(boards), 1968), dtype=np.float32)
                vals = np.empty((len(boards),), dtype=np.float32)
                for i, b in enumerate(boards):
                    pols[i], vals[i] = self.evaluate(b)
                return pols, vals

        fens = [
            chess.STARTING_FEN,
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ]
        for fen in fens:
            b1, b2, b3 = chess.Board(fen), chess.Board(fen), chess.Board(fen)
            be_full = MockBackend()
            m_full, q_full, ev_full = puct_choose_move(
                b1, be_full.evaluate, simulations=32, evaluate_batch=be_full.evaluate_batch, leaf_batch=4, early_stop=False
            )
            be_zcopy = MockBackend()
            m_zcopy, q_zcopy, _ = puct_choose_move(
                b2, be_zcopy.evaluate, simulations=32, leaf_batch=4, early_stop=False, backend=be_zcopy
            )
            self.assertEqual(m_zcopy, m_full, fen)
            self.assertAlmostEqual(q_zcopy, q_full, places=6, msg=fen)

            be_early = MockBackend()
            m_early, _, ev_early = puct_choose_move(
                b3, be_early.evaluate, simulations=32, leaf_batch=4, early_stop=True, backend=be_early
            )
            self.assertEqual(m_early, m_full, fen)
            self.assertLessEqual(ev_early, ev_full, fen)
            self.assertEqual(b3.fen(), fen)


if __name__ == "__main__":
    unittest.main()
