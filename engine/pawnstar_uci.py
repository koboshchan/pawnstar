#!/usr/bin/env python3
"""Pawnstar UCI engine (PyTorch CUDA/CPU or ONNX Runtime) with optional PUCT search.

Orthodox chess only. Self-contained serving module (zero training.rl imports).
"""
import math
import os
import sys
import time
from pathlib import Path

import chess
import numpy as np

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

# Fast lookup table for canonical move IDs keyed by (from_sq, to_sq, promotion)
_MOVE_ID_BY_TUPLE = {}
for _uci, _mid in MOVE_ID.items():
    _m = chess.Move.from_uci(_uci)
    _MOVE_ID_BY_TUPLE[(_m.from_square, _m.to_square, _m.promotion)] = _mid

_UNSET = object()


def tokens_for(board):
    canonical = board.mirror() if board.turn == chess.BLACK else board
    t = np.ones((1, 69), dtype=np.int64)
    for color, offset in ((chess.WHITE, 1), (chess.BLACK, 7)):
        occ = canonical.occupied_co[color]
        for pt, bb in (
            (1, canonical.pawns & occ),
            (2, canonical.knights & occ),
            (3, canonical.bishops & occ),
            (4, canonical.rooks & occ),
            (5, canonical.queens & occ),
            (6, canonical.kings & occ),
        ):
            val = offset + pt
            while bb:
                lsb = bb & -bb
                t[0, lsb.bit_length() - 1] = val
                bb ^= lsb
    cr = canonical.castling_rights
    t[0, 64] = 15 if (cr & chess.BB_H1) else 14
    t[0, 65] = 15 if (cr & chess.BB_A1) else 14
    t[0, 66] = 15 if (cr & chess.BB_H8) else 14
    t[0, 67] = 15 if (cr & chess.BB_A8) else 14
    ep = canonical.ep_square
    t[0, 68] = 16 if ep is None else 17 + (ep & 7)
    return t


def policy_id(move, black):
    if black:
        return _MOVE_ID_BY_TUPLE[(move.from_square ^ 56, move.to_square ^ 56, move.promotion)]
    return _MOVE_ID_BY_TUPLE[(move.from_square, move.to_square, move.promotion)]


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


def _sigmoid(x):
    v = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-v))


def _winprob_to_cp(win_prob):
    p = max(1e-4, min(1.0 - 1e-4, float(win_prob)))
    return int(round(111.7 * math.log(p / (1.0 - p))))


def choose_move(board, logits, value_logit=None):
    """Select legal move (0-search) with value-aware repetition, stalemate, and mate-in-1 handling."""
    legal = list(board.legal_moves)
    if not legal:
        return None
    is_black = board.turn == chess.BLACK
    win_prob = 0.5 if value_logit is None else _sigmoid(value_logit)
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


class _PuctNode:
    __slots__ = ("prior", "visits", "total", "children", "term")

    def __init__(self, prior=1.0):
        self.prior = float(prior)
        self.visits = 0
        self.total = 0.0
        self.children = None
        self.term = _UNSET

    def select(self, c_puct, fpu_reduction):
        parent_q = self.total / self.visits if self.visits else 0.5
        fpu = max(0.0, parent_q - fpu_reduction) if fpu_reduction is not None else 0.5
        scale = math.sqrt(max(1, self.visits))
        best_move, best_child, best_score = None, None, -1e9
        for move, child in self.children.items():
            v = child.visits
            q = (1.0 - child.total / v) if v else fpu
            if v and child.term is not _UNSET and child.term is not None:
                sc = q
            else:
                sc = q + c_puct * child.prior * scale / (1 + v)
            if sc > best_score:
                best_score = sc
                best_move = move
                best_child = child
        return best_move, best_child


def _terminal_value(board):
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None
    return 0.5 if outcome.winner is None else float(outcome.winner == board.turn)


def _expand(node, board, logits):
    legal = list(board.legal_moves)
    if not legal:
        node.children = {}
        return
    is_black = board.turn == chess.BLACK
    ids = [policy_id(m, is_black) for m in legal]
    x = np.asarray(logits, dtype=np.float64)[ids]
    x = x - x.max()
    priors = np.exp(x)
    s = priors.sum()
    if s > 0.0:
        priors /= s
    else:
        priors = np.full(len(legal), 1.0 / len(legal), dtype=np.float64)
    node.children = {m: _PuctNode(float(p)) for m, p in zip(legal, priors)}


def _backup(path, value):
    for node in reversed(path):
        node.visits += 1
        node.total += value
        value = 1.0 - value


def _apply_vloss(path):
    path[0].visits += 1
    for node in path[1:]:
        node.visits += 1
        node.total += 1.0


def _revert_vloss(path):
    path[0].visits -= 1
    for node in path[1:]:
        node.visits -= 1
        node.total -= 1.0


def puct_choose_move(
    board,
    evaluate,
    simulations=64,
    c_puct=1.5,
    fpu_reduction=0.10,
    evaluate_batch=None,
    leaf_batch=1,
):
    """Self-contained PUCT search matching Pawnstar's benchmarked search.

    Supports optional virtual-loss leaf batching (evaluate_batch + leaf_batch > 1)
    for CUDA Graph GPU acceleration. Returns (best_move, root_win_prob, eval_count).
    """
    legal = list(board.legal_moves)
    if not legal:
        return None, 0.5, 0
    if len(legal) == 1:
        return legal[0], 0.5, 0

    # Immediate mate-in-1 safeguard: never miss forced mate regardless of policy prior.
    for move in legal:
        board.push(move)
        try:
            if board.is_checkmate():
                return move, 1.0, 0
        finally:
            board.pop()

    logits, value_logit = evaluate(board)
    eval_count = 1
    raw_win_prob = 0.5 if value_logit is None else _sigmoid(value_logit)

    root = _PuctNode(1.0)
    _expand(root, board, logits)
    root.visits = 1
    root.total = raw_win_prob

    if leaf_batch <= 1 or evaluate_batch is None:
        for _ in range(simulations):
            node = root
            path = [root]
            pushed = 0
            try:
                while node.children:
                    move, node = node.select(c_puct, fpu_reduction)
                    board.push(move)
                    pushed += 1
                    path.append(node)
                term = node.term
                if term is _UNSET:
                    term = _terminal_value(board)
                    node.term = term
                if term is not None:
                    _backup(path, term)
                else:
                    leaf_logits, leaf_val = evaluate(board)
                    eval_count += 1
                    _expand(node, board, leaf_logits)
                    _backup(path, 0.5 if leaf_val is None else _sigmoid(leaf_val))
            finally:
                for _k in range(pushed):
                    board.pop()
    else:
        sims_done = 0
        while sims_done < simulations:
            step_batch = min(leaf_batch, simulations - sims_done)
            sims_done += step_batch
            pending_eval = []  # (board_copy, node, path)
            eval_map = {}
            dup_paths = []
            vloss_paths = []
            for _ in range(step_batch):
                node = root
                path = [root]
                pushed = 0
                try:
                    while node.children:
                        move, node = node.select(c_puct, fpu_reduction)
                        board.push(move)
                        pushed += 1
                        path.append(node)
                    term = node.term
                    if term is _UNSET:
                        term = _terminal_value(board)
                        node.term = term
                    if term is not None:
                        _backup(path, term)
                    else:
                        _apply_vloss(path)
                        vloss_paths.append(path)
                        nid = id(node)
                        if nid not in eval_map:
                            eval_map[nid] = len(pending_eval)
                            pending_eval.append((board.copy(stack=False), node, path))
                        else:
                            dup_paths.append((nid, path))
                finally:
                    for _k in range(pushed):
                        board.pop()
            if pending_eval:
                try:
                    batch_logits, batch_vals = evaluate_batch([p[0] for p in pending_eval])
                except Exception:
                    for p in vloss_paths:
                        _revert_vloss(p)
                    raise
                for p in vloss_paths:
                    _revert_vloss(p)
                eval_count += len(pending_eval)
                values_by_id = {}
                for idx, (b_copy, node, path) in enumerate(pending_eval):
                    _expand(node, b_copy, batch_logits[idx])
                    val = 0.5 if batch_vals is None else _sigmoid(batch_vals[idx])
                    values_by_id[id(node)] = val
                    _backup(path, val)
                for nid, path in dup_paths:
                    _backup(path, values_by_id[nid])

    root_q = root.total / root.visits if root.visits else raw_win_prob
    fallback_q = max(0.0, root_q - (fpu_reduction or 0.0))

    def _rank_key(item):
        move, child = item
        q = (1.0 - child.total / child.visits) if child.visits else fallback_q
        # If clearly winning, avoid immediate solved draws when a winning move exists.
        draw_penalty = 1 if (root_q >= 0.60 and child.term == 0.5) else 0
        return (-draw_penalty, child.visits, q, child.prior)

    best_move, _ = max(root.children.items(), key=_rank_key)
    return best_move, root_q, eval_count


class _TorchBackend:
    def __init__(self, model_path, device_pref="auto", threads=2, leaf_batch=4):
        import torch
        from training.model import Config, PolicyValue

        self.torch = torch
        if device_pref == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            dev = device_pref
        if dev == "cuda" and not torch.cuda.is_available():
            dev = "cpu"
        self.device = torch.device(dev)
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, int(threads)))
        self.use_amp = self.device.type == "cuda"
        self._cg = None

        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        model_cpu = PolicyValue(Config(**ckpt["config"])).eval()
        model_cpu.load_state_dict(ckpt.get("ema", ckpt["model"]))

        if self.device.type == "cuda":
            try:
                from training.fast_cuda import CudaGraphEngine
                prewarm = tuple(sorted({1, max(1, int(leaf_batch))}))
                self._cg = CudaGraphEngine(
                    model_cpu,
                    self.device,
                    buckets=(1, 2, 4, 8, 16),
                    prewarm=prewarm,
                )
                self.model = None
                self.provider_desc = "torch:cuda-bf16-cudagraph"
                return
            except Exception:
                self._cg = None

        self.model = model_cpu.to(self.device).eval()
        dummy = torch.ones((1, 69), dtype=torch.long, device=self.device)
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            self.model(dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.provider_desc = f"torch:{self.device.type}" + ("-bf16" if self.use_amp else "-fp32")

    def evaluate(self, board):
        if self._cg is not None:
            pol, val = self._cg.evaluate_tokens(tokens_for(board))
            return pol[0], float(val[0])
        torch = self.torch
        tokens = torch.from_numpy(tokens_for(board)).to(self.device, non_blocking=False)
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            logits, value = self.model(tokens)
        return logits[0].float().cpu().numpy(), float(value.reshape(-1)[0].float().cpu().item())

    def evaluate_batch(self, boards):
        toks = np.concatenate([tokens_for(b) for b in boards], axis=0)
        if self._cg is not None:
            return self._cg.evaluate_tokens(toks)
        torch = self.torch
        tokens = torch.from_numpy(toks).to(self.device, non_blocking=False)
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            logits, value = self.model(tokens)
        return logits.float().cpu().numpy(), value.reshape(-1).float().cpu().numpy()


class _OnnxBackend:
    def __init__(self, model_path, device_pref="auto", threads=2):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        avail = ort.get_available_providers()
        if device_pref in ("auto", "cuda") and "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        out_names = [o.name for o in self.session.get_outputs()]
        self.has_value = "value" in out_names
        self.run_outputs = ["policy", "value"] if self.has_value else ["policy"]
        self.provider_desc = ",".join(self.session.get_providers())

    def evaluate(self, board):
        outs = self.session.run(self.run_outputs, {"tokens": tokens_for(board)})
        logits = outs[0].reshape(-1)
        val = float(outs[1].reshape(-1)[0]) if self.has_value else None
        return logits, val

    def evaluate_batch(self, boards):
        toks = np.concatenate([tokens_for(b) for b in boards], axis=0)
        outs = self.session.run(self.run_outputs, {"tokens": toks})
        logits = outs[0]
        vals = outs[1].reshape(-1) if self.has_value else None
        return logits, vals


def load_backend(model_path, device_pref="auto", threads=2, leaf_batch=4):
    if str(model_path).lower().endswith(".pt"):
        return _TorchBackend(model_path, device_pref=device_pref, threads=threads, leaf_batch=leaf_batch)
    return _OnnxBackend(model_path, device_pref=device_pref, threads=threads)


def main():
    threads = int(os.environ.get("PAWNSTAR_THREADS", "2"))
    device_pref = os.environ.get("PAWNSTAR_DEVICE", "auto").strip().lower()
    simulations = int(os.environ.get("PAWNSTAR_SIMS", "0"))
    c_puct = float(os.environ.get("PAWNSTAR_CPUCT", "1.5"))
    fpu_reduction = float(os.environ.get("PAWNSTAR_FPU", "0.10"))
    leaf_batch = int(os.environ.get("PAWNSTAR_LEAF_BATCH", "4"))
    model = os.environ.get("PAWNSTAR_MODEL", str(Path(__file__).resolve().parents[1] / "models" / "medium.onnx"))

    start = time.perf_counter()
    backend = load_backend(model, device_pref=device_pref, threads=threads, leaf_batch=leaf_batch)
    init_ms = (time.perf_counter() - start) * 1000
    print(
        f"model_init_ms={init_ms:.1f} backend={backend.provider_desc} sims={simulations} "
        f"leaf_batch={leaf_batch} fpu={fpu_reduction}",
        file=sys.stderr,
        flush=True,
    )

    board = chess.Board()
    for line in sys.stdin:
        command = line.strip()
        try:
            if command == "uci":
                name = f"Pawnstar PUCT-{simulations}" if simulations > 0 else "Pawnstar medium"
                print(
                    f"id name {name}\n"
                    f"id author koboshchan\n"
                    f"option name Simulations type spin default {simulations} min 0 max 1024\n"
                    f"option name LeafBatch type spin default {leaf_batch} min 1 max 16\n"
                    f"uciok",
                    flush=True,
                )
            elif command == "isready":
                print("readyok", flush=True)
            elif command == "ucinewgame":
                board = chess.Board()
            elif command.startswith("setoption "):
                parts = command.split()
                if "name" in parts and "value" in parts:
                    ni = parts.index("name") + 1
                    vi = parts.index("value")
                    opt_name = " ".join(parts[ni:vi]).strip().lower()
                    opt_val = " ".join(parts[vi+1:]).strip()
                    if opt_name == "simulations":
                        simulations = max(0, int(opt_val))
                    elif opt_name == "leafbatch":
                        leaf_batch = max(1, min(16, int(opt_val)))
            elif command.startswith("position "):
                board = parse_position(command)
            elif command.startswith("go"):
                start = time.perf_counter()
                if not any(board.legal_moves):
                    print("bestmove 0000", flush=True)
                    continue
                if simulations > 0:
                    move, win_prob, evals = puct_choose_move(
                        board,
                        backend.evaluate,
                        simulations=simulations,
                        c_puct=c_puct,
                        fpu_reduction=fpu_reduction,
                        evaluate_batch=backend.evaluate_batch if leaf_batch > 1 else None,
                        leaf_batch=leaf_batch,
                    )
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    if move is not None:
                        cp = _winprob_to_cp(win_prob)
                        print(
                            f"info score cp {cp} nodes {evals} time {int(elapsed_ms)} pv {move.uci()}",
                            flush=True,
                        )
                else:
                    logits, value_logit = backend.evaluate(board)
                    move = choose_move(board, logits, value_logit)
                    elapsed_ms = (time.perf_counter() - start) * 1000
                print(f"move_ms={elapsed_ms:.1f}", file=sys.stderr, flush=True)
                print("bestmove " + (move.uci() if move else "0000"), flush=True)
            elif command == "quit":
                return
        except Exception as exc:
            print(f"engine error: {exc}", file=sys.stderr, flush=True)
            raise


if __name__ == "__main__":
    main()
