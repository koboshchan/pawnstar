#!/usr/bin/env python3
"""Pawnstar UCI engine (PyTorch CUDA/CPU or ONNX Runtime) with optional PUCT search.

Orthodox chess only. Self-contained serving module (zero training.rl imports).
"""
from collections import OrderedDict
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

# Fast lookup tables for canonical move IDs keyed by (from_sq, to_sq, promotion)
_MOVE_ID_BY_TUPLE = {}
_MOVE_ID_WHITE = {}
_MOVE_ID_BLACK = {}
for _uci, _mid in MOVE_ID.items():
    _m = chess.Move.from_uci(_uci)
    _MOVE_ID_BY_TUPLE[(_m.from_square, _m.to_square, _m.promotion)] = _mid
    _MOVE_ID_WHITE[(_m.from_square, _m.to_square, _m.promotion)] = _mid
    _MOVE_ID_BLACK[(_m.from_square ^ 56, _m.to_square ^ 56, _m.promotion)] = _mid

_UNSET = object()


def tokens_into(board, out, row=0):
    """Fill row `row` of int64 buffer `out` (shape [N, 69]) with canonical tokens without mirroring Board."""
    out[row, :64] = 1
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
            out[row, (lsb.bit_length() - 1) ^ xor] = pt
            u ^= lsb
        t = bb & them
        while t:
            lsb = t & -t
            out[row, (lsb.bit_length() - 1) ^ xor] = pt + 6
            t ^= lsb
    cr = board.castling_rights
    if turn == chess.WHITE:
        out[row, 64] = 15 if (cr & chess.BB_H1) else 14
        out[row, 65] = 15 if (cr & chess.BB_A1) else 14
        out[row, 66] = 15 if (cr & chess.BB_H8) else 14
        out[row, 67] = 15 if (cr & chess.BB_A8) else 14
    else:
        out[row, 64] = 15 if (cr & chess.BB_H8) else 14
        out[row, 65] = 15 if (cr & chess.BB_A8) else 14
        out[row, 66] = 15 if (cr & chess.BB_H1) else 14
        out[row, 67] = 15 if (cr & chess.BB_A1) else 14
    ep = board.ep_square
    out[row, 68] = 16 if ep is None else 17 + (ep & 7)
    return out


def tokens_for(board):
    t = np.empty((1, 69), dtype=np.int64)
    return tokens_into(board, t, 0)


def policy_id(move, black):
    lut = _MOVE_ID_BLACK if black else _MOVE_ID_WHITE
    return lut[(move.from_square, move.to_square, move.promotion)]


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
    occ_us = board.occupied_co[us]
    occ_them = board.occupied_co[not us]
    return (
        ((board.pawns & occ_us).bit_count() - (board.pawns & occ_them).bit_count())
        + 3 * ((board.knights & occ_us).bit_count() - (board.knights & occ_them).bit_count())
        + 3 * ((board.bishops & occ_us).bit_count() - (board.bishops & occ_them).bit_count())
        + 5 * ((board.rooks & occ_us).bit_count() - (board.rooks & occ_them).bit_count())
        + 9 * ((board.queens & occ_us).bit_count() - (board.queens & occ_them).bit_count())
    )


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
    lut = _MOVE_ID_BLACK if board.turn == chess.BLACK else _MOVE_ID_WHITE
    win_prob = 0.5 if value_logit is None else _sigmoid(value_logit)
    mat = material_diff(board)
    winning = (win_prob >= 0.55) or (mat >= 2 and win_prob >= 0.45)
    losing = (win_prob <= 0.30) and (mat <= -2)

    best_move, best_score = None, -1e18
    for move in legal:
        score = float(logits[lut[(move.from_square, move.to_square, move.promotion)]])
        board.push(move)
        try:
            has_legal = any(board.legal_moves)
            if not has_legal:
                if board.is_check():
                    score += 1000.0
                else:
                    # Stalemate
                    if winning:
                        score -= 25.0
                    elif losing:
                        score += 8.0
                    else:
                        score -= 2.0
            else:
                hm = board.halfmove_clock
                stack_len = len(board.move_stack)
                is_draw_now = False
                if not (board.pawns | board.rooks | board.queens) and board.is_insufficient_material():
                    is_draw_now = True
                elif hm >= 99 and (hm >= 100 or board.can_claim_fifty_moves()):
                    is_draw_now = True
                elif hm >= 7 and stack_len >= 7 and (board.is_repetition(3) or board.can_claim_threefold_repetition()):
                    is_draw_now = True

                is_rep2 = (not is_draw_now) and hm >= 4 and stack_len >= 4 and board.is_repetition(2)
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
        c_scale = c_puct * math.sqrt(max(1, self.visits))
        best_move, best_child, best_score = None, None, -1e9
        for move, child in self.children.items():
            v = child.visits
            if v:
                q = 1.0 - child.total / v
                term = child.term
                if term is not _UNSET and term is not None:
                    sc = q
                else:
                    sc = q + c_scale * child.prior / (1 + v)
            else:
                sc = fpu + c_scale * child.prior
            if sc > best_score:
                best_score = sc
                best_move = move
                best_child = child
        return best_move, best_child


def _terminal_value(board, legal=None):
    """Exact match for board.outcome(claim_draw=True), avoiding redundant move generation & repetition scans."""
    if legal is None:
        has_legal = any(board.legal_moves)
    else:
        has_legal = bool(legal)
    if not has_legal:
        return 0.0 if board.is_check() else 0.5
    if not (board.pawns | board.rooks | board.queens) and board.is_insufficient_material():
        return 0.5
    hm = board.halfmove_clock
    if hm >= 99:
        if hm >= 100 or board.can_claim_fifty_moves():
            return 0.5
    if hm >= 7 and len(board.move_stack) >= 7:
        if board.is_repetition(3) or board.can_claim_threefold_repetition():
            return 0.5
    return None


def _expand(node, board, logits, legal=None):
    if legal is None:
        legal = list(board.legal_moves)
    if not legal:
        node.children = {}
        return
    lut = _MOVE_ID_BLACK if board.turn == chess.BLACK else _MOVE_ID_WHITE
    ids = [lut[(m.from_square, m.to_square, m.promotion)] for m in legal]
    x = np.asarray(logits[ids], dtype=np.float64)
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
    for CUDA Graph GPU and ONNX CPU acceleration. Returns (best_move, root_win_prob, eval_count).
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
            if board.is_check() and not any(board.legal_moves):
                return move, 1.0, 0
        finally:
            board.pop()

    logits, value_logit = evaluate(board)
    eval_count = 1
    raw_win_prob = 0.5 if value_logit is None else _sigmoid(value_logit)

    root = _PuctNode(1.0)
    _expand(root, board, logits, legal=legal)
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
                leaf_legal = None
                if term is _UNSET:
                    leaf_legal = list(board.legal_moves)
                    term = _terminal_value(board, legal=leaf_legal)
                    node.term = term
                if term is not None:
                    _backup(path, term)
                else:
                    leaf_logits, leaf_val = evaluate(board)
                    eval_count += 1
                    _expand(node, board, leaf_logits, legal=leaf_legal)
                    _backup(path, 0.5 if leaf_val is None else _sigmoid(leaf_val))
            finally:
                for _k in range(pushed):
                    board.pop()
    else:
        sims_done = 0
        while sims_done < simulations:
            step_batch = min(leaf_batch, simulations - sims_done)
            sims_done += step_batch
            pending_eval = []  # (board_copy, leaf_legal, node, path)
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
                    leaf_legal = None
                    if term is _UNSET:
                        leaf_legal = list(board.legal_moves)
                        term = _terminal_value(board, legal=leaf_legal)
                        node.term = term
                    if term is not None:
                        _backup(path, term)
                    else:
                        _apply_vloss(path)
                        vloss_paths.append(path)
                        nid = id(node)
                        if nid not in eval_map:
                            eval_map[nid] = len(pending_eval)
                            pending_eval.append((board.copy(stack=False), leaf_legal, node, path))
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
                for idx, (b_copy, leaf_legal, node, path) in enumerate(pending_eval):
                    _expand(node, b_copy, batch_logits[idx], legal=leaf_legal)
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


class _EvalCache:
    """LRU cache keyed by canonical 69-token bytes for bit-exact NN evaluation reuse."""

    def __init__(self, max_entries=8192):
        self.max_entries = max(0, int(max_entries))
        self._store = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key):
        if self.max_entries <= 0:
            return None
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
            self.hits += 1
        return val

    def put(self, key, logits, value):
        if self.max_entries <= 0:
            return
        self.misses += 1
        self._store[key] = (logits, value)
        self._store.move_to_end(key)
        if len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self):
        self._store.clear()


class _TorchBackend:
    def __init__(self, model_path, device_pref="auto", threads=2, leaf_batch=4, cache_size=8192, dtype_pref=None):
        import torch
        from training.model import Config, PolicyValue
        from training.fast_cuda import FastPolicyValue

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
        self._cache = _EvalCache(cache_size)
        self._tok_buf = np.empty((1, 69), dtype=np.int64)
        self._batch_buf = np.empty((max(1, int(leaf_batch)), 69), dtype=np.int64)

        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        model_cpu = PolicyValue(Config(**ckpt["config"])).eval()
        model_cpu.load_state_dict(ckpt.get("ema", ckpt["model"]))

        pref = (dtype_pref or os.environ.get("PAWNSTAR_DTYPE", "fp16")).strip().lower()
        cuda_dtype = torch.float16 if pref == "fp16" else torch.bfloat16
        dtype_tag = "fp16" if cuda_dtype == torch.float16 else "bf16"

        if self.device.type == "cuda":
            try:
                from training.fast_cuda import CudaGraphEngine
                prewarm = tuple(sorted({1, max(1, int(leaf_batch))}))
                self._cg = CudaGraphEngine(
                    model_cpu,
                    self.device,
                    buckets=(1, 2, 4, 8, 16),
                    prewarm=prewarm,
                    dtype=cuda_dtype,
                )
                self.model = None
                self.provider_desc = f"torch:cuda-{dtype_tag}-cudagraph"
                return
            except Exception:
                self._cg = None

        if self.device.type == "cpu":
            self.model = FastPolicyValue(model_cpu, dtype=torch.float32).eval().requires_grad_(False)
            self.provider_desc = "torch:cpu-fast-fp32"
        else:
            self.model = FastPolicyValue(model_cpu, dtype=cuda_dtype).to(self.device).eval().requires_grad_(False)
            self.provider_desc = f"torch:{self.device.type}-{dtype_tag}"
        dummy = torch.ones((1, 69), dtype=torch.long, device=self.device)
        with torch.inference_mode():
            self.model(dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _run_tokens(self, toks):
        if self._cg is not None:
            return self._cg.evaluate_tokens(toks)
        torch = self.torch
        tokens = torch.from_numpy(toks).to(self.device, non_blocking=False)
        with torch.inference_mode():
            logits, value = self.model(tokens)
        return logits.float().cpu().numpy(), value.reshape(-1).float().cpu().numpy()

    def evaluate(self, board):
        toks = tokens_into(board, self._tok_buf, 0)
        key = toks.tobytes()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        pol, val = self._run_tokens(toks)
        res = (pol[0], float(val[0]))
        self._cache.put(key, res[0], res[1])
        return res

    def evaluate_batch(self, boards):
        n = len(boards)
        if n == 0:
            return np.empty((0, 1968), dtype=np.float32), np.empty((0,), dtype=np.float32)
        if self._batch_buf.shape[0] < n:
            self._batch_buf = np.empty((n, 69), dtype=np.int64)
        out_pol = np.empty((n, 1968), dtype=np.float32)
        out_val = np.empty((n,), dtype=np.float32)
        miss_indices = []
        miss_keys = []
        miss_pos = {}
        for i, b in enumerate(boards):
            tokens_into(b, self._batch_buf, i)
            key = self._batch_buf[i].tobytes()
            cached = self._cache.get(key)
            if cached is not None:
                out_pol[i] = cached[0]
                out_val[i] = cached[1]
            elif key in miss_pos:
                miss_pos[key].append(i)
            else:
                miss_pos[key] = [i]
                miss_indices.append(i)
                miss_keys.append(key)
        if miss_indices:
            sub = self._batch_buf[miss_indices] if len(miss_indices) < n else self._batch_buf[:n]
            pol, val = self._run_tokens(sub)
            for j, key in enumerate(miss_keys):
                p_row = pol[j]
                v_num = float(val[j])
                self._cache.put(key, p_row, v_num)
                for orig_i in miss_pos[key]:
                    out_pol[orig_i] = p_row
                    out_val[orig_i] = v_num
        return out_pol, out_val


class _OnnxBackend:
    def __init__(self, model_path, device_pref="auto", threads=2, cache_size=8192, opt_level=None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = True
        opt_pref = (opt_level or os.environ.get("PAWNSTAR_ORT_OPT", "all")).strip().lower()
        opt_map = {
            "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        }
        opts.graph_optimization_level = opt_map.get(opt_pref, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        avail = ort.get_available_providers()
        if device_pref in ("auto", "cuda") and "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        out_names = [o.name for o in self.session.get_outputs()]
        self.has_value = "value" in out_names
        self.run_outputs = ["policy", "value"] if self.has_value else ["policy"]
        self.provider_desc = f"{','.join(self.session.get_providers())}(opt={opt_pref})"
        self._cache = _EvalCache(cache_size)
        self._tok_buf = np.empty((1, 69), dtype=np.int64)
        self._batch_buf = np.empty((8, 69), dtype=np.int64)

    def evaluate(self, board):
        toks = tokens_into(board, self._tok_buf, 0)
        key = toks.tobytes()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        outs = self.session.run(self.run_outputs, {"tokens": toks})
        logits = outs[0].reshape(-1)
        val = float(outs[1].reshape(-1)[0]) if self.has_value else None
        self._cache.put(key, logits, val)
        return logits, val

    def evaluate_batch(self, boards):
        n = len(boards)
        if n == 0:
            return np.empty((0, 1968), dtype=np.float32), (np.empty((0,), dtype=np.float32) if self.has_value else None)
        if self._batch_buf.shape[0] < n:
            self._batch_buf = np.empty((n, 69), dtype=np.int64)
        out_pol = np.empty((n, 1968), dtype=np.float32)
        out_val = np.empty((n,), dtype=np.float32) if self.has_value else None
        miss_indices = []
        miss_keys = []
        miss_pos = {}
        for i, b in enumerate(boards):
            tokens_into(b, self._batch_buf, i)
            key = self._batch_buf[i].tobytes()
            cached = self._cache.get(key)
            if cached is not None:
                out_pol[i] = cached[0]
                if out_val is not None:
                    out_val[i] = cached[1]
            elif key in miss_pos:
                miss_pos[key].append(i)
            else:
                miss_pos[key] = [i]
                miss_indices.append(i)
                miss_keys.append(key)
        if miss_indices:
            sub = self._batch_buf[miss_indices] if len(miss_indices) < n else self._batch_buf[:n]
            outs = self.session.run(self.run_outputs, {"tokens": sub})
            pol = outs[0]
            vals = outs[1].reshape(-1) if self.has_value else None
            for j, key in enumerate(miss_keys):
                p_row = pol[j]
                v_num = float(vals[j]) if vals is not None else None
                self._cache.put(key, p_row, v_num)
                for orig_i in miss_pos[key]:
                    out_pol[orig_i] = p_row
                    if out_val is not None:
                        out_val[orig_i] = v_num
        return out_pol, out_val


def load_backend(model_path, device_pref="auto", threads=2, leaf_batch=4, cache_size=None):
    if cache_size is None:
        cache_size = int(os.environ.get("PAWNSTAR_CACHE_SIZE", "8192"))
    if str(model_path).lower().endswith(".pt"):
        return _TorchBackend(
            model_path,
            device_pref=device_pref,
            threads=threads,
            leaf_batch=leaf_batch,
            cache_size=cache_size,
        )
    return _OnnxBackend(model_path, device_pref=device_pref, threads=threads, cache_size=cache_size)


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
