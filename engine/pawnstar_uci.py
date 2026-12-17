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
_LUT_MAX = 4096
_SQRT_LUT = tuple(math.sqrt(max(1, v)) for v in range(_LUT_MAX))
_INV_1PV_LUT = tuple(1.0 / (1 + v) for v in range(_LUT_MAX))


def canonical_board_key(board):
    """O(1) bitboard key in 1-to-1 correspondence with canonical 69-token encoding."""
    turn = board.turn
    cr = board.castling_rights
    ep = board.ep_square
    ep_file = -1 if ep is None else (ep & 7)
    if turn == chess.WHITE:
        cr_bits = (
            (1 if (cr & chess.BB_H1) else 0)
            | (2 if (cr & chess.BB_A1) else 0)
            | (4 if (cr & chess.BB_H8) else 0)
            | (8 if (cr & chess.BB_A8) else 0)
        )
        return (
            board.occupied_co[chess.WHITE],
            board.occupied_co[chess.BLACK],
            board.pawns,
            board.knights,
            board.bishops,
            board.rooks,
            board.queens,
            board.kings,
            cr_bits,
            ep_file,
        )
    fv = chess.flip_vertical
    cr_bits = (
        (1 if (cr & chess.BB_H8) else 0)
        | (2 if (cr & chess.BB_A8) else 0)
        | (4 if (cr & chess.BB_H1) else 0)
        | (8 if (cr & chess.BB_A1) else 0)
    )
    return (
        fv(board.occupied_co[chess.BLACK]),
        fv(board.occupied_co[chess.WHITE]),
        fv(board.pawns),
        fv(board.knights),
        fv(board.bishops),
        fv(board.rooks),
        fv(board.queens),
        fv(board.kings),
        cr_bits,
        ep_file,
    )


def tokens_into(board, out, row=0):
    """Fill row `row` of int64/uint8 buffer `out` (shape [N, 69]) using fast 1D slice indexing."""
    r = out[row]
    r[:64] = 1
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
            r[(lsb.bit_length() - 1) ^ xor] = pt
            u ^= lsb
        t = bb & them
        while t:
            lsb = t & -t
            r[(lsb.bit_length() - 1) ^ xor] = pt + 6
            t ^= lsb
    cr = board.castling_rights
    if turn == chess.WHITE:
        r[64] = 15 if (cr & chess.BB_H1) else 14
        r[65] = 15 if (cr & chess.BB_A1) else 14
        r[66] = 15 if (cr & chess.BB_H8) else 14
        r[67] = 15 if (cr & chess.BB_A8) else 14
    else:
        r[64] = 15 if (cr & chess.BB_H8) else 14
        r[65] = 15 if (cr & chess.BB_A8) else 14
        r[66] = 15 if (cr & chess.BB_H1) else 14
        r[67] = 15 if (cr & chess.BB_A1) else 14
    ep = board.ep_square
    r[68] = 16 if ep is None else 17 + (ep & 7)
    return out


def tokens_for(board):
    t = np.empty((1, 69), dtype=np.int64)
    return tokens_into(board, t, 0)


def policy_id(move, black):
    lut = _MOVE_ID_BLACK if black else _MOVE_ID_WHITE
    return lut[(move.from_square, move.to_square, move.promotion)]


def parse_position(command, prev_board=None, prev_parts=None):
    parts = command.split()
    if len(parts) < 2:
        raise ValueError("position missing board")
    if prev_board is not None and prev_parts is not None and len(parts) >= len(prev_parts):
        if parts[:len(prev_parts)] == prev_parts:
            start_moves_at = len(prev_parts)
            if start_moves_at == len(parts):
                return prev_board, parts
            new_moves = None
            if "moves" in prev_parts:
                new_moves = parts[start_moves_at:]
            elif parts[start_moves_at] == "moves":
                new_moves = parts[start_moves_at + 1:]
            if new_moves is not None:
                pushed = 0
                try:
                    for move in new_moves:
                        prev_board.push_uci(move)
                        pushed += 1
                except Exception:
                    for _ in range(pushed):
                        prev_board.pop()
                    raise
                return prev_board, parts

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
    if prev_parts is not None:
        return board, parts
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


def _draw_or_rep_penalty(board, winning, losing, has_legal):
    if not has_legal:
        # Stalemate (caller already ruled out checkmate or only calls when not check)
        return -25.0 if winning else (8.0 if losing else -2.0)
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


def choose_move(board, logits, value_logit=None):
    """Select legal move (0-search) with value-aware repetition, stalemate, and mate-in-1 handling.

    Uses bitboard `gives_check` + descending raw-logit alpha pruning to skip ~95% of board.push/pop
    calls while producing 100% bit-exact move parity with exhaustive scanning.
    """
    legal = list(board.legal_moves)
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]
    lut = _MOVE_ID_BLACK if board.turn == chess.BLACK else _MOVE_ID_WHITE
    win_prob = 0.5 if value_logit is None else _sigmoid(value_logit)
    mat = material_diff(board)
    winning = (win_prob >= 0.55) or (mat >= 2 and win_prob >= 0.45)
    losing = (win_prob <= 0.30) and (mat <= -2)

    best_move, best_score, best_idx = None, -1e18, 10**9
    unevaluated = []
    for idx, move in enumerate(legal):
        raw = float(logits[lut[(move.from_square, move.to_square, move.promotion)]])
        if board.gives_check(move):
            board.push(move)
            try:
                has_legal = any(board.legal_moves)
                if not has_legal:
                    score = raw + 1000.0
                else:
                    score = raw + _draw_or_rep_penalty(board, winning, losing, True)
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
            has_legal = any(board.legal_moves)
            score = raw + _draw_or_rep_penalty(board, winning, losing, has_legal)
        finally:
            board.pop()
        if score > best_score or (score == best_score and idx < best_idx):
            best_score, best_idx, best_move = score, idx, move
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
        vis = self.visits
        parent_q = self.total / vis if vis else 0.5
        fpu = max(0.0, parent_q - fpu_reduction) if fpu_reduction is not None else 0.5
        c_scale = c_puct * (_SQRT_LUT[vis] if vis < _LUT_MAX else math.sqrt(vis))
        best_move, best_child, best_score = None, None, -1e9
        for move, child in self.children.items():
            v = child.visits
            if v:
                q = 1.0 - child.total / v
                term = child.term
                if term is not _UNSET and term is not None:
                    sc = q
                else:
                    inv = _INV_1PV_LUT[v] if v < _LUT_MAX else (1.0 / (1 + v))
                    sc = q + c_scale * child.prior * inv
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


def _expand_for_color(node, legal, is_black, logits):
    if not legal:
        node.children = {}
        return
    lut = _MOVE_ID_BLACK if is_black else _MOVE_ID_WHITE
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


def _expand(node, board, logits, legal=None):
    if legal is None:
        legal = list(board.legal_moves)
    _expand_for_color(node, legal, board.turn == chess.BLACK, logits)


def _clinch_plan(children, remaining, max_batch):
    """Exact mathematical clinch check: if the top non-draw child already has strictly more visits
    than (second_highest_visits + remaining), no move can ever catch it.
    """
    best_non_draw = None
    best_v = -1
    second_v = -1
    for child in children.values():
        v = child.visits
        if child.term != 0.5 and v > best_v:
            if best_v > second_v:
                second_v = best_v
            best_v = v
            best_non_draw = child
        elif v > second_v:
            second_v = v
    if best_non_draw is None or best_v <= 0:
        return False, min(max_batch, remaining)
    gap = second_v + remaining - best_v
    if gap < 0:
        return True, 0
    next_batch = min(max_batch, remaining)
    if max_batch > 2:
        min_to_clinch = (gap // 2) + 1
        if min_to_clinch <= 2 and min_to_clinch < next_batch and best_v >= max(6, second_v * 3):
            next_batch = min_to_clinch
    return False, next_batch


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
    early_stop=True,
    backend=None,
):
    """Self-contained PUCT search matching Pawnstar's benchmarked search.

    Supports virtual-loss leaf batching, zero-copy leaf extraction with inline cache hits,
    and mathematically exact inevitable-winner early stopping. Returns (best_move, root_win_prob, eval_count).
    """
    legal = list(board.legal_moves)
    if not legal:
        return None, 0.5, 0
    if len(legal) == 1:
        return legal[0], 0.5, 0

    # Immediate mate-in-1 safeguard: filter with O(1) bitboard gives_check before pushing!
    for move in legal:
        if not board.gives_check(move):
            continue
        board.push(move)
        try:
            if not any(board.legal_moves):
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

    if leaf_batch <= 1 or (evaluate_batch is None and backend is None):
        for sim in range(simulations):
            if early_stop and sim > 0:
                clinched, _ = _clinch_plan(root.children, simulations - sim, 1)
                if clinched:
                    break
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
    elif backend is not None:
        # Zero-board.copy leaf extraction with inline O(1) bitboard cache hits
        sims_done = 0
        if backend._batch_buf.shape[0] < leaf_batch:
            backend._batch_buf = np.empty((leaf_batch, 69), dtype=backend._batch_buf.dtype)
        while sims_done < simulations:
            remaining = simulations - sims_done
            if early_stop and sims_done > 0:
                clinched, step_batch = _clinch_plan(root.children, remaining, leaf_batch)
                if clinched:
                    break
            else:
                step_batch = min(leaf_batch, remaining)
            sims_done += step_batch

            miss_keys = []
            miss_key_to_slot = {}
            batch_leaves = []   # (is_hit, payload, leaf_legal, is_black, node, path) in discovery order
            eval_node_map = set()
            dup_paths = []      # (nid, path)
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
                        nid = id(node)
                        if nid in eval_node_map:
                            _apply_vloss(path)
                            vloss_paths.append(path)
                            dup_paths.append((nid, path))
                        else:
                            if leaf_legal is None:
                                leaf_legal = list(board.legal_moves)
                            key = canonical_board_key(board)
                            cached = backend._cache.get(key)
                            _apply_vloss(path)
                            vloss_paths.append(path)
                            eval_node_map.add(nid)
                            if cached is not None:
                                batch_leaves.append((True, cached, leaf_legal, board.turn == chess.BLACK, node, path))
                            else:
                                slot = miss_key_to_slot.get(key)
                                if slot is None:
                                    slot = len(miss_keys)
                                    miss_key_to_slot[key] = slot
                                    miss_keys.append(key)
                                    if backend._batch_buf.shape[0] <= slot:
                                        backend._batch_buf = np.resize(backend._batch_buf, (slot + 8, 69))
                                    tokens_into(board, backend._batch_buf, slot)
                                batch_leaves.append((False, slot, leaf_legal, board.turn == chess.BLACK, node, path))
                finally:
                    for _k in range(pushed):
                        board.pop()

            if batch_leaves:
                batch_logits, batch_vals = None, None
                if miss_keys:
                    try:
                        batch_logits, batch_vals = backend._run_tokens_raw(backend._batch_buf[:len(miss_keys)])
                    except Exception:
                        for p in vloss_paths:
                            _revert_vloss(p)
                        raise
                for p in vloss_paths:
                    _revert_vloss(p)
                eval_count += len(miss_keys)
                slot_vals = None
                if miss_keys:
                    slot_vals = [0.5] * len(miss_keys)
                    for slot, key in enumerate(miss_keys):
                        v_raw = None if batch_vals is None else float(batch_vals[slot])
                        backend._cache.put(key, batch_logits[slot], v_raw)
                        slot_vals[slot] = 0.5 if v_raw is None else _sigmoid(v_raw)
                val_by_nid = {}
                for is_hit, payload, leaf_legal, is_black, node, path in batch_leaves:
                    if is_hit:
                        row, v_raw = payload
                        val = 0.5 if v_raw is None else _sigmoid(v_raw)
                    else:
                        row = batch_logits[payload]
                        val = slot_vals[payload]
                    if not node.children:
                        _expand_for_color(node, leaf_legal, is_black, row)
                    val_by_nid[id(node)] = val
                    _backup(path, val)
                for nid, path in dup_paths:
                    _backup(path, val_by_nid[nid])
    else:
        sims_done = 0
        while sims_done < simulations:
            remaining = simulations - sims_done
            if early_stop and sims_done > 0:
                clinched, step_batch = _clinch_plan(root.children, remaining, leaf_batch)
                if clinched:
                    break
            else:
                step_batch = min(leaf_batch, remaining)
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
        self._tok_buf = np.empty((1, 69), dtype=np.uint8)
        self._batch_buf = np.empty((max(8, int(leaf_batch)), 69), dtype=np.uint8)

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

    def _run_tokens_raw(self, toks):
        if self._cg is not None:
            return self._cg.evaluate_tokens(toks)
        torch = self.torch
        arr = toks if toks.dtype == np.int64 else toks.astype(np.int64)
        tokens = torch.from_numpy(arr).to(self.device, non_blocking=False)
        with torch.inference_mode():
            logits, value = self.model(tokens)
        return logits.float().cpu().numpy(), value.reshape(-1).float().cpu().numpy()

    def evaluate(self, board):
        key = canonical_board_key(board)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        toks = tokens_into(board, self._tok_buf, 0)
        pol, val = self._run_tokens_raw(toks)
        res = (pol[0], float(val[0]))
        self._cache.put(key, res[0], res[1])
        return res

    def evaluate_batch(self, boards):
        n = len(boards)
        if n == 0:
            return np.empty((0, 1968), dtype=np.float32), np.empty((0,), dtype=np.float32)
        if self._batch_buf.shape[0] < n:
            self._batch_buf = np.empty((n, 69), dtype=self._batch_buf.dtype)
        out_pol = np.empty((n, 1968), dtype=np.float32)
        out_val = np.empty((n,), dtype=np.float32)
        miss_keys = []
        miss_pos = {}
        for i, b in enumerate(boards):
            key = canonical_board_key(b)
            cached = self._cache.get(key)
            if cached is not None:
                out_pol[i] = cached[0]
                out_val[i] = cached[1]
            elif key in miss_pos:
                miss_pos[key].append(i)
            else:
                slot = len(miss_keys)
                miss_pos[key] = [i]
                miss_keys.append(key)
                tokens_into(b, self._batch_buf, slot)
        if miss_keys:
            pol, val = self._run_tokens_raw(self._batch_buf[:len(miss_keys)])
            for j, key in enumerate(miss_keys):
                p_row = pol[j]
                v_num = float(val[j])
                self._cache.put(key, p_row, v_num)
                for orig_i in miss_pos[key]:
                    out_pol[orig_i] = p_row
                    out_val[orig_i] = v_num
        return out_pol, out_val


class _OnnxBackend:
    def __init__(self, model_path, device_pref="auto", threads=2, cache_size=8192, opt_level=None, simulations=0):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = True
        if int(simulations) <= 0:
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            try:
                opts.add_session_config_entry("session.intra_op.allow_spinning", "1")
            except Exception:
                pass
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

    def _run_tokens_raw(self, toks):
        sub = np.ascontiguousarray(toks, dtype=np.int64)
        outs = self.session.run(self.run_outputs, {"tokens": sub})
        pol = outs[0]
        vals = outs[1].reshape(-1) if self.has_value else None
        return pol, vals

    def evaluate(self, board):
        key = canonical_board_key(board)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        toks = tokens_into(board, self._tok_buf, 0)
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
        miss_keys = []
        miss_pos = {}
        for i, b in enumerate(boards):
            key = canonical_board_key(b)
            cached = self._cache.get(key)
            if cached is not None:
                out_pol[i] = cached[0]
                if out_val is not None:
                    out_val[i] = cached[1]
            elif key in miss_pos:
                miss_pos[key].append(i)
            else:
                slot = len(miss_keys)
                miss_pos[key] = [i]
                miss_keys.append(key)
                tokens_into(b, self._batch_buf, slot)
        if miss_keys:
            pol, vals = self._run_tokens_raw(self._batch_buf[:len(miss_keys)])
            for j, key in enumerate(miss_keys):
                p_row = pol[j]
                v_num = float(vals[j]) if vals is not None else None
                self._cache.put(key, p_row, v_num)
                for orig_i in miss_pos[key]:
                    out_pol[orig_i] = p_row
                    if out_val is not None:
                        out_val[orig_i] = v_num
        return out_pol, out_val


def load_backend(model_path, device_pref="auto", threads=2, leaf_batch=4, cache_size=None, simulations=0):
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
    return _OnnxBackend(
        model_path,
        device_pref=device_pref,
        threads=threads,
        cache_size=cache_size,
        simulations=simulations,
    )


def main():
    threads = int(os.environ.get("PAWNSTAR_THREADS", "2"))
    device_pref = os.environ.get("PAWNSTAR_DEVICE", "auto").strip().lower()
    simulations = int(os.environ.get("PAWNSTAR_SIMS", "0"))
    c_puct = float(os.environ.get("PAWNSTAR_CPUCT", "1.5"))
    fpu_reduction = float(os.environ.get("PAWNSTAR_FPU", "0.10"))
    leaf_batch = int(os.environ.get("PAWNSTAR_LEAF_BATCH", "4"))
    model = os.environ.get("PAWNSTAR_MODEL", str(Path(__file__).resolve().parents[1] / "models" / "medium.onnx"))

    start = time.perf_counter()
    backend = load_backend(
        model,
        device_pref=device_pref,
        threads=threads,
        leaf_batch=leaf_batch,
        simulations=simulations,
    )
    init_ms = (time.perf_counter() - start) * 1000
    print(
        f"model_init_ms={init_ms:.1f} backend={backend.provider_desc} sims={simulations} "
        f"leaf_batch={leaf_batch} fpu={fpu_reduction}",
        file=sys.stderr,
        flush=True,
    )

    board = chess.Board()
    prev_pos_parts = None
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
                prev_pos_parts = None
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
                if prev_pos_parts is not None:
                    board, prev_pos_parts = parse_position(command, prev_board=board, prev_parts=prev_pos_parts)
                else:
                    board = parse_position(command)
                    prev_pos_parts = command.split()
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
                        early_stop=True,
                        backend=backend if leaf_batch > 1 else None,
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
