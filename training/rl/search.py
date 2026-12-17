"""Fast PUCT search with batched leaves, proper FPU, push/pop traversal, and cached leaf terminals.

All values are side-to-move win probabilities, including draws at 0.5.
Uses python-chess for all legality, repetition, castling and promotion rules.
"""
from collections import OrderedDict
import math
import chess
import numpy as np
import torch
from training.fast_cuda import CudaGraphEngine
from training.play import encode_board, legal_ids

_UNSET = object()
_LUT_MAX = 4096
_SQRT_LUT = tuple(math.sqrt(max(1, v)) for v in range(_LUT_MAX))
_INV_1PV_LUT = tuple(1.0 / (1 + v) for v in range(_LUT_MAX))


def canonical_board_key(board: chess.Board) -> tuple:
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


def encode_board_into(board: chess.Board, out_row: np.ndarray) -> np.ndarray:
    """Write 69 canonical tokens directly into a 1D slice `out_row` with zero allocation."""
    out_row[:64] = 1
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
            out_row[(lsb.bit_length() - 1) ^ xor] = pt
            u ^= lsb
        t = bb & them
        while t:
            lsb = t & -t
            out_row[(lsb.bit_length() - 1) ^ xor] = pt + 6
            t ^= lsb
    cr = board.castling_rights
    if turn == chess.WHITE:
        out_row[64] = 15 if (cr & chess.BB_H1) else 14
        out_row[65] = 15 if (cr & chess.BB_A1) else 14
        out_row[66] = 15 if (cr & chess.BB_H8) else 14
        out_row[67] = 15 if (cr & chess.BB_A8) else 14
    else:
        out_row[64] = 15 if (cr & chess.BB_H8) else 14
        out_row[65] = 15 if (cr & chess.BB_A8) else 14
        out_row[66] = 15 if (cr & chess.BB_H1) else 14
        out_row[67] = 15 if (cr & chess.BB_A1) else 14
    ep = board.ep_square
    out_row[68] = 16 if ep is None else 17 + (ep & 7)
    return out_row


def terminal_value(board, legal=None):
    has_legal = any(board.legal_moves) if legal is None else bool(legal)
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


class Node:
    __slots__ = ("prior", "visits", "total", "children", "_term")

    def __init__(self, prior=1., visits=0, total=0., children=None, _term=_UNSET):
        self.prior = float(prior)
        self.visits = int(visits)
        self.total = float(total)
        self.children = {} if children is None else children
        self._term = _term

    def select(self, c_puct, fpu_reduction=0.10):
        # A child's mean is in the opponent's perspective.
        vis = self.visits
        parent_q = self.total / vis if vis else .5
        fpu = max(0.0, parent_q - fpu_reduction) if fpu_reduction is not None else .5
        c_scale = c_puct * (_SQRT_LUT[vis] if vis < _LUT_MAX else math.sqrt(vis))
        best_move, best_child, best_score = None, None, -1e9
        for move, child in self.children.items():
            v = child.visits
            if v:
                q = 1.0 - child.total / v
                t = child._term
                if t is not _UNSET and t is not None:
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


def backup(path, value):
    for node in reversed(path):
        node.visits += 1
        node.total += value
        value = 1.0 - value


def _priors_from_logits(row: np.ndarray, legal) -> np.ndarray:
    if not legal:
        return np.empty(0, dtype=np.float64)
    ids = [i for _, i in legal]
    x = row[ids]
    x = x - x.max()
    prior = np.exp(x).astype(np.float64)
    prior /= prior.sum()
    return prior


class Network:
    def __init__(self, model, device="cpu", batch_size=256, use_cuda_graph=True, cache_size=16384):
        self.model = model
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.cache_size = max(0, int(cache_size))
        self._cache = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0
        self._tok_buf = np.ones((max(64, batch_size), 69), dtype=np.uint8)
        self._cg = None
        if use_cuda_graph and self.device.type == "cuda" and torch.cuda.is_available():
            try:
                self._cg = CudaGraphEngine(model, self.device, prewarm=(1,))
            except Exception:
                self._cg = None

    def clear_cache(self):
        self._cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0

    def _cache_get(self, key):
        if self.cache_size <= 0:
            return None
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            self.cache_hits += 1
        return hit

    def _cache_put(self, key, row: np.ndarray, val: float):
        if self.cache_size <= 0:
            return
        self.cache_misses += 1
        self._cache[key] = (row, val)
        self._cache.move_to_end(key)
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    @torch.inference_mode()
    def eval_tokens_raw(self, tokens_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(tokens_np)
        if n == 0:
            return np.empty((0, 1968), dtype=np.float32), np.empty((0,), dtype=np.float32)
        if self._cg is not None:
            logits_cpu, val_logits = self._cg.evaluate_tokens(tokens_np)
            val_clamped = np.clip(val_logits, -20.0, 20.0)
            values_cpu = 1.0 / (1.0 + np.exp(-val_clamped))
            return logits_cpu, values_cpu

        self.model.eval()
        use_amp = self.device.type == "cuda"
        pol_parts, val_parts = [], []
        for start in range(0, n, self.batch_size):
            chunk = tokens_np[start:start + self.batch_size]
            tokens = torch.as_tensor(chunk, dtype=torch.long, device=self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits, values = self.model(tokens)
            pol_parts.append(logits.float().cpu().numpy())
            val_parts.append(values.float().sigmoid().cpu().numpy())
        if len(pol_parts) == 1:
            return pol_parts[0], val_parts[0]
        return np.concatenate(pol_parts, axis=0), np.concatenate(val_parts, axis=0)

    def eval_boards_with_legals(self, boards, legals):
        n = len(boards)
        if n == 0:
            return []
        results = [None] * n
        miss_keys = []
        miss_key_to_slot = {}
        miss_board_indices = []
        if self._tok_buf.shape[0] < n:
            self._tok_buf = np.ones((n, 69), dtype=np.uint8)

        for i, (board, legal) in enumerate(zip(boards, legals)):
            key = canonical_board_key(board)
            cached = self._cache_get(key)
            if cached is not None:
                row, val = cached
                results[i] = (legal, _priors_from_logits(row, legal), val)
            else:
                slot = miss_key_to_slot.get(key)
                if slot is None:
                    slot = len(miss_keys)
                    miss_key_to_slot[key] = slot
                    miss_keys.append(key)
                    encode_board_into(board, self._tok_buf[slot])
                miss_board_indices.append((i, slot))

        if miss_keys:
            logits_cpu, values_cpu = self.eval_tokens_raw(self._tok_buf[:len(miss_keys)])
            for slot, key in enumerate(miss_keys):
                self._cache_put(key, logits_cpu[slot], float(values_cpu[slot]))
            for i, slot in miss_board_indices:
                legal = legals[i]
                results[i] = (legal, _priors_from_logits(logits_cpu[slot], legal), float(values_cpu[slot]))
        return results

    @torch.inference_mode()
    def __call__(self, boards):
        if not boards:
            return []
        legals = [legal_ids(b) for b in boards]
        return self.eval_boards_with_legals(boards, legals)


def expand(node, prediction):
    legal, prior, value = prediction
    node.children = {move: Node(float(p)) for (move, _), p in zip(legal, prior)}
    return value


def prune_policy(root, legal, c_puct=1.5, fpu_reduction=0.10, q_temp=0.06):
    """Q-aware policy target pruning: strip noisy low-Q exploration visits while
    preserving soft probability mass across genuinely competitive moves.
    """
    counts = np.array([root.children[m].visits for m, _ in legal], dtype=np.float64)
    total_visits = counts.sum()
    if total_visits <= 0:
        return np.full(len(legal), 1.0 / max(1, len(legal)), dtype=np.float64)

    best_idx = int(counts.argmax())
    best_move = legal[best_idx][0]
    best_child = root.children[best_move]
    best_q = (1.0 - best_child.total / best_child.visits) if best_child.visits else 0.5

    pruned = np.zeros(len(legal), dtype=np.float64)
    for i, (m, _) in enumerate(legal):
        child = root.children[m]
        v = child.visits
        if v <= 0:
            continue
        q = 1.0 - child.total / v
        q_drop = best_q - q
        # Drop low-visit exploration probes that turned out clearly worse than the best move.
        if i != best_idx and v <= 3 and q_drop > 0.10:
            continue
        if q_drop > 0.0:
            kept = float(v) * math.exp(-q_drop / max(1e-3, q_temp))
            if kept < 0.25 and i != best_idx:
                kept = 0.0
        else:
            # Slightly upweight visited moves with even higher Q than the most-visited move.
            kept = float(v) * math.exp(min(0.15, -q_drop) / max(1e-3, q_temp))
        pruned[i] = kept

    s = pruned.sum()
    if s <= 0.0:
        return counts / total_visits
    return pruned / s


def best_move_index(root: Node, legal, fpu_reduction: float = 0.10) -> int:
    """Select strongest root move index, breaking visit ties by Q + prior and
    avoiding immediate solved draws (0.5) when clearly winning (root_q >= 0.60).
    """
    if not legal:
        return 0
    root_q = (root.total / root.visits) if root.visits else 0.5
    fallback_q = max(0.0, root_q - (fpu_reduction if fpu_reduction is not None else 0.0))
    avoid_draw = root_q >= 0.60
    best_idx = 0
    best_key = (-2, -1, -1.0, -1.0)
    for idx, (m, _) in enumerate(legal):
        child = root.children[m]
        v = child.visits
        q = (1.0 - child.total / v) if v else fallback_q
        draw_pen = 1 if (avoid_draw and child._term == 0.5) else 0
        key = (-draw_pen, v, q, child.prior)
        if key > best_key:
            best_key = key
            best_idx = idx
    return best_idx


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


def search(
    boards,
    infer,
    simulations=32,
    c_puct=1.5,
    rng=None,
    noise=.25,
    fpu_reduction=0.10,
    return_q=False,
    prune_targets=False,
    leaf_batch=1,
    adaptive_dirichlet=False,
    return_best=False,
):
    """PUCT search with zero-copy leaf extraction, canonical eval caching, and virtual-loss leaf batching."""
    if simulations < 1 or c_puct <= 0 or not 0 <= noise <= 1 or leaf_batch < 1:
        raise ValueError("Invalid search budget or exploration")

    is_fast_net = isinstance(infer, Network)
    if is_fast_net:
        root_legals = [legal_ids(b) for b in boards]
        if any(terminal_value(b, leg) is not None for b, leg in zip(boards, root_legals)):
            raise ValueError("Search roots must be nonterminal")
        root_preds = infer.eval_boards_with_legals(boards, root_legals)
    else:
        if any(terminal_value(b) is not None for b in boards):
            raise ValueError("Search roots must be nonterminal")
        root_preds = infer(boards)
        root_legals = [pred[0] for pred in root_preds]

    roots = [Node() for _ in boards]
    for root, pred in zip(roots, root_preds):
        legal, prior, value = pred
        root.children = {move: Node(float(p)) for (move, _), p in zip(legal, prior)}
        root.visits = 1
        root.total = float(value)
        if noise:
            if rng is None:
                raise ValueError("Root noise needs an explicit RNG")
            n_ch = len(root.children)
            alpha = min(0.50, max(0.15, 10.0 / max(1, n_ch))) if adaptive_dirichlet else 0.3
            eta = rng.dirichlet(np.full(n_ch, alpha))
            for child, e in zip(root.children.values(), eta):
                child.prior = (1.0 - noise) * child.prior + noise * float(e)

    if is_fast_net:
        max_slots = max(1, len(boards) * leaf_batch)
        if infer._tok_buf.shape[0] < max_slots:
            infer._tok_buf = np.ones((max_slots, 69), dtype=np.uint8)
        sims_done = 0
        while sims_done < simulations:
            step_batch = min(leaf_batch, simulations - sims_done)
            sims_done += step_batch
            use_vloss = step_batch > 1
            miss_keys = []
            miss_key_to_slot = {}
            batch_leaves = []   # (is_hit, payload, leaf_legal, node, path) in exact discovery order
            eval_node_map = set()
            dup_paths = []      # (node_id, path)
            vloss_paths = []

            for board, root in zip(boards, roots):
                for _ in range(step_batch):
                    node, path = root, [root]
                    pushed = 0
                    try:
                        while node.children:
                            move, node = node.select(c_puct, fpu_reduction)
                            board.push(move)
                            pushed += 1
                            path.append(node)
                        term = node._term
                        leaf_legal = None
                        if term is _UNSET:
                            leaf_legal = legal_ids(board)
                            term = terminal_value(board, leaf_legal)
                            node._term = term
                        if term is not None:
                            backup(path, term)
                        else:
                            nid = id(node)
                            if use_vloss and nid in eval_node_map:
                                _apply_vloss(path)
                                vloss_paths.append(path)
                                dup_paths.append((nid, path))
                            else:
                                if leaf_legal is None:
                                    leaf_legal = legal_ids(board)
                                key = canonical_board_key(board)
                                cached = infer._cache_get(key)
                                if not use_vloss and cached is not None:
                                    row, val = cached
                                    prior = _priors_from_logits(row, leaf_legal)
                                    backup(path, expand(node, (leaf_legal, prior, val)))
                                else:
                                    if use_vloss:
                                        _apply_vloss(path)
                                        vloss_paths.append(path)
                                        eval_node_map.add(nid)
                                    if cached is not None:
                                        batch_leaves.append((True, cached, leaf_legal, node, path))
                                    else:
                                        slot = miss_key_to_slot.get(key)
                                        if slot is None:
                                            slot = len(miss_keys)
                                            miss_key_to_slot[key] = slot
                                            miss_keys.append(key)
                                            encode_board_into(board, infer._tok_buf[slot])
                                        batch_leaves.append((False, slot, leaf_legal, node, path))
                    finally:
                        for _k in range(pushed):
                            board.pop()

            if batch_leaves:
                logits_cpu, values_cpu = None, None
                if miss_keys:
                    try:
                        logits_cpu, values_cpu = infer.eval_tokens_raw(infer._tok_buf[:len(miss_keys)])
                    except Exception:
                        for p in vloss_paths:
                            _revert_vloss(p)
                        raise
                for p in vloss_paths:
                    _revert_vloss(p)
                if miss_keys:
                    for slot, key in enumerate(miss_keys):
                        infer._cache_put(key, logits_cpu[slot], float(values_cpu[slot]))
                val_by_nid = {}
                for is_hit, payload, leaf_legal, node, path in batch_leaves:
                    if is_hit:
                        row, val = payload
                    else:
                        row = logits_cpu[payload]
                        val = float(values_cpu[payload])
                    if not node.children:
                        prior = _priors_from_logits(row, leaf_legal)
                        expand(node, (leaf_legal, prior, val))
                    val_by_nid[id(node)] = val
                    backup(path, val)
                for nid, path in dup_paths:
                    backup(path, val_by_nid[nid])
    elif leaf_batch == 1:
        for _ in range(simulations):
            pending = []
            for board, root in zip(boards, roots):
                node, path = root, [root]
                pushed = 0
                try:
                    while node.children:
                        move, node = node.select(c_puct, fpu_reduction)
                        board.push(move)
                        pushed += 1
                        path.append(node)
                    term = node._term
                    if term is _UNSET:
                        term = terminal_value(board)
                        node._term = term
                    if term is not None:
                        backup(path, term)
                        for _k in range(pushed):
                            board.pop()
                        pushed = 0
                    else:
                        pending.append((board, pushed, node, path))
                        pushed = 0
                except Exception:
                    for _k in range(pushed):
                        board.pop()
                    raise
            if pending:
                try:
                    preds = infer([p[0] for p in pending])
                    for (board, pushed, node, path), pred in zip(pending, preds):
                        backup(path, expand(node, pred))
                finally:
                    for board, pushed, _, _ in pending:
                        for _k in range(pushed):
                            board.pop()
    else:
        sims_done = 0
        while sims_done < simulations:
            step_batch = min(leaf_batch, simulations - sims_done)
            sims_done += step_batch
            pending_eval = []   # (board_copy, node, path)
            eval_map = {}       # id(node) -> index in pending_eval
            dup_paths = []      # (node_id, path)
            vloss_paths = []    # all paths with active virtual loss
            for board, root in zip(boards, roots):
                for _ in range(step_batch):
                    node, path = root, [root]
                    pushed = 0
                    try:
                        while node.children:
                            move, node = node.select(c_puct, fpu_reduction)
                            board.push(move)
                            pushed += 1
                            path.append(node)
                        term = node._term
                        if term is _UNSET:
                            term = terminal_value(board)
                            node._term = term
                        if term is not None:
                            backup(path, term)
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
                    preds = infer([p[0] for p in pending_eval])
                except Exception:
                    for p in vloss_paths:
                        _revert_vloss(p)
                    raise
                for p in vloss_paths:
                    _revert_vloss(p)
                values_by_id = {}
                for (_, node, path), pred in zip(pending_eval, preds):
                    val = expand(node, pred)
                    values_by_id[id(node)] = val
                    backup(path, val)
                for nid, path in dup_paths:
                    backup(path, values_by_id[nid])
    result = []
    for legal, root in zip(root_legals, roots):
        if prune_targets:
            counts = prune_policy(root, legal, c_puct=c_puct, fpu_reduction=fpu_reduction)
        else:
            counts = np.array([root.children[m].visits for m, _ in legal], dtype=np.float64)
            counts /= counts.sum()
        out_item = (legal, counts)
        if return_q:
            root_q = float(root.total / root.visits) if root.visits else 0.5
            out_item = out_item + (root_q,)
        if return_best:
            out_item = out_item + (best_move_index(root, legal, fpu_reduction=fpu_reduction),)
        result.append(out_item)
    return result
