"""Fast PUCT search with batched leaves, proper FPU, push/pop traversal, and cached leaf terminals.

All values are side-to-move win probabilities, including draws at 0.5.
Uses python-chess for all legality, repetition, castling and promotion rules.
"""
from dataclasses import dataclass, field
import math
import chess
import numpy as np
import torch
from training.fast_cuda import CudaGraphEngine
from training.play import encode_board, legal_ids

_UNSET = object()


def terminal_value(board):
    if not any(board.legal_moves):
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


@dataclass
class Node:
    prior: float = 1.
    visits: int = 0
    total: float = 0.
    children: dict = field(default_factory=dict)
    _term: object = field(default=_UNSET, repr=False, compare=False)

    def select(self, c_puct, fpu_reduction=0.10):
        # A child's mean is in the opponent's perspective.
        parent_q = self.total / self.visits if self.visits else .5
        fpu = max(0.0, parent_q - fpu_reduction) if fpu_reduction is not None else .5
        scale = math.sqrt(max(1, self.visits))
        best_move, best_child, best_score = None, None, -1e9
        for move, child in self.children.items():
            v = child.visits
            q = (1.0 - child.total / v) if v else fpu
            if v and child._term is not _UNSET and child._term is not None:
                sc = q
            else:
                sc = q + c_puct * child.prior * scale / (1 + v)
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


class Network:
    def __init__(self, model, device="cpu", batch_size=256, use_cuda_graph=True):
        self.model = model
        self.device = torch.device(device)
        self.batch_size = batch_size
        self._cg = None
        if use_cuda_graph and self.device.type == "cuda" and torch.cuda.is_available():
            try:
                self._cg = CudaGraphEngine(model, self.device, prewarm=(1,))
            except Exception:
                self._cg = None

    @torch.inference_mode()
    def __call__(self, boards):
        if not boards:
            return []
        result = []
        if self._cg is not None:
            tokens_np = np.stack([encode_board(b) for b in boards]).astype(np.int64, copy=False)
            logits_cpu, val_logits = self._cg.evaluate_tokens(tokens_np)
            val_clamped = np.clip(val_logits, -20.0, 20.0)
            values_cpu = 1.0 / (1.0 + np.exp(-val_clamped))
            for board, row, value in zip(boards, logits_cpu, values_cpu):
                legal = legal_ids(board)
                ids = [i for _, i in legal]
                x = row[ids]
                x = x - x.max()
                prior = np.exp(x).astype(np.float64)
                prior /= prior.sum()
                result.append((legal, prior, float(value)))
            return result

        self.model.eval()
        use_amp = self.device.type == "cuda"
        for start in range(0, len(boards), self.batch_size):
            chunk = boards[start:start+self.batch_size]
            tokens = torch.as_tensor(np.stack([encode_board(b) for b in chunk]),
                                     dtype=torch.long, device=self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits, values = self.model(tokens)
            logits_cpu = logits.float().cpu().numpy()
            values_cpu = values.float().sigmoid().cpu().numpy()
            for board, row, value in zip(chunk, logits_cpu, values_cpu):
                legal = legal_ids(board)
                ids = [i for _, i in legal]
                x = row[ids]
                x = x - x.max()
                prior = np.exp(x).astype(np.float64)
                prior /= prior.sum()
                result.append((legal, prior, float(value)))
        return result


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


def search(boards, infer, simulations=32, c_puct=1.5, rng=None, noise=.25, fpu_reduction=0.10, return_q=False, prune_targets=False, leaf_batch=1):
    """PUCT search with CUDA-graph-friendly batching and optional virtual-loss leaf batching."""
    if simulations < 1 or c_puct <= 0 or not 0 <= noise <= 1 or leaf_batch < 1:
        raise ValueError("Invalid search budget or exploration")
    if any(terminal_value(b) is not None for b in boards):
        raise ValueError("Search roots must be nonterminal")
    roots = [Node() for _ in boards]
    root_legals = []
    for root, pred in zip(roots, infer(boards)):
        legal, prior, value = pred
        root_legals.append(legal)
        root.children = {move: Node(float(p)) for (move, _), p in zip(legal, prior)}
        root.visits = 1
        root.total = float(value)
        if noise:
            if rng is None:
                raise ValueError("Root noise needs an explicit RNG")
            eta = rng.dirichlet(np.full(len(root.children), .3))
            for child, e in zip(root.children.values(), eta):
                child.prior = (1.0 - noise) * child.prior + noise * float(e)

    if leaf_batch == 1:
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
                        pending.append((board.copy(stack=False), board, pushed, node, path))
                        pushed = 0
                except Exception:
                    for _k in range(pushed):
                        board.pop()
                    raise
            if pending:
                try:
                    preds = infer([p[0] for p in pending])
                    for (_, board, pushed, node, path), pred in zip(pending, preds):
                        backup(path, expand(node, pred))
                finally:
                    for _, board, pushed, _, _ in pending:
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
        if return_q:
            root_q = float(root.total / root.visits) if root.visits else 0.5
            result.append((legal, counts, root_q))
        else:
            result.append((legal, counts))
    return result
