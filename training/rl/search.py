"""Fast PUCT search with batched leaves, proper FPU, push/pop traversal, and cached leaf terminals.

All values are side-to-move win probabilities, including draws at 0.5.
Uses python-chess for all legality, repetition, castling and promotion rules.
"""
from dataclasses import dataclass, field
import math
import chess
import numpy as np
import torch
from training.play import encode_board, legal_ids

_UNSET = object()


def terminal_value(board):
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None
    return .5 if outcome.winner is None else float(outcome.winner == board.turn)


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
    def __init__(self, model, device="cpu", batch_size=256):
        self.model = model
        self.device = torch.device(device)
        self.batch_size = batch_size

    @torch.inference_mode()
    def __call__(self, boards):
        if not boards:
            return []
        self.model.eval()
        result = []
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


def search(boards, infer, simulations=32, c_puct=1.5, rng=None, noise=.25, fpu_reduction=0.10, return_q=False):
    """One leaf per root per simulation; no search is used in evaluation."""
    if simulations < 1 or c_puct <= 0 or not 0 <= noise <= 1:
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
    result = []
    for legal, root in zip(root_legals, roots):
        counts = np.array([root.children[m].visits for m, _ in legal], dtype=np.float64)
        counts /= counts.sum()
        if return_q:
            root_q = float(root.total / root.visits) if root.visits else 0.5
            result.append((legal, counts, root_q))
        else:
            result.append((legal, counts))
    return result
