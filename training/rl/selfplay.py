"""Bounded, batched self-play and sparse replay shards."""
from collections import Counter
import chess
import numpy as np
from training.play import encode_board
from training.rl.search import search


def targets(history, outcome, q_value_weight=0.0):
    # Do not label a move-cap truncation as a draw or use network bootstraps.
    out = []
    for item in history:
        if len(item) == 5:
            tokens, ids, pi, turn, root_q = item
        else:
            tokens, ids, pi, turn = item
            root_q = None
        if outcome is None:
            val, valid = 0.5, 0.0
        else:
            o_val = 0.5 if outcome.winner is None else float(turn == outcome.winner)
            if root_q is not None and q_value_weight > 0.0:
                val = (1.0 - q_value_weight) * o_val + q_value_weight * float(np.clip(root_q, 0.0, 1.0))
            else:
                val = o_val
            valid = 1.0
        out.append((tokens, ids, pi, val, valid))
    return out


def _random_opening(rng, max_plies):
    board = chess.Board()
    plies = int(rng.integers(2, max_plies + 1)) if max_plies >= 2 else max_plies
    for _ in range(plies):
        if board.outcome(claim_draw=True) is not None:
            return chess.Board()
        moves = list(board.legal_moves)
        board.push(moves[int(rng.integers(len(moves)))])
    if board.outcome(claim_draw=True) is not None:
        return chess.Board()
    return board


def selfplay(infer, games=32, parallel=32, simulations=32, max_plies=300,
             seed=42, temperature_plies=24, noise=.25, post_noise=0.0,
             fpu_reduction=0.10, random_opening_frac=0.0,
             random_opening_plies=6, q_value_weight=0.0,
             opening_fens=None, opening_book_frac=0.0):
    if min(games, parallel, max_plies, simulations) < 1:
        raise ValueError("Self-play bounds must be positive")
    rng = np.random.default_rng(seed)
    records, results = [], Counter()
    for offset in range(0, games, parallel):
        n_batch = min(parallel, games - offset)
        boards = []
        for _ in range(n_batch):
            r = rng.random()
            if opening_fens and opening_book_frac > 0.0 and r < opening_book_frac:
                fen = opening_fens[int(rng.integers(len(opening_fens)))]
                b = chess.Board(fen)
                boards.append(b if b.outcome(claim_draw=True) is None else chess.Board())
            elif random_opening_frac > 0.0 and r < (opening_book_frac + random_opening_frac):
                boards.append(_random_opening(rng, random_opening_plies))
            else:
                boards.append(chess.Board())
        histories = [[] for _ in boards]
        for ply in range(max_plies):
            active = [i for i, b in enumerate(boards)
                      if b.outcome(claim_draw=True) is None]
            if not active:
                break
            cur_noise = noise if ply < temperature_plies else post_noise
            policies = search([boards[i] for i in active], infer, simulations,
                              rng=rng, noise=cur_noise, fpu_reduction=fpu_reduction,
                              return_q=(q_value_weight > 0.0))
            for i, res in zip(active, policies):
                if q_value_weight > 0.0:
                    legal, pi, root_q = res
                    histories[i].append((encode_board(boards[i]),
                                         [j for _, j in legal], pi, boards[i].turn, root_q))
                else:
                    legal, pi = res
                    histories[i].append((encode_board(boards[i]),
                                         [j for _, j in legal], pi, boards[i].turn))
                choice = rng.choice(len(pi), p=pi) if ply < temperature_plies else pi.argmax()
                boards[i].push(legal[choice][0])
        for board, history in zip(boards, histories):
            outcome = board.outcome(claim_draw=True)
            results["truncated" if outcome is None else outcome.termination.name] += 1
            records.extend(targets(history, outcome, q_value_weight=q_value_weight))
        print(f"selfplay games={offset+len(boards)}/{games} positions={len(records)} "
              f"results={dict(results)}", flush=True)
    return records, dict(results)


def save_replay(path, records):
    if not records:
        raise ValueError("Empty replay")
    # Legal IDs and visit counts use CSR to avoid storing 1968 floats per position.
    np.savez_compressed(path,
        tokens=np.stack([r[0] for r in records]).astype(np.uint8),
        offsets=np.cumsum([0]+[len(r[1]) for r in records]).astype(np.int64),
        ids=np.concatenate([r[1] for r in records]).astype(np.int16),
        pi=np.concatenate([r[2] for r in records]).astype(np.float32),
        value=np.array([r[3] for r in records], np.float32),
        valid=np.array([r[4] for r in records], np.float32))


def load_replay(path, validate_legal=True):
    with np.load(path, allow_pickle=False) as data:
        tokens = data["tokens"]
        offsets = data["offsets"]
        all_ids = data["ids"]
        all_pi = data["pi"]
        values = data["value"]
        valids = data["valid"]
        if not validate_legal:
            if (tokens.ndim != 2 or tokens.shape[1] != 69
                    or np.any(all_ids < 0) or np.any(all_ids >= 1968)
                    or np.any(all_pi < 0) or not np.isfinite(all_pi).all()
                    or np.any((values < 0) | (values > 1))):
                raise ValueError("Invalid replay")
            records = []
            for i in range(len(tokens)):
                a, b = int(offsets[i]), int(offsets[i+1])
                records.append((tokens[i].copy(), all_ids[a:b].copy(), all_pi[a:b].copy(),
                                float(values[i]), float(valids[i])))
            return records
        from training.legal import mask_from_tokens
        records = []
        for i, token in enumerate(tokens):
            a, b = offsets[i:i+2]
            ids, pi = all_ids[a:b], all_pi[a:b]
            if (len(token) != 69 or not len(ids) or len(set(ids.tolist())) != len(ids)
                    or np.any(ids < 0) or np.any(ids >= 1968)
                    or np.any(pi < 0) or not np.isfinite(pi).all()
                    or not np.isclose(pi.sum(), 1)
                    or valids[i] not in (0, 1)
                    or not 0 <= values[i] <= 1):
                raise ValueError("Invalid replay")
            if not mask_from_tokens(token)[ids].all():
                raise ValueError("Replay contains illegal actions")
            records.append((token.copy(), ids.copy(), pi.copy(),
                            float(values[i]), float(valids[i])))
    return records
