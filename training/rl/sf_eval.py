"""Paired external Stockfish UCI_LimitStrength evaluator for RL promotion gating.

Runs batched pure-legal-argmax GPU inference in the main thread while driving
multiple Stockfish worker processes in parallel.
"""
import concurrent.futures
import math
import time
import chess
import chess.engine
from training.rl.evaluate import paired_openings, pure_moves


def evaluate_vs_stockfish(
    infer,
    sf_path,
    sf_elo=1950,
    pairs=60,
    seed=7000,
    movetime=0.08,
    max_plies=240,
    workers=6,
):
    t0 = time.monotonic()
    openings = paired_openings(pairs, seed=seed, opening_plies=8)
    boards, our_colors = [], []
    for op in openings:
        boards.append(op.copy(stack=True))
        our_colors.append(chess.WHITE)
        boards.append(op.copy(stack=True))
        our_colors.append(chess.BLACK)

    engines = []
    for _ in range(workers):
        eng = chess.engine.SimpleEngine.popen_uci(str(sf_path))
        eng.configure({
            "Threads": 1,
            "Hash": 16,
            "UCI_LimitStrength": True,
            "UCI_Elo": int(sf_elo),
        })
        engines.append(eng)

    limit = chess.engine.Limit(time=movetime)

    def sf_chunk(eng, items):
        res = []
        for idx, fen in items:
            b = chess.Board(fen)
            m = eng.play(b, limit).move
            res.append((idx, m))
        return res

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in range(max_plies):
                our_active, sf_active = [], []
                for i, b in enumerate(boards):
                    if b.outcome(claim_draw=True) is not None:
                        continue
                    if b.turn == our_colors[i]:
                        our_active.append(i)
                    else:
                        sf_active.append(i)
                if not our_active and not sf_active:
                    break
                if our_active:
                    moves = pure_moves([boards[i] for i in our_active], infer)
                    for i, m in zip(our_active, moves):
                        boards[i].push(m)
                if sf_active:
                    chunks = [[] for _ in range(workers)]
                    for k, i in enumerate(sf_active):
                        chunks[k % workers].append((i, boards[i].fen()))
                    futs = [pool.submit(sf_chunk, engines[w], chunks[w])
                            for w in range(workers) if chunks[w]]
                    for fut in concurrent.futures.as_completed(futs):
                        for i, m in fut.result():
                            if m is not None and m in boards[i].legal_moves:
                                boards[i].push(m)
    finally:
        for eng in engines:
            try:
                eng.quit()
            except Exception:
                pass

    scores, trunc = [], 0
    for b, col in zip(boards, our_colors):
        out = b.outcome(claim_draw=True)
        if out is None:
            trunc += 1
            scores.append(None)
        elif out.winner is None:
            scores.append(0.5)
        else:
            scores.append(1.0 if out.winner == col else 0.0)

    complete = [s for s in scores if s is not None]
    w, d, l = complete.count(1.0), complete.count(0.5), complete.count(0.0)
    score = sum(complete) / len(complete) if complete else 0.5
    pair_avgs = [
        (scores[i] + scores[i + 1]) / 2.0
        for i in range(0, len(scores), 2)
        if scores[i] is not None and scores[i + 1] is not None
    ]
    n = len(pair_avgs)
    mean = sum(pair_avgs) / n if n else 0.5
    se = (sum((x - mean) ** 2 for x in pair_avgs) / (n * (n - 1))) ** 0.5 if n > 1 else 0.0
    implied = sf_elo - 400.0 * math.log10(1.0 / max(1e-4, min(1.0 - 1e-4, score)) - 1.0)
    return dict(
        sf_elo=int(sf_elo),
        games=len(complete),
        wins=w,
        draws=d,
        losses=l,
        truncated=trunc,
        score=round(score, 4),
        pair_se=round(se, 4),
        implied_elo=round(implied, 1),
        elapsed_s=round(time.monotonic() - t0, 1),
        seed=int(seed),
    )
