"""Calibrated Stockfish UCI_LimitStrength Elo ladder + checkpoint comparison on local GPU.

Runs pure-legal-argmax inference (zero search, exact production policy) using EMA weights.
Uses color-swapped paired openings and parallel Stockfish workers (Threads=1) for speed,
then computes a Maximum-Likelihood Elo rating with bootstrap 95% CI.
"""
import argparse
import concurrent.futures
import gc
import json
import math
import sys
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from preprocess.core import MOVE_ID
from training.model import Config, PolicyValue

_MOVE_ID_WHITE = {}
_MOVE_ID_BLACK = {}
for _uci, _mid in MOVE_ID.items():
    _m = chess.Move.from_uci(_uci)
    _MOVE_ID_WHITE[(_m.from_square, _m.to_square, _m.promotion)] = _mid
    _MOVE_ID_BLACK[(_m.from_square ^ 56, _m.to_square ^ 56, _m.promotion)] = _mid


def encode_board_fast(board: chess.Board) -> np.ndarray:
    tokens = np.ones(69, dtype=np.uint8)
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
            tokens[(lsb.bit_length() - 1) ^ xor] = pt
            u ^= lsb
        t = bb & them
        while t:
            lsb = t & -t
            tokens[(lsb.bit_length() - 1) ^ xor] = pt + 6
            t ^= lsb
    tokens[64] = 14 + int(board.has_kingside_castling_rights(turn))
    tokens[65] = 14 + int(board.has_queenside_castling_rights(turn))
    tokens[66] = 14 + int(board.has_kingside_castling_rights(not turn))
    tokens[67] = 14 + int(board.has_queenside_castling_rights(not turn))
    ep = board.ep_square
    tokens[68] = 16 if ep is None else 17 + (ep & 7)
    return tokens


def legal_ids_fast(board: chess.Board):
    lut = _MOVE_ID_BLACK if board.turn == chess.BLACK else _MOVE_ID_WHITE
    return [(m, lut[(m.from_square, m.to_square, m.promotion)]) for m in board.legal_moves]


class FastPlayer:
    def __init__(self, ckpt_path: str, device: str = "cuda", simulations: int = 0, c_puct: float = 1.5, fpu_reduction: float = 0.10):
        self.device = torch.device(device)
        self.simulations = simulations
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.model = PolicyValue(Config(**state["config"])).to(self.device)
        self.model.load_state_dict(state["ema"] if "ema" in state else state["model"])
        self.model.eval()

    @torch.inference_mode()
    def infer_batch(self, boards):
        if not boards:
            return []
        result = []
        for start in range(0, len(boards), 256):
            chunk = boards[start:start + 256]
            tokens = torch.as_tensor(
                np.stack([encode_board_fast(b) for b in chunk]),
                dtype=torch.long,
                device=self.device,
            )
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits, values = self.model(tokens)
            logits_cpu = logits.float().cpu().numpy()
            values_cpu = values.float().sigmoid().cpu().numpy()
            for board, row, val in zip(chunk, logits_cpu, values_cpu):
                legal = legal_ids_fast(board)
                ids = [i for _, i in legal]
                x = row[ids]
                x = x - x.max()
                p = np.exp(x).astype(np.float64)
                p /= p.sum()
                result.append((legal, p, float(val)))
        return result

    @torch.inference_mode()
    def move_batch(self, boards):
        if not boards:
            return []
        if self.simulations <= 0:
            tokens = torch.as_tensor(
                np.stack([encode_board_fast(b) for b in boards]),
                dtype=torch.long,
                device=self.device,
            )
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits, _ = self.model(tokens)
            logits_cpu = logits.float().cpu().numpy()
            moves = []
            for board, row in zip(boards, logits_cpu):
                legal = legal_ids_fast(board)
                ids = [i for _, i in legal]
                moves.append(legal[int(np.argmax(row[ids]))][0])
            return moves

        # Fast batched PUCT search (push/pop, leaf-cached terminal, FPU=parent_q - fpu_reduction)
        _UNSET = object()
        c_puct = self.c_puct
        fpu_red = self.fpu_reduction

        class _Node:
            __slots__ = ("prior", "visits", "total", "children", "_term")
            def __init__(self, prior=1.0):
                self.prior = prior
                self.visits = 0
                self.total = 0.0
                self.children = None
                self._term = _UNSET

        def _term_val(b):
            out = b.outcome(claim_draw=True)
            if out is None:
                return None
            return 0.5 if out.winner is None else float(out.winner == b.turn)

        def _backup(path, val):
            for nd in reversed(path):
                nd.visits += 1
                nd.total += val
                val = 1.0 - val

        roots = [_Node() for _ in boards]
        root_legals = []
        for root, (legal, prior, val) in zip(roots, self.infer_batch(boards)):
            root_legals.append(legal)
            root.children = {m: _Node(float(p)) for (m, _), p in zip(legal, prior)}
            root.visits = 1
            root.total = val

        for _ in range(self.simulations):
            pending = []
            for board, root in zip(boards, roots):
                node, path = root, [root]
                pushed = 0
                while node.children:
                    pq = node.total / node.visits if node.visits else 0.5
                    fpu = max(0.0, pq - fpu_red)
                    scale = math.sqrt(max(1, node.visits))
                    bm, bc, bs = None, None, -1e9
                    for mv, ch in node.children.items():
                        v = ch.visits
                        q = (1.0 - ch.total / v) if v else fpu
                        sc = q + c_puct * ch.prior * scale / (1 + v)
                        if sc > bs:
                            bs, bm, bc = sc, mv, ch
                    board.push(bm)
                    pushed += 1
                    node = bc
                    path.append(node)
                t = node._term
                if t is _UNSET:
                    t = _term_val(board)
                    node._term = t
                if t is not None:
                    _backup(path, t)
                    for _k in range(pushed):
                        board.pop()
                else:
                    pending.append((board.copy(stack=False), board, pushed, node, path))
            if pending:
                preds = self.infer_batch([p[0] for p in pending])
                for (_, board, pushed, node, path), (legal, prior, val) in zip(pending, preds):
                    node.children = {m: _Node(float(p)) for (m, _), p in zip(legal, prior)}
                    _backup(path, val)
                    for _k in range(pushed):
                        board.pop()

        moves = []
        for legal, root in zip(root_legals, roots):
            best_m = max(legal, key=lambda item: root.children[item[0]].visits)[0]
            moves.append(best_m)
        return moves


def generate_openings(pairs: int, seed: int, plies: int = 6):
    """Balanced, non-terminal random opening positions."""
    rng = np.random.default_rng(seed)
    openings = []
    seen = set()
    while len(openings) < pairs:
        b = chess.Board()
        ok = True
        for _ in range(plies):
            ms = list(b.legal_moves)
            if not ms:
                ok = False
                break
            b.push(ms[int(rng.integers(len(ms)))])
            if b.outcome(claim_draw=True) is not None:
                ok = False
                break
        if ok:
            key = b.board_fen() + (" w" if b.turn else " b")
            if key not in seen:
                seen.add(key)
                openings.append(b)
    return openings


def play_sf_level(player: FastPlayer, sf_exe: str, sf_elo: int, pairs: int, seed: int, movetime: float, max_plies: int, workers: int):
    t0 = time.monotonic()
    openings = generate_openings(pairs, seed, plies=6)
    boards = []
    colors = []
    for op in openings:
        boards.append(op.copy(stack=True))
        colors.append(chess.WHITE)
        boards.append(op.copy(stack=True))
        colors.append(chess.BLACK)

    engines = []
    gc.collect()
    for _ in range(workers):
        eng = None
        last_err = None
        for attempt in range(5):
            try:
                eng = chess.engine.SimpleEngine.popen_uci(sf_exe, timeout=60.0)
                eng.configure({
                    "Threads": 1,
                    "Hash": 16,
                    "UCI_LimitStrength": True,
                    "UCI_Elo": sf_elo,
                })
                break
            except Exception as exc:
                last_err = exc
                gc.collect()
                time.sleep(1.5 + 1.5 * attempt)
        if eng is None:
            if len(engines) >= max(4, workers // 2):
                break
            for e in engines:
                try:
                    e.quit()
                except Exception:
                    pass
            raise last_err
        engines.append(eng)
    workers = len(engines)

    limit = chess.engine.Limit(time=movetime)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for _ in range(max_plies):
                p_idx = [i for i, b in enumerate(boards) if b.outcome(claim_draw=True) is None and b.turn == colors[i]]
                s_idx = [i for i, b in enumerate(boards) if b.outcome(claim_draw=True) is None and b.turn != colors[i]]
                if not p_idx and not s_idx:
                    break
                if p_idx:
                    mvs = player.move_batch([boards[i] for i in p_idx])
                    for i, mv in zip(p_idx, mvs):
                        boards[i].push(mv)
                if s_idx:
                    # Dispatch active Stockfish turns across worker pool in round-robin chunks
                    chunks = [s_idx[k::workers] for k in range(workers)]
                    def run_chunk(eng, idxs):
                        out = []
                        for idx in idxs:
                            res = eng.play(boards[idx], limit)
                            out.append((idx, res.move))
                        return out
                    futs = [ex.submit(run_chunk, engines[k], chunks[k]) for k in range(workers) if chunks[k]]
                    for fut in futs:
                        for idx, mv in fut.result():
                            boards[idx].push(mv)
    finally:
        for eng in engines:
            try:
                eng.quit()
            except Exception:
                pass

    scores = []
    truncated = 0
    for b, col in zip(boards, colors):
        out = b.outcome(claim_draw=True)
        if out is None:
            truncated += 1
            scores.append(None)
        elif out.winner is None:
            scores.append(0.5)
        else:
            scores.append(1.0 if out.winner == col else 0.0)

    complete = [s for s in scores if s is not None]
    w = complete.count(1.0)
    d = complete.count(0.5)
    l = complete.count(0.0)
    score = sum(complete) / len(complete) if complete else 0.5
    pair_avgs = [
        (scores[i] + scores[i + 1]) / 2.0
        for i in range(0, len(scores), 2)
        if scores[i] is not None and scores[i + 1] is not None
    ]
    n_pairs = len(pair_avgs)
    mean = sum(pair_avgs) / n_pairs
    se = (sum((x - mean) ** 2 for x in pair_avgs) / (n_pairs * (n_pairs - 1))) ** 0.5 if n_pairs > 1 else 0.0
    elo_diff = -400.0 * math.log10(1.0 / score - 1.0) if 0.0 < score < 1.0 else (400.0 if score == 1.0 else -400.0)
    return dict(
        sf_elo=sf_elo,
        games=len(complete),
        wins=w,
        draws=d,
        losses=l,
        truncated=truncated,
        score=round(score, 4),
        pair_se=round(se, 4),
        implied_elo=round(sf_elo + elo_diff, 1),
        elapsed_s=round(time.monotonic() - t0, 1),
        pair_scores=pair_avgs,
    )


def fit_mle_elo(level_results):
    """Fit logistic MLE Elo across all played Stockfish UCI_Elo levels + bootstrap 95% CI."""
    # Expand pairs (each pair has weight 2 games with average score p in {0, 0.25, 0.5, 0.75, 1.0})
    obs = []
    for r in level_results:
        for p in r["pair_scores"]:
            obs.append((r["sf_elo"], p))

    def solve(sample):
        # Newton / bisection on log-likelihood derivative = 0
        lo, hi = 800.0, 3400.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            grad = 0.0
            for opp, s in sample:
                exp_s = 1.0 / (1.0 + 10.0 ** ((opp - mid) / 400.0))
                grad += (s - exp_s)
            if grad > 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    mle = solve(obs)
    rng = np.random.default_rng(2026)
    boots = []
    n = len(obs)
    for _ in range(1000):
        idx = rng.integers(n, size=n)
        boots.append(solve([obs[i] for i in idx]))
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return round(mle, 1), [round(ci_lo, 1), round(ci_hi, 1)]


def head_to_head(p1: FastPlayer, p2: FastPlayer, pairs: int, seed: int, max_plies: int = 300):
    t0 = time.monotonic()
    openings = generate_openings(pairs, seed, plies=6)
    boards, colors = [], []
    for op in openings:
        boards.extend([op.copy(stack=True), op.copy(stack=True)])
        colors.extend([chess.WHITE, chess.BLACK])
    for _ in range(max_plies):
        i1 = [i for i, b in enumerate(boards) if b.outcome(claim_draw=True) is None and b.turn == colors[i]]
        i2 = [i for i, b in enumerate(boards) if b.outcome(claim_draw=True) is None and b.turn != colors[i]]
        if not i1 and not i2:
            break
        if i1:
            for i, mv in zip(i1, p1.move_batch([boards[j] for j in i1])):
                boards[i].push(mv)
        if i2:
            for i, mv in zip(i2, p2.move_batch([boards[j] for j in i2])):
                boards[i].push(mv)
    scores, trunc = [], 0
    for b, col in zip(boards, colors):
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
    score = sum(complete) / len(complete)
    pair_avgs = [(scores[i] + scores[i + 1]) / 2.0 for i in range(0, len(scores), 2) if scores[i] is not None and scores[i + 1] is not None]
    n = len(pair_avgs)
    mean = sum(pair_avgs) / n
    se = (sum((x - mean) ** 2 for x in pair_avgs) / (n * (n - 1))) ** 0.5
    elo = -400.0 * math.log10(1.0 / score - 1.0) if 0 < score < 1 else (999.0 if score == 1 else -999.0)
    lo = -400.0 * math.log10(1.0 / max(1e-6, score - 1.96 * se) - 1.0)
    hi = -400.0 * math.log10(1.0 / min(1 - 1e-6, score + 1.96 * se) - 1.0)
    return dict(
        games=len(complete), wins=w, draws=d, losses=l, truncated=trunc,
        score=round(score, 4), elo_delta=round(elo, 1), elo_95ci=[round(lo, 1), round(hi, 1)],
        elapsed_s=round(time.monotonic() - t0, 1),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--stockfish", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--movetime", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bracket-pairs", type=int, default=12)
    ap.add_argument("--precision-pairs", type=int, default=30)
    ap.add_argument("--simulations", type=int, default=0)
    ap.add_argument("--bracket-elos", nargs="*", type=int, default=None)
    ap.add_argument("--skip-precision", action="store_true")
    ap.add_argument("--compare-182550", default=None)
    ap.add_argument("--compare-v2", default=None)
    args = ap.parse_args()

    mode_str = f"puct-{args.simulations}sims (FPU=0.10, EMA)" if args.simulations > 0 else "pure-legal-argmax (zero search, EMA)"
    print(f"Loading candidate: {args.checkpoint} on {args.device} [{mode_str}]...", flush=True)
    player = FastPlayer(args.checkpoint, args.device, simulations=args.simulations)

    # Phase 1: Coarse bracket
    bracket_elos = args.bracket_elos if args.bracket_elos else ([2000, 2300, 2550, 2800] if args.simulations > 0 else [1500, 1800, 2100, 2400])
    all_results = []
    print(f"=== Phase 1: Stockfish UCI_Elo Bracket ({bracket_elos}, {args.bracket_pairs*2} games/level) ===", flush=True)
    for idx, elo in enumerate(bracket_elos):
        r = play_sf_level(player, args.stockfish, elo, args.bracket_pairs, 3000 + idx, args.movetime, 240, args.workers)
        all_results.append(r)
        print(f"  SF {elo}: {r['wins']}W/{r['draws']}D/{r['losses']}L (trunc={r['truncated']}) score={r['score']*100:.1f}% implied={r['implied_elo']} ({r['elapsed_s']}s)", flush=True)

    rough_elo, rough_ci = fit_mle_elo(all_results)
    print(f"Phase 1 rough MLE Elo: {rough_elo} (95% CI {rough_ci})", flush=True)

    if not args.skip_precision and args.precision_pairs > 0:
        center = int(round(rough_elo / 50.0) * 50)
        center = max(1450, min(2950, center))
        prec_elos = [center - 150, center, center + 150]
        print(f"=== Phase 2: Precision Stockfish UCI_Elo Ladder ({prec_elos}, {args.precision_pairs*2} games/level) ===", flush=True)
        for idx, elo in enumerate(prec_elos):
            r = play_sf_level(player, args.stockfish, elo, args.precision_pairs, 6000 + idx, args.movetime, 240, args.workers)
            all_results.append(r)
            print(f"  SF {elo}: {r['wins']}W/{r['draws']}D/{r['losses']}L (trunc={r['truncated']}) score={r['score']*100:.1f}% implied={r['implied_elo']} ({r['elapsed_s']}s)", flush=True)

    mle_elo, mle_ci = fit_mle_elo(all_results)
    total_sf_games = sum(r["games"] for r in all_results)
    print(f"\n=== FINAL MLE ELO (Stockfish UCI_Elo, {total_sf_games} games): {mle_elo} (95% CI: {mle_ci}) ===", flush=True)

    h2h = {}
    if args.compare_v2 and Path(args.compare_v2).is_file():
        print("\n=== Head-to-Head vs medium-v2 (200 games) ===", flush=True)
        p_v2 = FastPlayer(args.compare_v2, args.device)
        h2h["vs_medium_v2_105k"] = head_to_head(player, p_v2, pairs=100, seed=9101)
        print("  vs medium-v2:", h2h["vs_medium_v2_105k"], flush=True)
    if args.compare_182550 and Path(args.compare_182550).is_file():
        print("\n=== Head-to-Head vs medium-v3 182550 EMA (200 games) ===", flush=True)
        p_v3 = FastPlayer(args.compare_182550, args.device)
        h2h["vs_medium_v3_182550"] = head_to_head(player, p_v3, pairs=100, seed=9102)
        print("  vs medium-v3 182550:", h2h["vs_medium_v3_182550"], flush=True)

    clean_levels = [{k: v for k, v in r.items() if k != "pair_scores"} for r in all_results]
    report = dict(
        checkpoint=args.checkpoint,
        stockfish=args.stockfish,
        mode=mode_str,
        simulations=args.simulations,
        movetime_s=args.movetime,
        total_sf_games=total_sf_games,
        mle_elo=mle_elo,
        mle_95ci=mle_ci,
        levels=clean_levels,
        head_to_head=h2h,
    )
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(f"\nSaved full Elo report to {args.output}", flush=True)


if __name__ == "__main__":
    main()
