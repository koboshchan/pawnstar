"""KataGo-style dual-mode RL loop optimized for BOTH 32-sim PUCT and searchless (0-search) play.

Each round:
  1. [SELF-PLAY + PLAYOUT CAP RANDOMIZATION]
     Play parallel self-play games on GPU from balanced Lichess openings:
       - 30% full teacher searches (192 sims, FPU=0.10, Dirichlet noise, KataGo policy target pruning)
       - 70% fast playout searches (32 sims, FPU=0.10, noise=0) to advance games 6x faster
     Only full-search plies enter the replay buffer, paired with variance-reduced hybrid
     value targets (0.5 * game_outcome + 0.5 * root_Q_192sim).
  2. [SOFT STOCKFISH 19 TACTICAL BLIND-SPOT REPAIR]
     Audit recorded full-search positions with Stockfish 19 (MultiPV=4, depth 12) using an
     OOM-safe sequential engine pool (Hash=16). On tactical blind spots (value error >= 0.18,
     teacher move loss >= 100 cp, or winning repetition blunder), blend soft MultiPV=4
     softmax(cp/75) policy + Stockfish win-prob value (never 1-hot, preserving PUCT calibration).
  3. [DUAL-ANCHORED BF16 TRAINING]
     Fine-tune in BF16 on 70% sliding-window RL shards + 30% Lichess supervised anchor positions
     with elevated value head weight (1.5x), KL anchor to 182550 (0.20), cosine LR, and EMA=0.99.
  4. [DUAL-MODE PROMOTION GATE: 32-SIM PUCT + SEARCHLESS]
     Gate candidate EMA vs best.pt on BOTH 32-sim PUCT (vs SF 2300/2550 + H2H vs best.pt)
     and 0-search argmax (vs SF 1600/1900/2200). Require joint gain >= +1.5% with zero
     regression (> -1.0%) on either mode.
"""
import argparse
import concurrent.futures
from copy import deepcopy
from dataclasses import asdict
import gc
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import chess
import chess.engine
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocess.core import MOVE_ID
from training.data import policy_weights
from training.fast_cuda import FastPolicyValueBF16
from training.legal import packed_mask_from_tokens
from training.model import Config, PolicyValue, build_adamw
from training.play import encode_board, legal_ids
from training.rl.search import Network, search

_MOVE_ID_WHITE = {}
_MOVE_ID_BLACK = {}
for _uci, _mid in MOVE_ID.items():
    _m = chess.Move.from_uci(_uci)
    _MOVE_ID_WHITE[(_m.from_square, _m.to_square, _m.promotion)] = _mid
    _MOVE_ID_BLACK[(_m.from_square ^ 56, _m.to_square ^ 56, _m.promotion)] = _mid


def move_to_canonical_id(board: chess.Board, move: chess.Move) -> int:
    tbl = _MOVE_ID_BLACK if board.turn == chess.BLACK else _MOVE_ID_WHITE
    return tbl[(move.from_square, move.to_square, move.promotion)]


def score_to_winprob_and_cp(pov_score) -> tuple[float, float]:
    """Convert Stockfish PovScore into (win_prob in [0, 1], clamped centipawns).

    Uses sigmoid(cp / 400.0) to match Pawnstar's pretrained value head and AnchorPool exactly.
    """
    if pov_score.is_mate():
        m = pov_score.mate()
        if m is None:
            return 0.5, 0.0
        return (1.0, 2000.0) if m > 0 else (0.0, -2000.0)
    cp = float(pov_score.score(mate_score=2000))
    cp_c = max(-2000.0, min(2000.0, cp))
    wp = 1.0 / (1.0 + math.exp(-cp_c / 400.0))
    return wp, cp_c


def soft_sf_policy(
    legal_id_list: list[int],
    infos: list,
    board: chess.Board,
    temp_cp: float = 75.0,
    max_drop_cp: float = 300.0,
):
    """Build a soft probability distribution over legal_id_list from Stockfish MultiPV infos.

    Returns (sf_pi_array, sf_wp, best_cp, move_cp_map).
    Never collapses equally-good candidate moves into 1-hot labels.
    """
    n = len(legal_id_list)
    id_to_idx = {int(mid): i for i, mid in enumerate(legal_id_list)}
    move_cps = {}
    best_wp = 0.5
    best_cp = 0.0

    for rank, info in enumerate(infos):
        pv = info.get("pv")
        if not pv:
            continue
        mv = pv[0]
        if mv not in board.legal_moves:
            continue
        mid = move_to_canonical_id(board, mv)
        if mid not in id_to_idx:
            continue
        wp, cp = score_to_winprob_and_cp(info["score"].pov(board.turn))
        if rank == 0:
            best_wp = wp
            best_cp = cp
        if mid not in move_cps:
            move_cps[mid] = cp

    if not move_cps:
        return None, best_wp, best_cp, move_cps

    sf_pi = np.zeros(n, dtype=np.float64)
    for mid, cp in move_cps.items():
        drop = best_cp - cp
        if drop <= max_drop_cp:
            sf_pi[id_to_idx[mid]] = math.exp(-max(0.0, drop) / max(1.0, temp_cp))
    s = sf_pi.sum()
    if s <= 0.0:
        return None, best_wp, best_cp, move_cps
    sf_pi /= s
    return sf_pi.astype(np.float32), best_wp, best_cp, move_cps


def blend_tactical_target(
    legal_id_list: list[int],
    pi_puct: np.ndarray,
    v_hybrid: float,
    root_q: float,
    sf_pi: np.ndarray | None,
    sf_wp: float,
    best_cp: float,
    move_cps: dict,
    rep_draw: bool = False,
    val_err_thresh: float = 0.25,
    cp_loss_thresh: float = 150.0,
):
    """Repair tactical blind spots using soft Stockfish MultiPV=4 targets without 1-hot collapse.

    Returns (pi_final, v_final, weight, category) where category is:
      0 = clean agreement (keep pruned 192-sim PUCT policy + lightly calibrated value)
      1 = tactical blind spot repaired with soft SF MultiPV blend (2.5x weight)
      2 = winning repetition/stalemate blunder repaired (3.5x weight)
    """
    pi_puct = np.asarray(pi_puct, dtype=np.float32)
    if sf_pi is None:
        return pi_puct, float(np.clip(v_hybrid, 0.0, 1.0)), 1.0, 0

    teacher_idx = int(pi_puct.argmax())
    teacher_mid = int(legal_id_list[teacher_idx])
    sf_best_idx = int(sf_pi.argmax())
    sf_best_mid = int(legal_id_list[sf_best_idx])

    val_err = abs(sf_wp - root_q)
    if teacher_mid in move_cps:
        cp_loss = max(0.0, best_cp - move_cps[teacher_mid])
    else:
        # Teacher's #1 move didn't even make Stockfish's MultiPV=4 -> check floor cp drop
        worst_pv_cp = min(move_cps.values()) if move_cps else best_cp
        cp_loss = max(cp_loss_thresh, best_cp - worst_pv_cp + 40.0) if teacher_mid != sf_best_mid else 0.0

    winning_rep_blunder = bool(rep_draw and best_cp >= 100.0 and teacher_mid != sf_best_mid)
    is_blindspot = (val_err >= val_err_thresh) or (cp_loss >= cp_loss_thresh)

    if winning_rep_blunder:
        pi_final = 0.15 * pi_puct + 0.85 * sf_pi
        pi_final /= max(1e-12, float(pi_final.sum()))
        v_final = 0.20 * v_hybrid + 0.80 * sf_wp
        return pi_final.astype(np.float32), float(np.clip(v_final, 0.0, 1.0)), 3.5, 2

    if is_blindspot:
        pi_final = 0.30 * pi_puct + 0.70 * sf_pi
        pi_final /= max(1e-12, float(pi_final.sum()))
        v_final = 0.25 * v_hybrid + 0.75 * sf_wp
        return pi_final.astype(np.float32), float(np.clip(v_final, 0.0, 1.0)), 2.5, 1

    # Clean agreement: keep pure pruned 192-sim PUCT policy + light value calibration
    v_final = 0.85 * v_hybrid + 0.15 * sf_wp
    return pi_puct, float(np.clip(v_final, 0.0, 1.0)), 1.0, 0


def dual_gate_decision(
    best_sf32: float,
    cand_sf32: float,
    h2h_32: float,
    best_sf0: float,
    cand_sf0: float,
    h2h_0: float = 0.5,
    min_joint_gain: float = 0.020,
    min_h2h32: float = 0.515,
    min_h2h0: float = 0.495,
    max_sf_drop: float = 0.040,
    kl: float = 0.0,
    max_kl: float = 0.055,
) -> dict:
    """H2H-primary simultaneous promotion gate for BOTH 32-sim PUCT and searchless (0-search).

    Never allows noisy Stockfish RNG to override a head-to-head loss against best.pt,
    and blocks KL drift above max_kl on long/infinite RL runs.
    """
    delta_sf32 = cand_sf32 - best_sf32
    delta_sf0 = cand_sf0 - best_sf0
    delta_h2h32 = h2h_32 - 0.5
    delta_h2h0 = h2h_0 - 0.5
    joint_gain = 0.60 * delta_h2h32 + 0.40 * delta_h2h0
    kl_ok = (max_kl <= 0.0) or (kl <= max_kl)
    promoted = (
        joint_gain >= min_joint_gain
        and h2h_32 >= min_h2h32
        and h2h_0 >= min_h2h0
        and delta_sf32 >= -max_sf_drop
        and delta_sf0 >= -max_sf_drop
        and kl_ok
    )
    return dict(
        promoted=bool(promoted),
        joint_gain=round(joint_gain, 4),
        delta_puct32=round(delta_h2h32, 4),
        delta_0search=round(delta_h2h0, 4),
        delta_sf32=round(delta_sf32, 4),
        delta_sf0=round(delta_sf0, 4),
        h2h_32=round(h2h_32, 4),
        h2h_0=round(h2h_0, 4),
        kl=round(float(kl), 4),
        kl_ok=bool(kl_ok),
    )


def open_sf_engine(sf_path: str, options: dict, timeout: float = 60.0, retries: int = 5):
    last_err = None
    for attempt in range(retries):
        try:
            eng = chess.engine.SimpleEngine.popen_uci(str(sf_path), timeout=timeout)
            eng.configure(options)
            return eng
        except Exception as exc:
            last_err = exc
            gc.collect()
            time.sleep(1.5 + 1.5 * attempt)
    raise last_err


def open_sf_pool(sf_path: str, options: dict, count: int, min_workers: int = 4):
    """Open Stockfish engines sequentially to prevent Windows virtual memory commit spikes."""
    gc.collect()
    engines = []
    min_needed = min(count, max(1, min_workers))
    for _ in range(count):
        try:
            engines.append(open_sf_engine(sf_path, options))
        except Exception:
            if len(engines) >= min_needed:
                break
            for eng in engines:
                try:
                    eng.quit()
                except Exception:
                    pass
            raise
    return engines


def load_policy_value(path: str, device: str = "cuda", use_ema: bool = True) -> PolicyValue:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = PolicyValue(Config(**ckpt["config"]))
    state = ckpt["ema"] if (use_ema and "ema" in ckpt) else ckpt["model"]
    model.load_state_dict(state)
    return model.to(device).eval()


def sample_opening_boards(n: int, seed: int, opening_fens=None, book_frac: float = 0.85, rand_frac: float = 0.10):
    rng = np.random.default_rng(seed)
    boards = []
    for _ in range(n):
        r = rng.random()
        if opening_fens and r < book_frac:
            fen = opening_fens[int(rng.integers(len(opening_fens)))]
            b = chess.Board(fen)
            if b.outcome(claim_draw=True) is None:
                boards.append(b)
                continue
        if r < book_frac + rand_frac:
            b = chess.Board()
            for _ in range(int(rng.integers(4, 7))):
                if b.outcome(claim_draw=True) is not None:
                    b = chess.Board()
                    break
                ms = list(b.legal_moves)
                b.push(ms[int(rng.integers(len(ms)))])
            if b.outcome(claim_draw=True) is None:
                boards.append(b)
                continue
        boards.append(chess.Board())
    return boards


def playout_cap_selfplay(
    infer,
    games: int = 96,
    parallel: int = 96,
    full_sims: int = 192,
    fast_sims: int = 32,
    full_frac: float = 0.30,
    max_plies: int = 240,
    seed: int = 42,
    temp_plies: int = 16,
    c_puct: float = 1.5,
    fpu_reduction: float = 0.10,
    root_noise: float = 0.25,
    post_noise: float = 0.10,
    q_weight: float = 0.50,
    opening_fens=None,
):
    """KataGo Playout Cap Randomization self-play.

    Only full-search plies (with pruned policy targets + deep root_Q) are recorded
    for policy/value training; fast 32-sim plies advance games 6x faster.
    """
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    recorded = []  # (fen, tokens, ids, pruned_pi, v_hybrid, valid, root_q, rep_draw)
    results = {}

    for offset in range(0, games, parallel):
        n_batch = min(parallel, games - offset)
        boards = sample_opening_boards(n_batch, seed + 1009 * (offset + 1), opening_fens)
        histories = [[] for _ in boards]  # list of (fen, tokens, ids, pruned_pi, root_q, turn, rep_draw)

        for ply in range(max_plies):
            active = [i for i, b in enumerate(boards) if b.outcome(claim_draw=True) is None]
            if not active:
                break

            full_idx, fast_idx = [], []
            for i in active:
                if rng.random() < full_frac:
                    full_idx.append(i)
                else:
                    fast_idx.append(i)

            if full_idx:
                cur_noise = root_noise if ply < 28 else post_noise
                full_res = search(
                    [boards[i] for i in full_idx],
                    infer,
                    simulations=full_sims,
                    c_puct=c_puct,
                    rng=rng,
                    noise=cur_noise,
                    fpu_reduction=fpu_reduction,
                    return_q=True,
                    prune_targets=True,
                    adaptive_dirichlet=True,
                    return_best=True,
                )
                for i, (legal, pi_pruned, root_q, best_idx) in zip(full_idx, full_res):
                    b = boards[i]
                    fen = b.fen()
                    tok = encode_board(b)
                    lids = [int(mid) for _, mid in legal]
                    if ply < temp_plies:
                        choice = int(rng.choice(len(pi_pruned), p=pi_pruned))
                    else:
                        choice = int(best_idx)
                    mv = legal[choice][0]
                    b.push(mv)
                    rep_draw = bool(
                        b.is_repetition(2)
                        or b.is_repetition(3)
                        or b.can_claim_threefold_repetition()
                        or b.is_stalemate()
                    )
                    histories[i].append((fen, tok, lids, pi_pruned.astype(np.float32), float(root_q), not b.turn, rep_draw))

            if fast_idx:
                fast_res = search(
                    [boards[i] for i in fast_idx],
                    infer,
                    simulations=fast_sims,
                    c_puct=c_puct,
                    rng=rng,
                    noise=0.0,
                    fpu_reduction=fpu_reduction,
                    return_q=False,
                    prune_targets=False,
                    return_best=True,
                )
                for i, (legal, _pi_fast, best_idx) in zip(fast_idx, fast_res):
                    mv = legal[int(best_idx)][0]
                    boards[i].push(mv)

        for b, hist in zip(boards, histories):
            out = b.outcome(claim_draw=True)
            k = "truncated" if out is None else out.termination.name
            results[k] = results.get(k, 0) + 1
            for fen, tok, lids, pi_pruned, root_q, turn, rep_draw in hist:
                if out is None:
                    # Still train value head lightly from 192-sim root_Q on long games
                    v_hyb = float(np.clip(root_q, 0.0, 1.0))
                    valid = 0.5
                else:
                    z = 0.5 if out.winner is None else float(turn == out.winner)
                    v_hyb = (1.0 - q_weight) * z + q_weight * float(np.clip(root_q, 0.0, 1.0))
                    valid = 1.0
                recorded.append((fen, tok, lids, pi_pruned, v_hyb, valid, root_q, rep_draw))

    elapsed = round(time.monotonic() - t0, 1)
    return recorded, dict(games=games, positions=len(recorded), results=results, elapsed_s=elapsed)


def prioritize_audit_positions(dedup: list, max_audit: int, rng: np.random.Generator) -> tuple[list, list]:
    """Select up to `max_audit` positions prioritizing repetition/stalemate blunders,
    large search-Q vs outcome surprises, and high-entropy tactical decisions (80% top-leverage + 20% diverse tail).
    """
    if len(dedup) <= max_audit:
        return list(dedup), []
    if max_audit <= 0:
        return [], list(dedup)

    scores = np.empty(len(dedup), dtype=np.float64)
    jitter = rng.uniform(0.0, 0.10, size=len(dedup))
    for i, item in enumerate(dedup):
        # item: (fen, tok, lids, pi_puct, v_hyb, valid, root_q, rep_draw)
        pi_puct = np.asarray(item[3], dtype=np.float64)
        v_hyb = float(item[4])
        root_q = float(item[6])
        rep_draw = bool(item[7])
        p_pos = pi_puct[pi_puct > 1e-8]
        entropy = float(-np.sum(p_pos * np.log(p_pos))) if len(p_pos) > 1 else 0.0
        q_surprise = abs(v_hyb - root_q)
        scores[i] = (10.0 if rep_draw else 0.0) + 2.5 * q_surprise + 0.35 * entropy + jitter[i]

    order = np.argsort(-scores)
    n_high = min(max_audit, max(1, int(round(0.80 * max_audit))))
    high_idx = order[:n_high]
    rem_idx = order[n_high:]
    n_tail = max_audit - n_high
    if n_tail > 0 and len(rem_idx) > 0:
        perm = rng.permutation(len(rem_idx))
        chosen_tail = rem_idx[perm[:n_tail]]
        unused_tail = rem_idx[perm[n_tail:]]
        audit_idx = np.concatenate([high_idx, chosen_tail])
        skip_idx = unused_tail
    else:
        audit_idx = high_idx
        skip_idx = rem_idx
    return [dedup[int(i)] for i in audit_idx], [dedup[int(i)] for i in skip_idx]


def audit_positions_with_sf19(
    recorded: list,
    sf_path: str,
    max_audit: int = 2500,
    depth: int = 12,
    movetime: float = 0.05,
    workers: int = 10,
    seed: int = 42,
):
    """Audit full-search self-play positions with Stockfish 19 MultiPV=4 for soft blind-spot repair."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    n_total = len(recorded)
    if n_total == 0:
        return [], dict(total=0, audited=0, blindspots=0, rep_blunders=0, elapsed_s=0.0)

    # Deduplicate by FEN first while prioritizing high-leverage / diverse positions
    perm = rng.permutation(n_total)
    dedup = []
    seen = set()
    for idx in perm:
        item = recorded[int(idx)]
        fen = item[0]
        if fen in seen:
            continue
        seen.add(fen)
        dedup.append(item)

    to_audit, unaudited = prioritize_audit_positions(dedup, max_audit, rng)

    final_rows = []
    cats = [0, 0, 0]

    if to_audit and sf_path:
        engines = open_sf_pool(
            sf_path,
            {"Threads": 1, "Hash": 16, "UCI_LimitStrength": False},
            workers,
            min_workers=max(4, workers // 2),
        )
        active_w = len(engines)
        chunks = [to_audit[k::active_w] for k in range(active_w)]
        limit = chess.engine.Limit(depth=depth, time=movetime)

        def audit_worker(eng, items):
            out = []
            for fen, tok, lids, pi_puct, v_hyb, valid, root_q, rep_draw in items:
                b = chess.Board(fen)
                if b.outcome(claim_draw=True) is not None or not lids:
                    continue
                mpv = min(4, len(lids))
                infos = eng.analyse(b, limit, multipv=mpv)
                if not isinstance(infos, list):
                    infos = [infos]
                sf_pi, sf_wp, best_cp, move_cps = soft_sf_policy(lids, infos, b)
                pi_fin, v_fin, w, cat = blend_tactical_target(
                    lids, pi_puct, v_hyb, root_q, sf_pi, sf_wp, best_cp, move_cps, rep_draw=rep_draw
                )
                out.append((tok, np.asarray(lids, dtype=np.int16), pi_fin, v_fin, max(valid, 1.0), w, cat))
            return out

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=active_w) as pool:
                futs = [pool.submit(audit_worker, eng, ch) for eng, ch in zip(engines, chunks) if ch]
                for fut in concurrent.futures.as_completed(futs):
                    for row in fut.result():
                        cats[row[6]] += 1
                        final_rows.append(row[:6])
        finally:
            for eng in engines:
                try:
                    eng.quit()
                except Exception:
                    pass
            gc.collect()

    for _, tok, lids, pi_puct, v_hyb, valid, _, _ in unaudited:
        final_rows.append((tok, np.asarray(lids, dtype=np.int16), pi_puct, float(v_hyb), float(valid), 1.0))

    elapsed = round(time.monotonic() - t0, 1)
    n_aud = max(1, sum(cats))
    return final_rows, dict(
        total=len(final_rows),
        audited=sum(cats),
        agree_pct=round(100.0 * cats[0] / n_aud, 1),
        blindspot_pct=round(100.0 * cats[1] / n_aud, 1),
        rep_blunder_pct=round(100.0 * cats[2] / n_aud, 1),
        elapsed_s=elapsed,
    )


def save_rl_shard(path: Path, rows: list):
    tokens = np.stack([r[0] for r in rows]).astype(np.uint8)
    offsets = np.cumsum([0] + [len(r[1]) for r in rows]).astype(np.int64)
    ids = np.concatenate([r[1] for r in rows]).astype(np.int16)
    pi = np.concatenate([r[2] for r in rows]).astype(np.float32)
    value = np.array([r[3] for r in rows], dtype=np.float32)
    valid = np.array([r[4] for r in rows], dtype=np.float32)
    weight = np.array([r[5] for r in rows], dtype=np.float32)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, tokens=tokens, offsets=offsets, ids=ids, pi=pi, value=value, valid=valid, weight=weight)
    tmp.replace(path)


def load_rl_shards(paths: list[Path]):
    tok_l, off_l, ids_l, pi_l, val_l, vld_l, w_l = [], [], [], [], [], [], []
    base = 0
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            tok_l.append(d["tokens"])
            offs = d["offsets"].astype(np.int64)
            off_l.append(offs[:-1] + base)
            base += int(offs[-1])
            ids_l.append(d["ids"])
            pi_l.append(d["pi"])
            val_l.append(d["value"])
            vld_l.append(d["valid"])
            w_l.append(d["weight"])
    off_l.append(np.array([base], dtype=np.int64))
    return (
        np.concatenate(tok_l),
        np.concatenate(off_l),
        np.concatenate(ids_l),
        np.concatenate(pi_l),
        np.concatenate(val_l),
        np.concatenate(vld_l),
        np.concatenate(w_l),
    )


class AnchorPool:
    """Compact in-RAM pool of original Lichess supervised training positions (split == 0)."""

    def __init__(self, anchor_dir: Path, max_shards: int = 50, min_policy_cp: float = -600.0, mate_policy_weight: float = 1.5):
        paths = sorted(anchor_dir.glob("shard-*.npz"))[:max_shards]
        if not paths:
            raise FileNotFoundError(f"No anchor shard-*.npz in {anchor_dir}")
        tok_l, lbl_l, val_l, vld_l, pw_l = [], [], [], [], []
        for p in paths:
            with np.load(p, allow_pickle=False) as d:
                tr = d["split"] == 0
                tok = d["tokens"][tr, :69].astype(np.uint8)
                lbl = d["labels"][tr].astype(np.int16)
                cp = d["cp"][tr].astype(np.float32)
                mate = d["mate"][tr].astype(np.int16)
                val = np.full(len(tok), 0.5, dtype=np.float32)
                vld = np.zeros(len(tok), dtype=np.float32)
                has_mate = mate != 0
                val[has_mate] = (mate[has_mate] > 0).astype(np.float32)
                vld[has_mate] = 1.0
                has_cp = (~has_mate) & np.isfinite(cp)
                val[has_cp] = 1.0 / (1.0 + np.exp(-np.clip(cp[has_cp] / 400.0, -20.0, 20.0)))
                vld[has_cp] = 1.0
                pw = policy_weights(cp, mate, min_policy_cp=min_policy_cp, mate_policy_weight=mate_policy_weight)
                tok_l.append(tok)
                lbl_l.append(lbl)
                val_l.append(val)
                vld_l.append(vld)
                pw_l.append(pw)
        self.tokens = np.concatenate(tok_l, axis=0)
        self.labels = np.concatenate(lbl_l, axis=0)
        self.values = np.concatenate(val_l, axis=0)
        self.valids = np.concatenate(vld_l, axis=0)
        self.pol_weights = np.concatenate(pw_l, axis=0)
        print(f"Loaded {len(self.tokens):,} Lichess supervised anchor positions from {len(paths)} shards.", flush=True)

    def sample(self, n: int, rng: np.random.Generator, device: str, bit_shifts: torch.Tensor | None = None):
        idx = rng.integers(len(self.tokens), size=n)
        tok_np = self.tokens[idx]
        packed_np = np.stack([packed_mask_from_tokens(tok_np[i], validate=False) for i in range(n)], axis=0)
        if bit_shifts is not None:
            packed_t = torch.as_tensor(packed_np, dtype=torch.uint8, device=device)
            masks_t = ((packed_t.unsqueeze(-1) >> bit_shifts) & 1).bool().reshape(n, 1968)
        else:
            masks_np = np.unpackbits(packed_np, axis=1, bitorder="little").astype(np.bool_)
            masks_t = torch.as_tensor(masks_np, dtype=torch.bool, device=device)
        return (
            torch.as_tensor(tok_np, dtype=torch.long, device=device),
            masks_t,
            torch.as_tensor(self.labels[idx], dtype=torch.long, device=device),
            torch.as_tensor(self.values[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.valids[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.pol_weights[idx], dtype=torch.float32, device=device),
        )


def build_rl_sparse_batch_np(rl_off: np.ndarray, rl_ids: np.ndarray, rl_pi: np.ndarray, idx: np.ndarray):
    """Vectorized CSR gather of sparse RL legal masks and policy targets on CPU (1 H2D transfer)."""
    n_r = len(idx)
    starts = rl_off[idx]
    ends = rl_off[idx + 1]
    lengths = ends - starts
    mask_np = np.zeros((n_r, 1968), dtype=np.bool_)
    pi_np = np.zeros((n_r, 1968), dtype=np.float32)
    total_nnz = int(lengths.sum())
    if total_nnz > 0:
        row_ix = np.repeat(np.arange(n_r, dtype=np.int64), lengths)
        col_ix = np.concatenate([rl_ids[int(a):int(b)] for a, b in zip(starts, ends)]).astype(np.int64, copy=False)
        vals = np.concatenate([rl_pi[int(a):int(b)] for a, b in zip(starts, ends)])
        mask_np[row_ix, col_ix] = True
        pi_np[row_ix, col_ix] = vals
    return mask_np, pi_np


def train_puct32_round(
    best_path: Path,
    anchor_ckpt_path: Path,
    rl_data,
    anchor_pool: AnchorPool,
    out_dir: Path,
    steps: int = 800,
    micro_batch: int = 64,
    accum: int = 2,
    rl_frac: float = 0.70,
    lr: float = 3e-6,
    kl_weight: float = 0.20,
    value_weight: float = 1.50,
    anchor_weight: float = 0.35,
    ema_decay: float = 0.99,
    eval_every: int = 400,
    seed: int = 42,
):
    t0 = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda"
    if use_bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    rl_tok, rl_off, rl_ids, rl_pi, rl_val, rl_vld, rl_w = rl_data
    n_rl = len(rl_tok)

    model = load_policy_value(str(best_path), device, use_ema=True).train().requires_grad_(True)
    ema_model = deepcopy(model).eval().requires_grad_(False)
    anchor_raw = load_policy_value(str(anchor_ckpt_path), "cpu", use_ema=True).eval().requires_grad_(False)
    if use_bf16:
        anchor_model = FastPolicyValueBF16(anchor_raw).to(device).eval().requires_grad_(False)
        del anchor_raw
    else:
        anchor_model = anchor_raw.to(device)

    optimizer = build_adamw(model, lr=lr, weight_decay=0.01, decouple_wd=True)
    warmup = max(1, int(0.05 * steps))
    n_r = max(1, int(round(micro_batch * rl_frac)))
    n_a = max(1, micro_batch - n_r)
    bit_shifts = torch.arange(8, dtype=torch.uint8, device=device) if use_bf16 else None
    model_params = list(model.parameters())
    ema_params = list(ema_model.parameters())

    snapshots = []
    last_metrics = {}

    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        metrics_t = torch.zeros(4, dtype=torch.float32, device=device)

        for _ in range(accum):
            idx = rng.integers(n_rl, size=n_r)
            tok_r = torch.as_tensor(rl_tok[idx], dtype=torch.long, device=device)
            val_r = torch.as_tensor(rl_val[idx], dtype=torch.float32, device=device)
            vld_r = torch.as_tensor(rl_vld[idx], dtype=torch.float32, device=device)
            w_r = torch.as_tensor(rl_w[idx], dtype=torch.float32, device=device)
            mask_r_np, pi_r_np = build_rl_sparse_batch_np(rl_off, rl_ids, rl_pi, idx)
            mask_r = torch.as_tensor(mask_r_np, dtype=torch.bool, device=device)
            pi_r = torch.as_tensor(pi_r_np, dtype=torch.float32, device=device)

            tok_a, mask_a, mv_a, val_a, vld_a, pw_a = anchor_pool.sample(n_a, rng, device, bit_shifts=bit_shifts)
            tok_all = torch.cat([tok_r, tok_a], dim=0)

            with torch.no_grad():
                anc_logits_all, _ = anchor_model(tok_all)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
                logits_all, pred_val_all = model(tok_all)

            logits_r = logits_all[:n_r].float()
            val_pred_r = pred_val_all[:n_r].float()
            anc_logits_r = anc_logits_all[:n_r].float()

            logits_a = logits_all[n_r:].float()
            val_pred_a = pred_val_all[n_r:].float()
            anc_logits_a = anc_logits_all[n_r:].float()

            # 1. Weighted RL pruned/soft policy cross-entropy
            logp_r = logits_r.masked_fill(~mask_r, -1e9).log_softmax(-1)
            pol_per = -(pi_r * logp_r).sum(-1)
            loss_rl_pol = (pol_per * w_r).sum() / w_r.sum().clamp_min(1.0)

            # 2. Weighted RL hybrid/SF-calibrated value loss (high priority for 32-sim PUCT)
            val_w = w_r * vld_r
            val_per = F.binary_cross_entropy_with_logits(val_pred_r, val_r, reduction="none")
            loss_rl_val = (val_per * val_w).sum() / val_w.sum().clamp_min(1.0)

            # 3. Lichess supervised anchor loss (legal-masked, dead-lost-filtered policy + valid value)
            logp_a = logits_a.masked_fill(~mask_a, -1e9).log_softmax(-1)
            anc_ce_per = F.nll_loss(logp_a, mv_a, reduction="none")
            loss_anc_pol = (anc_ce_per * pw_a).sum() / pw_a.sum().clamp_min(1.0)
            val_per_a = F.binary_cross_entropy_with_logits(val_pred_a, val_a, reduction="none")
            loss_anc_val = (val_per_a * vld_a).sum() / vld_a.sum().clamp_min(1.0)
            loss_anc = loss_anc_pol + 0.5 * loss_anc_val

            # 4. Legal-masked KL anchor on both RL and playable Lichess states
            with torch.no_grad():
                anc_logp_r = anc_logits_r.masked_fill(~mask_r, -1e9).log_softmax(-1)
                anc_p_r = anc_logp_r.exp()
                anc_logp_a = anc_logits_a.masked_fill(~mask_a, -1e9).log_softmax(-1)
                anc_p_a = anc_logp_a.exp()
            kl_r = (anc_p_r * (anc_logp_r - logp_r)).sum(-1).mean()
            kl_a_per = (anc_p_a * (anc_logp_a - logp_a)).sum(-1)
            kl_a_mask = (pw_a > 0.0).float()
            kl_a = (kl_a_per * kl_a_mask).sum() / kl_a_mask.sum().clamp_min(1.0)
            loss_kl = 0.5 * (kl_r + kl_a)

            loss = (loss_rl_pol + value_weight * loss_rl_val + anchor_weight * loss_anc + kl_weight * loss_kl) / accum
            loss.backward()

            with torch.no_grad():
                metrics_t[0] += loss_rl_pol.detach() / accum
                metrics_t[1] += loss_rl_val.detach() / accum
                metrics_t[2] += loss_anc_pol.detach() / accum
                metrics_t[3] += loss_kl.detach() / accum

        torch.nn.utils.clip_grad_norm_(model_params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            if use_bf16:
                torch._foreach_lerp_(ema_params, model_params, 1.0 - ema_decay)
            else:
                for ep, mp in zip(ema_params, model_params):
                    ep.mul_(ema_decay).add_(mp, alpha=1.0 - ema_decay)

        m_cpu = metrics_t.cpu().numpy()
        tot_pol, tot_val, tot_anc, tot_kl = float(m_cpu[0]), float(m_cpu[1]), float(m_cpu[2]), float(m_cpu[3])
        if not all(math.isfinite(x) for x in (tot_pol, tot_val, tot_anc, tot_kl)):
            raise RuntimeError(f"Nonfinite loss at step {step}")

        last_metrics = dict(
            step=step,
            rl_pol=round(tot_pol, 4),
            rl_val=round(tot_val, 4),
            anc_pol=round(tot_anc, 4),
            kl=round(tot_kl, 4),
            lr=cur_lr,
        )
        if step == 1 or step % 200 == 0 or step == steps:
            print(
                f"    step {step:4d}/{steps}: rl_pol={tot_pol:.3f} rl_val={tot_val:.3f} "
                f"anc_pol={tot_anc:.3f} kl={tot_kl:.4f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
        if (step % eval_every == 0) or (step == steps):
            snap = out_dir / f"step-{step:04d}.pt"
            tmp = snap.with_suffix(".tmp")
            torch.save(
                dict(
                    config=asdict(model.config),
                    model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    ema={k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
                    step=step,
                    stage="puct32-dual-rl",
                    metrics=last_metrics,
                ),
                tmp,
            )
            tmp.replace(snap)
            snapshots.append(snap)

    del model, ema_model, anchor_model, optimizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return snapshots, last_metrics


def _eval_vs_sf(
    infer,
    sf_path: str,
    levels: list[int],
    pairs_per_level: int,
    seed: int,
    movetime: float,
    workers: int,
    simulations: int = 0,
    opening_fens=None,
    max_plies: int = 220,
):
    """Evaluate a model (either 0-search argmax or N-sim PUCT) against Stockfish UCI_Elo levels."""
    t0 = time.monotonic()
    boards, our_colors, game_levels = [], [], []
    for li, elo in enumerate(levels):
        ops = sample_opening_boards(pairs_per_level, seed + 1009 * (li + 1), opening_fens)
        for op in ops:
            boards.append(op.copy(stack=True))
            our_colors.append(chess.WHITE)
            game_levels.append(int(elo))
            boards.append(op.copy(stack=True))
            our_colors.append(chess.BLACK)
            game_levels.append(int(elo))

    raw_engines = open_sf_pool(
        sf_path,
        {"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": int(levels[0])},
        workers,
        min_workers=max(4, workers // 2),
    )
    engines = [[eng, int(levels[0])] for eng in raw_engines]
    active_w = len(engines)
    limit = chess.engine.Limit(time=movetime)

    def sf_chunk(w_idx, items):
        eng, cur_elo = engines[w_idx]
        res = []
        for gi, fen, target_elo in items:
            if target_elo != cur_elo:
                eng.configure({"UCI_Elo": int(target_elo)})
                cur_elo = int(target_elo)
            m = eng.play(chess.Board(fen), limit).move
            res.append((gi, m))
        engines[w_idx][1] = cur_elo
        return res

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=active_w) as pool:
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
                    if simulations > 0:
                        res = search(
                            [boards[i] for i in our_active],
                            infer,
                            simulations=simulations,
                            c_puct=1.5,
                            noise=0.0,
                            fpu_reduction=0.10,
                            return_best=True,
                        )
                        for i, (legal, _pi, best_idx) in zip(our_active, res):
                            boards[i].push(legal[int(best_idx)][0])
                    else:
                        preds = infer([boards[i] for i in our_active])
                        for i, (legal, prior, _) in zip(our_active, preds):
                            boards[i].push(legal[int(prior.argmax())][0])
                if sf_active:
                    chunks = [[] for _ in range(active_w)]
                    for k, gi in enumerate(sf_active):
                        chunks[k % active_w].append((gi, boards[gi].fen(), game_levels[gi]))
                    futs = [pool.submit(sf_chunk, w, chunks[w]) for w in range(active_w) if chunks[w]]
                    for fut in concurrent.futures.as_completed(futs):
                        for gi, m in fut.result():
                            if m is not None and m in boards[gi].legal_moves:
                                boards[gi].push(m)
    finally:
        for eng, _ in engines:
            try:
                eng.quit()
            except Exception:
                pass
        gc.collect()

    by_lvl = {int(e): [] for e in levels}
    all_scores = []
    for b, col, elo in zip(boards, our_colors, game_levels):
        out = b.outcome(claim_draw=True)
        if out is None:
            continue
        s = 0.5 if out.winner is None else (1.0 if out.winner == col else 0.0)
        by_lvl[elo].append(s)
        all_scores.append(s)

    total_score = sum(all_scores) / max(1, len(all_scores))
    lvl_scores = {str(e): round(sum(v) / max(1, len(v)), 4) for e, v in by_lvl.items()}
    return dict(
        total_games=len(all_scores),
        total_score=round(total_score, 4),
        levels=lvl_scores,
        elapsed_s=round(time.monotonic() - t0, 1),
    )


def _eval_h2h_puct(
    infer_cand,
    infer_best,
    pairs: int,
    seed: int,
    simulations: int = 32,
    opening_fens=None,
    max_plies: int = 220,
):
    """Paired color-swapped H2H match at N-sim PUCT between candidate and current best."""
    t0 = time.monotonic()
    ops = sample_opening_boards(pairs, seed, opening_fens)
    boards, cand_colors = [], []
    for op in ops:
        boards.append(op.copy(stack=True))
        cand_colors.append(chess.WHITE)
        boards.append(op.copy(stack=True))
        cand_colors.append(chess.BLACK)

    for _ in range(max_plies):
        c_idx, b_idx = [], []
        for i, b in enumerate(boards):
            if b.outcome(claim_draw=True) is not None:
                continue
            if b.turn == cand_colors[i]:
                c_idx.append(i)
            else:
                b_idx.append(i)
        if not c_idx and not b_idx:
            break
        if c_idx:
            res = search([boards[i] for i in c_idx], infer_cand, simulations=simulations, c_puct=1.5, noise=0.0, fpu_reduction=0.10, return_best=True)
            for i, (legal, _pi, best_idx) in zip(c_idx, res):
                boards[i].push(legal[int(best_idx)][0])
        if b_idx:
            res = search([boards[i] for i in b_idx], infer_best, simulations=simulations, c_puct=1.5, noise=0.0, fpu_reduction=0.10, return_best=True)
            for i, (legal, _pi, best_idx) in zip(b_idx, res):
                boards[i].push(legal[int(best_idx)][0])

    scores = []
    for b, col in zip(boards, cand_colors):
        out = b.outcome(claim_draw=True)
        if out is None:
            continue
        scores.append(0.5 if out.winner is None else (1.0 if out.winner == col else 0.0))
    return dict(
        games=len(scores),
        score=round(sum(scores) / max(1, len(scores)), 4),
        elapsed_s=round(time.monotonic() - t0, 1),
    )


def _eval_h2h_0search(
    infer_cand,
    infer_best,
    pairs: int,
    seed: int,
    opening_fens=None,
    max_plies: int = 220,
):
    """Paired color-swapped H2H match at 0-search (pure legal argmax) between candidate and best."""
    t0 = time.monotonic()
    ops = sample_opening_boards(pairs, seed, opening_fens)
    boards, cand_colors = [], []
    for op in ops:
        boards.append(op.copy(stack=True))
        cand_colors.append(chess.WHITE)
        boards.append(op.copy(stack=True))
        cand_colors.append(chess.BLACK)

    for _ in range(max_plies):
        c_idx, b_idx = [], []
        for i, b in enumerate(boards):
            if b.outcome(claim_draw=True) is not None:
                continue
            if b.turn == cand_colors[i]:
                c_idx.append(i)
            else:
                b_idx.append(i)
        if not c_idx and not b_idx:
            break
        if c_idx:
            preds = infer_cand([boards[i] for i in c_idx])
            for i, (legal, prior, _) in zip(c_idx, preds):
                boards[i].push(legal[int(prior.argmax())][0])
        if b_idx:
            preds = infer_best([boards[i] for i in b_idx])
            for i, (legal, prior, _) in zip(b_idx, preds):
                boards[i].push(legal[int(prior.argmax())][0])

    scores = []
    for b, col in zip(boards, cand_colors):
        out = b.outcome(claim_draw=True)
        if out is None:
            continue
        scores.append(0.5 if out.winner is None else (1.0 if out.winner == col else 0.0))
    return dict(
        games=len(scores),
        score=round(sum(scores) / max(1, len(scores)), 4),
        elapsed_s=round(time.monotonic() - t0, 1),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init-checkpoint", required=True)
    ap.add_argument("--anchor-checkpoint", required=True)
    ap.add_argument("--anchor-data", required=True)
    ap.add_argument("--opening-book", required=True)
    ap.add_argument("--stockfish", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--duration-hours", type=float, default=0.0, help="Run duration in hours (<=0 means run indefinitely)")
    ap.add_argument("--max-rounds", type=int, default=0, help="If >0, stop after this many rounds")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--selfplay-games", type=int, default=96)
    ap.add_argument("--selfplay-parallel", type=int, default=96)
    ap.add_argument("--full-sims", type=int, default=192)
    ap.add_argument("--fast-sims", type=int, default=32)
    ap.add_argument("--full-frac", type=float, default=0.30)
    ap.add_argument("--max-audit", type=int, default=2500)
    ap.add_argument("--audit-depth", type=int, default=12)
    ap.add_argument("--audit-time", type=float, default=0.05)
    ap.add_argument("--window-rounds", type=int, default=16)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--micro-batch", type=int, default=64)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--kl-weight", type=float, default=0.20)
    ap.add_argument("--value-weight", type=float, default=1.50)
    ap.add_argument("--gate-sf32-pairs", type=int, default=16)
    ap.add_argument("--gate-h2h32-pairs", type=int, default=32)
    ap.add_argument("--gate-h2h0-pairs", type=int, default=64)
    ap.add_argument("--gate-sf0-pairs", type=int, default=20)
    ap.add_argument("--min-joint-gain", type=float, default=0.020)
    ap.add_argument("--min-h2h32", type=float, default=0.515)
    ap.add_argument("--min-h2h0", type=float, default=0.495)
    ap.add_argument("--max-sf-drop", type=float, default=0.040)
    ap.add_argument("--max-kl", type=float, default=0.055, help="Hard KL ceiling for promotion (<=0 disables)")
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    out_root = Path(args.output)
    shards_dir = out_root / "shards"
    promoted_dir = out_root / "promoted"
    tmp_dir = out_root / "tmp"
    for d in (out_root, shards_dir, promoted_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    best_path = out_root / "best.pt"
    progress_path = out_root / "progress.jsonl"
    if not best_path.is_file():
        shutil.copy2(args.init_checkpoint, best_path)

    round_num = 0
    promotions_total = 0
    if progress_path.is_file():
        for line in progress_path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                round_num = max(round_num, int(d.get("round", 0)))
                if d.get("promoted"):
                    promotions_total += 1

    opening_fens = [ln.strip() for ln in Path(args.opening_book).read_text().splitlines() if ln.strip()]
    print(f"Loaded {len(opening_fens):,} balanced Lichess opening FENs.", flush=True)
    anchor_pool = AnchorPool(Path(args.anchor_data), max_shards=50)

    deadline = math.inf if args.duration_hours <= 0 else (time.monotonic() + args.duration_hours * 3600.0)
    dur_label = "unlimited" if math.isinf(deadline) else f"{args.duration_hours:.1f}h"
    sf32_levels = [2300, 2550]
    sf0_levels = [1600, 1900, 2200]
    rounds_done = 0
    consecutive_errors = 0

    print(
        f"\n=== Starting Dual-Mode PUCT-32 + Searchless RL "
        f"({dur_label}, full={args.full_sims}sim/{args.full_frac*100:.0f}%, "
        f"fast={args.fast_sims}sim, workers={args.workers}, round={round_num+1}, promos={promotions_total}) ===",
        flush=True,
    )

    while time.monotonic() < deadline:
        if args.max_rounds > 0 and rounds_done >= args.max_rounds:
            break
        next_round = round_num + 1
        r_t0 = time.monotonic()
        rem_str = "no stop time" if math.isinf(deadline) else f"{max(0.0, (deadline - r_t0) / 3600.0):.2f}h remaining"
        print(f"\n==================== ROUND {next_round:03d} ({rem_str}) ====================", flush=True)

        try:
            # 1. Self-play with KataGo playout cap randomization + policy target pruning
            best_model = load_policy_value(str(best_path), "cuda", use_ema=True)
            infer_best = Network(best_model, "cuda", batch_size=256)
            recorded, sp_stats = playout_cap_selfplay(
                infer_best,
                games=args.selfplay_games,
                parallel=args.selfplay_parallel,
                full_sims=args.full_sims,
                fast_sims=args.fast_sims,
                full_frac=args.full_frac,
                seed=args.seed + 10000 + next_round,
                opening_fens=opening_fens,
            )
            del best_model, infer_best
            gc.collect()
            torch.cuda.empty_cache()
            print(
                f"  [1/4 SELF-PLAY {args.full_sims}/{args.fast_sims}sim] games={sp_stats['games']} "
                f"full_positions={sp_stats['positions']:,} results={sp_stats['results']} ({sp_stats['elapsed_s']}s)",
                flush=True,
            )

            # 2. Soft Stockfish 19 MultiPV=4 tactical blind-spot repair (matched cp/400 scale)
            rows, audit_stats = audit_positions_with_sf19(
                recorded,
                args.stockfish,
                max_audit=args.max_audit,
                depth=args.audit_depth,
                movetime=args.audit_time,
                workers=args.workers,
                seed=args.seed + 20000 + next_round,
            )
            shard_path = shards_dir / f"round-{next_round:03d}.npz"
            save_rl_shard(shard_path, rows)
            print(
                f"  [2/4 SF19 SOFT AUDIT d{args.audit_depth} MPV4] saved={audit_stats['total']:,} "
                f"(audited={audit_stats['audited']:,}: agree={audit_stats['agree_pct']}% "
                f"blindspot={audit_stats['blindspot_pct']}% rep={audit_stats['rep_blunder_pct']}%) ({audit_stats['elapsed_s']}s)",
                flush=True,
            )

            # 3. Dual-anchored BF16 training (70% RL sliding window + 30% Lichess anchor)
            recent_shards = sorted(shards_dir.glob("round-*.npz"))[-args.window_rounds:]
            rl_data = load_rl_shards(recent_shards)
            round_steps = min(args.steps, max(200, int(round(2.5 * len(rl_data[0]) / (args.micro_batch * args.accum * 0.70)))))
            round_eval_every = min(args.eval_every, round_steps)
            print(
                f"  [3/4 TRAIN 70/30] rl_pool={len(rl_data[0]):,} ({len(recent_shards)} shards) "
                f"+ 30% Lichess anchor | steps={round_steps} (kl={args.kl_weight}, val_w={args.value_weight})",
                flush=True,
            )
            for p in tmp_dir.glob("*.pt"):
                p.unlink(missing_ok=True)
            snaps, train_metrics = train_puct32_round(
                best_path=best_path,
                anchor_ckpt_path=Path(args.anchor_checkpoint),
                rl_data=rl_data,
                anchor_pool=anchor_pool,
                out_dir=tmp_dir,
                steps=round_steps,
                micro_batch=args.micro_batch,
                accum=args.accum,
                lr=args.lr,
                kl_weight=args.kl_weight,
                value_weight=args.value_weight,
                eval_every=round_eval_every,
                seed=args.seed + 30000 + next_round,
            )

            # 4. H2H-primary dual-mode promotion gate: 32-sim PUCT + 0-search argmax
            gate_seed = args.seed + 50000 + next_round * 17
            best_model = load_policy_value(str(best_path), "cuda", use_ema=True)
            infer_best = Network(best_model, "cuda", batch_size=256)
            best_sf32 = _eval_vs_sf(
                infer_best, args.stockfish, sf32_levels, args.gate_sf32_pairs,
                gate_seed, movetime=0.08, workers=args.workers, simulations=32, opening_fens=opening_fens,
            )
            best_sf0 = _eval_vs_sf(
                infer_best, args.stockfish, sf0_levels, args.gate_sf0_pairs,
                gate_seed + 500, movetime=0.06, workers=args.workers, simulations=0, opening_fens=opening_fens,
            )
            print(
                f"  [4/4 DUAL GATE] BEST: SF32={best_sf32['total_score']*100:.2f}% {best_sf32['levels']} "
                f"({best_sf32['elapsed_s']}s) | SF0={best_sf0['total_score']*100:.2f}% {best_sf0['levels']} "
                f"({best_sf0['elapsed_s']}s)",
                flush=True,
            )

            best_cand = None
            best_dec = None
            best_cand_info = None
            for sp in snaps:
                snap_meta = torch.load(str(sp), map_location="cpu", weights_only=True)
                snap_kl = float(snap_meta.get("metrics", {}).get("kl", train_metrics.get("kl", 0.0)))
                del snap_meta
                cand_model = load_policy_value(str(sp), "cuda", use_ema=True)
                infer_cand = Network(cand_model, "cuda", batch_size=256)
                c_h2h32 = _eval_h2h_puct(
                    infer_cand, infer_best, args.gate_h2h32_pairs,
                    gate_seed + 900, simulations=32, opening_fens=opening_fens,
                )
                c_h2h0 = _eval_h2h_0search(
                    infer_cand, infer_best, args.gate_h2h0_pairs,
                    gate_seed + 1300, opening_fens=opening_fens,
                )
                c_sf32 = _eval_vs_sf(
                    infer_cand, args.stockfish, sf32_levels, args.gate_sf32_pairs,
                    gate_seed, movetime=0.08, workers=args.workers, simulations=32, opening_fens=opening_fens,
                )
                c_sf0 = _eval_vs_sf(
                    infer_cand, args.stockfish, sf0_levels, args.gate_sf0_pairs,
                    gate_seed + 500, movetime=0.06, workers=args.workers, simulations=0, opening_fens=opening_fens,
                )
                del cand_model, infer_cand
                gc.collect()
                torch.cuda.empty_cache()

                dec = dual_gate_decision(
                    best_sf32["total_score"], c_sf32["total_score"], c_h2h32["score"],
                    best_sf0["total_score"], c_sf0["total_score"], h2h_0=c_h2h0["score"],
                    min_joint_gain=args.min_joint_gain, min_h2h32=args.min_h2h32,
                    min_h2h0=args.min_h2h0, max_sf_drop=args.max_sf_drop,
                    kl=snap_kl, max_kl=args.max_kl,
                )
                print(
                    f"    CAND {sp.name}: H2H32={c_h2h32['score']*100:.1f}% (SF32={c_sf32['total_score']*100:.1f}%, "
                    f"dSF={dec['delta_sf32']*100:+.1f}%) | H2H0={c_h2h0['score']*100:.1f}% "
                    f"(SF0={c_sf0['total_score']*100:.1f}%, dSF={dec['delta_sf0']*100:+.1f}%) | "
                    f"kl={snap_kl:.4f} | joint_h2h={dec['joint_gain']*100:+.2f}%",
                    flush=True,
                )
                if best_dec is None or (dec["promoted"], dec["joint_gain"]) > (best_dec["promoted"], best_dec["joint_gain"]):
                    best_cand = sp
                    best_dec = dec
                    best_cand_info = dict(sf32=c_sf32, h2h32=c_h2h32, h2h0=c_h2h0, sf0=c_sf0)

            del best_model, infer_best
            gc.collect()
            torch.cuda.empty_cache()
        except (TimeoutError, chess.engine.EngineTerminatedError, OSError) as exc:
            consecutive_errors += 1
            print(
                f"  [WARN] Round {next_round:03d} hit transient engine error ({type(exc).__name__}: {exc}); "
                f"retry {consecutive_errors}/5 after 20s...",
                flush=True,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if consecutive_errors >= 5:
                raise
            time.sleep(20.0)
            continue

        consecutive_errors = 0
        round_num = next_round
        rounds_done += 1

        promoted = bool(best_dec and best_dec["promoted"])
        promoted_file = None
        if promoted:
            promotions_total += 1
            tmp_best = best_path.with_suffix(".tmp")
            shutil.copy2(best_cand, tmp_best)
            tmp_best.replace(best_path)
            promoted_file = promoted_dir / f"round-{round_num:03d}-{best_cand.stem}.pt"
            shutil.copy2(best_cand, promoted_file)
            print(
                f"  >>> PROMOTED #{promotions_total}: {promoted_file.name} -> best.pt "
                f"(joint_h2h={best_dec['joint_gain']*100:+.2f}%, H2H32={best_dec['h2h_32']*100:.1f}%, "
                f"H2H0={best_dec['h2h_0']*100:.1f}%) <<<",
                flush=True,
            )
        else:
            print(
                f"  --- KEPT best.pt (joint_h2h={best_dec['joint_gain']*100:+.2f}%, "
                f"H2H32={best_dec['h2h_32']*100:.1f}%, H2H0={best_dec['h2h_0']*100:.1f}%) ---",
                flush=True,
            )

        for p in tmp_dir.glob("*.pt"):
            p.unlink(missing_ok=True)

        # Every 3rd promotion, run official Stockfish 19 Elo ladder for BOTH 32-sim PUCT & 0-search
        official_elo = None
        if promoted and (promotions_total % 3 == 0):
            official_elo = {}
            elo_script = str(ROOT / "scripts" / "elo_test_stockfish.py")
            for mode_tag, sims, p_pairs in (("puct32", 32, 16), ("searchless", 0, 30)):
                rep_path = out_root / f"elo_{mode_tag}_promo{promotions_total:02d}_r{round_num:03d}.json"
                print(f"  [OFFICIAL SF19 LADDER: {mode_tag}] -> {rep_path.name} ...", flush=True)
                subprocess.run(
                    [
                        sys.executable, "-u", elo_script,
                        "--checkpoint", str(best_path),
                        "--stockfish", str(args.stockfish),
                        "--output", str(rep_path),
                        "--device", "cuda",
                        "--simulations", str(sims),
                        "--movetime", "0.10",
                        "--workers", str(args.workers),
                        "--bracket-pairs", "12",
                        "--precision-pairs", str(p_pairs),
                    ],
                    check=False,
                )
                if rep_path.is_file():
                    dr = json.loads(rep_path.read_text())
                    official_elo[mode_tag] = dict(mle_elo=dr.get("mle_elo"), ci=dr.get("mle_95ci"))
            print(f"  [OFFICIAL DUAL MILESTONE ELO] {official_elo}", flush=True)

        entry = dict(
            round=round_num,
            ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            elapsed_s=round(time.monotonic() - r_t0, 1),
            selfplay=sp_stats,
            audit=audit_stats,
            rl_pool=len(rl_data[0]),
            train=train_metrics,
            gate_best=dict(sf32=best_sf32, sf0=best_sf0),
            gate_cand=best_cand_info,
            decision=best_dec,
            promoted=promoted,
            promoted_file=str(promoted_file) if promoted_file else None,
            official_elo=official_elo,
        )
        with progress_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    print(f"\n=== Finished Dual-Mode PUCT-32 + Searchless RL ({rounds_done} rounds, {promotions_total} promotions) ===", flush=True)


if __name__ == "__main__":
    main()
