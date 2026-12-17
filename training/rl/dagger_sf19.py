"""Local 24-hour Stockfish 19 DAgger training loop for searchless Pawnstar (0-search argmax).

Each round:
  1. Play on-policy games of current best.pt (pure legal argmax) vs multi-level Stockfish 19
     (1500 / 1800 / 2100 / 2400) across balanced Lichess openings + startpos.
  2. Coach every position our bot moved in with full-strength Stockfish 19 (MultiPV=2, depth 12)
     using parallel CPU workers, upweighting blunders/disagreements (0.5x / 1.0x / 3.0x).
  3. Fine-tune in BF16 on 50% sliding-window DAgger positions + 50% original Lichess supervised
     anchor positions (zero catastrophic forgetting) with light KL anchor to 182550 and EMA=0.99.
  4. Gate promotions on identical fresh 160-game multi-level Stockfish 19 matches
     (40 games each @ SF 1500, 1800, 2050, 2300) comparing candidate vs current best.pt.
"""
import argparse
import concurrent.futures
from copy import deepcopy
from dataclasses import asdict
import gc
import json
import math
import os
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

# Precomputed bitboard move lookup tables (exact parity with preprocess.core.MOVE_ID)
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


def move_to_canonical_id(board: chess.Board, move: chess.Move) -> int:
    lut = _MOVE_ID_BLACK if board.turn == chess.BLACK else _MOVE_ID_WHITE
    return lut[(move.from_square, move.to_square, move.promotion)]


def tokens_to_legal_mask(tokens: np.ndarray) -> np.ndarray:
    packed = packed_mask_from_tokens(tokens, validate=False)
    return np.unpackbits(packed[None], axis=1, bitorder="little")[0].astype(np.bool_)


def score_to_winprob_and_cp(pov_score):
    if pov_score.is_mate():
        m = pov_score.mate()
        if m is not None and m > 0:
            return 1.0, 10000.0
        return 0.0, -10000.0
    cp = float(pov_score.score(mate_score=10000))
    val = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, cp / 400.0))))
    return val, cp


def load_policy_value(path: str, device: str = "cuda", use_ema: bool = True) -> PolicyValue:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = PolicyValue(Config(**state["config"]))
    model.load_state_dict(state["ema"] if (use_ema and "ema" in state) else state["model"])
    return model.to(device).eval()


class ArgmaxBatcher:
    def __init__(self, model: PolicyValue, device: str = "cuda", batch_size: int = 256):
        self.model = model
        self.device = torch.device(device)
        self.batch_size = batch_size

    @torch.inference_mode()
    def select_moves(self, boards, explore_probs=None, rng=None):
        """Returns list of (chess.Move, canonical_move_id) per board."""
        if not boards:
            return []
        self.model.eval()
        out = []
        for start in range(0, len(boards), self.batch_size):
            chunk = boards[start:start + self.batch_size]
            tokens = torch.as_tensor(
                np.stack([encode_board_fast(b) for b in chunk]),
                dtype=torch.long,
                device=self.device,
            )
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits, _ = self.model(tokens)
            logits_cpu = logits.float().cpu().numpy()
            for idx, (board, row) in enumerate(zip(chunk, logits_cpu)):
                legal = legal_ids_fast(board)
                ids = [mid for _, mid in legal]
                vals = row[ids]
                g_idx = start + idx
                ep = explore_probs[g_idx] if explore_probs is not None else 0.0
                if ep > 0.0 and len(legal) >= 2 and rng is not None and rng.random() < ep:
                    top2 = np.argpartition(vals, -2)[-2:]
                    best_local = int(top2[0] if vals[top2[0]] < vals[top2[1]] else top2[1])
                else:
                    best_local = int(np.argmax(vals))
                out.append(legal[best_local])
        return out


def sample_opening_boards(n_pairs: int, seed: int, opening_fens=None, book_frac: float = 0.70):
    rng = np.random.default_rng(seed)
    boards = []
    for _ in range(n_pairs):
        r = rng.random()
        if opening_fens and r < book_frac:
            b = chess.Board(opening_fens[int(rng.integers(len(opening_fens)))])
            if b.outcome(claim_draw=True) is None:
                boards.append(b)
                continue
        # Otherwise 4..6 random legal plies (diverse non-terminal openings)
        b = chess.Board()
        plies = int(rng.integers(4, 7))
        for _ in range(plies):
            if b.outcome(claim_draw=True) is not None:
                b = chess.Board()
                break
            ms = list(b.legal_moves)
            b.push(ms[int(rng.integers(len(ms)))])
        if b.outcome(claim_draw=True) is not None:
            b = chess.Board()
        boards.append(b)
    return boards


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
    """Open Stockfish engines sequentially to avoid commit-limit spikes on Windows."""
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


def play_games_vs_sf(
    batcher: ArgmaxBatcher,
    sf_path: str,
    levels,
    pairs_per_level: int,
    seed: int,
    movetime: float,
    max_plies: int,
    workers: int,
    opening_fens=None,
    explore_plies: int = 0,
    explore_prob: float = 0.0,
    collect_positions: bool = False,
):
    """Play color-swapped paired games across multiple Stockfish UCI_Elo levels."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    boards, our_colors, game_levels, game_plies = [], [], [], []
    for lvl_idx, elo in enumerate(levels):
        ops = sample_opening_boards(pairs_per_level, seed + 1009 * (lvl_idx + 1), opening_fens)
        for op in ops:
            boards.append(op.copy(stack=True))
            our_colors.append(chess.WHITE)
            game_levels.append(int(elo))
            game_plies.append(0)
            boards.append(op.copy(stack=True))
            our_colors.append(chess.BLACK)
            game_levels.append(int(elo))
            game_plies.append(0)

    recorded = []  # (fen, bot_move_id, rep_draw)
    raw_engines = open_sf_pool(
        sf_path,
        {"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": int(levels[0])},
        workers,
        min_workers=max(4, workers // 2),
    )
    engines = [(eng, int(levels[0])) for eng in raw_engines]
    workers = len(engines)

    limit = chess.engine.Limit(time=movetime)

    def sf_chunk(w_idx, items):
        eng, cur_elo = engines[w_idx]
        res = []
        for gi, fen, target_elo in items:
            if target_elo != cur_elo:
                eng.configure({"UCI_Elo": int(target_elo)})
                cur_elo = int(target_elo)
            b = chess.Board(fen)
            m = eng.play(b, limit).move
            res.append((gi, m))
        engines[w_idx] = (eng, cur_elo)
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
                    ep = [explore_prob if game_plies[i] < explore_plies else 0.0 for i in our_active]
                    chosen = batcher.select_moves([boards[i] for i in our_active], explore_probs=ep, rng=rng)
                    for i, (move, mid) in zip(our_active, chosen):
                        if collect_positions:
                            b = boards[i]
                            b.push(move)
                            rep_draw = bool(
                                b.is_repetition(2)
                                or b.is_repetition(3)
                                or b.can_claim_threefold_repetition()
                                or b.is_stalemate()
                            )
                            b.pop()
                            recorded.append((b.fen(en_passant="fen"), int(mid), rep_draw))
                        boards[i].push(move)
                        game_plies[i] += 1
                if sf_active:
                    # Group by target_elo to minimize UCI_Elo reconfigure calls
                    sf_active.sort(key=lambda idx: game_levels[idx])
                    chunks = [[] for _ in range(workers)]
                    for k, i in enumerate(sf_active):
                        chunks[k % workers].append((i, boards[i].fen(), game_levels[i]))
                    futs = [pool.submit(sf_chunk, w, chunks[w]) for w in range(workers) if chunks[w]]
                    for fut in concurrent.futures.as_completed(futs):
                        for i, m in fut.result():
                            if m is not None and m in boards[i].legal_moves:
                                boards[i].push(m)
                                game_plies[i] += 1
    finally:
        for eng, _ in engines:
            try:
                eng.quit()
            except Exception:
                pass

    by_level = {}
    all_scores = []
    for elo in levels:
        by_level[int(elo)] = dict(w=0, d=0, l=0, trunc=0, scores=[])
    for b, col, elo in zip(boards, our_colors, game_levels):
        out = b.outcome(claim_draw=True)
        entry = by_level[int(elo)]
        if out is None:
            entry["trunc"] += 1
        elif out.winner is None:
            entry["d"] += 1
            entry["scores"].append(0.5)
            all_scores.append(0.5)
        elif out.winner == col:
            entry["w"] += 1
            entry["scores"].append(1.0)
            all_scores.append(1.0)
        else:
            entry["l"] += 1
            entry["scores"].append(0.0)
            all_scores.append(0.0)

    level_summary = {}
    for elo, e in by_level.items():
        n = len(e["scores"])
        sc = sum(e["scores"]) / n if n else 0.5
        level_summary[str(elo)] = dict(
            games=n, wins=e["w"], draws=e["d"], losses=e["l"],
            truncated=e["trunc"], score=round(sc, 4),
        )
    total_score = sum(all_scores) / len(all_scores) if all_scores else 0.5
    stats = dict(
        total_games=len(all_scores),
        total_score=round(total_score, 4),
        levels=level_summary,
        elapsed_s=round(time.monotonic() - t0, 1),
    )
    return stats, recorded


def coach_positions_with_sf19(
    recorded,
    sf_path: str,
    max_positions: int,
    coach_depth: int,
    coach_time: float,
    workers: int,
    seed: int,
):
    """Label deduplicated on-policy positions using full-strength Stockfish 19 (MultiPV=2)."""
    t0 = time.monotonic()
    # Deduplicate by FEN (preserving a random representative bot_move)
    rng = np.random.default_rng(seed)
    idx_perm = rng.permutation(len(recorded))
    seen = set()
    selected = []
    for idx in idx_perm:
        item = recorded[int(idx)]
        fen, bot_mid = item[0], item[1]
        rep_draw = item[2] if len(item) > 2 else False
        if fen in seen:
            continue
        seen.add(fen)
        selected.append((fen, bot_mid, rep_draw))
        if len(selected) >= max_positions:
            break

    engines = open_sf_pool(
        sf_path,
        {"Threads": 1, "Hash": 16, "UCI_LimitStrength": False},
        workers,
        min_workers=max(4, workers // 2),
    )
    active_workers = len(engines)
    chunks = [[] for _ in range(active_workers)]
    for k, item in enumerate(selected):
        chunks[k % active_workers].append(item)

    limit = chess.engine.Limit(depth=coach_depth, time=coach_time)

    def label_worker(eng, items):
        if not items:
            return []
        out = []
        for fen, bot_mid, rep_draw in items:
            b = chess.Board(fen)
            if b.outcome(claim_draw=True) is not None:
                continue
            legal = legal_ids_fast(b)
            if not legal:
                continue
            mpv = min(2, len(legal))
            infos = eng.analyse(b, limit, multipv=mpv)
            if not isinstance(infos, list):
                infos = [infos]
            if not infos or "pv" not in infos[0] or not infos[0]["pv"]:
                continue
            best_move = infos[0]["pv"][0]
            if best_move not in b.legal_moves:
                continue
            best_mid = move_to_canonical_id(b, best_move)
            val1, cp1 = score_to_winprob_and_cp(infos[0]["score"].pov(b.turn))
            # Blunder / repetition-draw punishment weighting
            if rep_draw and cp1 >= 100.0 and bot_mid != best_mid:
                w = 5.0
                cat = 2  # severely punish throwing away a winning game by repetition/stalemate!
            elif bot_mid == best_mid:
                w = 0.5
                cat = 0  # exact match
            else:
                is_close = False
                if len(infos) > 1 and "pv" in infos[1] and infos[1]["pv"]:
                    m2 = infos[1]["pv"][0]
                    if m2 in b.legal_moves and move_to_canonical_id(b, m2) == bot_mid:
                        _, cp2 = score_to_winprob_and_cp(infos[1]["score"].pov(b.turn))
                        if abs(cp1 - cp2) < 50.0:
                            is_close = True
                if is_close:
                    w = 1.0
                    cat = 1  # close 2nd choice
                else:
                    w = 3.0
                    cat = 2  # mistake / blunder
            tok = encode_board_fast(b)
            lids = np.array([mid for _, mid in legal], dtype=np.int16)
            out.append((tok, lids, int(best_mid), float(val1), float(w), cat))
        return out

    labeled = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=active_workers) as pool:
            futs = [pool.submit(label_worker, eng, ch) for eng, ch in zip(engines, chunks) if ch]
            for fut in concurrent.futures.as_completed(futs):
                labeled.extend(fut.result())
    finally:
        for eng in engines:
            try:
                eng.quit()
            except Exception:
                pass
        gc.collect()

    cats = [x[5] for x in labeled]
    n = max(1, len(labeled))
    summary = dict(
        positions=len(labeled),
        exact_match_pct=round(100.0 * cats.count(0) / n, 1),
        close_2nd_pct=round(100.0 * cats.count(1) / n, 1),
        mistake_pct=round(100.0 * cats.count(2) / n, 1),
        elapsed_s=round(time.monotonic() - t0, 1),
    )
    return labeled, summary


def save_dagger_shard(path: Path, labeled):
    tokens = np.stack([x[0] for x in labeled]).astype(np.uint8)
    offsets = np.cumsum([0] + [len(x[1]) for x in labeled]).astype(np.int64)
    legal_ids = np.concatenate([x[1] for x in labeled]).astype(np.int16)
    labels = np.array([x[2] for x in labeled], dtype=np.int16)
    values = np.array([x[3] for x in labeled], dtype=np.float32)
    weights = np.array([x[4] for x in labeled], dtype=np.float32)
    np.savez_compressed(
        path,
        tokens=tokens,
        offsets=offsets,
        legal_ids=legal_ids,
        labels=labels,
        values=values,
        weights=weights,
    )


def load_dagger_shards(shard_paths):
    tokens_l, labels_l, values_l, weights_l = [], [], [], []
    legal_slices = []
    for sp in shard_paths:
        with np.load(sp, allow_pickle=False) as d:
            tok = d["tokens"]
            off = d["offsets"]
            lids = d["legal_ids"]
            tokens_l.append(tok)
            labels_l.append(d["labels"])
            values_l.append(d["values"])
            weights_l.append(d["weights"])
            for i in range(len(tok)):
                legal_slices.append(lids[int(off[i]):int(off[i + 1])].copy())
    return (
        np.concatenate(tokens_l, axis=0),
        legal_slices,
        np.concatenate(labels_l, axis=0),
        np.concatenate(values_l, axis=0),
        np.concatenate(weights_l, axis=0),
    )


class AnchorPool:
    """In-RAM pool of original Lichess supervised train positions (~500k rows, ~40 MB RAM)."""
    def __init__(self, anchor_dir: Path, min_policy_cp: float = -600.0, mate_policy_weight: float = 1.5):
        shards = sorted(anchor_dir.glob("shard-*.npz"))
        if not shards:
            raise FileNotFoundError(f"No anchor shards in {anchor_dir}")
        tok_l, lbl_l, val_l, valid_l, pw_l = [], [], [], [], []
        for sp in shards:
            with np.load(sp, allow_pickle=False) as d:
                tr = d["split"] == 0
                tok = d["tokens"][tr, :69].astype(np.uint8)
                lbl = d["labels"][tr].astype(np.int16)
                cp = d["cp"][tr].astype(np.float32)
                mate = d["mate"][tr].astype(np.int16)
                val = np.full(len(tok), 0.5, dtype=np.float32)
                valid = np.zeros(len(tok), dtype=np.float32)
                has_mate = mate != 0
                val[has_mate] = (mate[has_mate] > 0).astype(np.float32)
                valid[has_mate] = 1.0
                has_cp = (~has_mate) & np.isfinite(cp)
                val[has_cp] = 1.0 / (1.0 + np.exp(-np.clip(cp[has_cp] / 400.0, -20.0, 20.0)))
                valid[has_cp] = 1.0
                pw = policy_weights(cp, mate, min_policy_cp=min_policy_cp, mate_policy_weight=mate_policy_weight)
                tok_l.append(tok)
                lbl_l.append(lbl)
                val_l.append(val)
                valid_l.append(valid)
                pw_l.append(pw)
        self.tokens = np.concatenate(tok_l, axis=0)
        self.labels = np.concatenate(lbl_l, axis=0)
        self.values = np.concatenate(val_l, axis=0)
        self.valids = np.concatenate(valid_l, axis=0)
        self.pol_weights = np.concatenate(pw_l, axis=0)
        print(f"Loaded {len(self.tokens):,} Lichess supervised anchor positions from {len(shards)} shards.", flush=True)

    def sample(self, n: int, rng: np.random.Generator):
        idx = rng.integers(len(self.tokens), size=n)
        tok = self.tokens[idx]
        lbl = self.labels[idx]
        val = self.values[idx]
        valid = self.valids[idx]
        pw = self.pol_weights[idx]
        packed = np.stack([packed_mask_from_tokens(tok[i], validate=False) for i in range(n)], axis=0)
        masks = np.unpackbits(packed, axis=1, bitorder="little").astype(np.bool_)
        return tok, masks, lbl, val, valid, pw


def train_dagger_round(
    best_path: Path,
    anchor_ckpt_path: Path,
    dagger_data,
    anchor_pool: AnchorPool,
    out_dir: Path,
    steps: int,
    micro_batch: int,
    accum: int,
    lr: float,
    kl_weight: float,
    value_weight: float,
    ema_decay: float,
    eval_every: int,
    seed: int,
    device: str = "cuda",
):
    """50/50 DAgger + Lichess anchor distillation in BF16 with EMA=0.99."""
    t0 = time.monotonic()
    use_bf16 = device == "cuda"
    if use_bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    d_tok, d_legals, d_lbl, d_val, d_w = dagger_data
    n_dag = len(d_tok)
    half_dag = micro_batch // 2
    half_anc = micro_batch - half_dag

    model = load_policy_value(str(best_path), device, use_ema=True).requires_grad_(True)
    ema = deepcopy(model).requires_grad_(False)
    anchor_raw = load_policy_value(str(anchor_ckpt_path), "cpu", use_ema=True).requires_grad_(False)
    anchor_model = FastPolicyValueBF16(anchor_raw).to(device).eval().requires_grad_(False) if use_bf16 else anchor_raw.to(device)

    opt = build_adamw(model, lr=lr, weight_decay=0.01, decouple_wd=True)
    warmup = max(1, int(0.05 * steps))
    snaps = []
    last_log = {}

    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        model.train()
        opt.zero_grad(set_to_none=True)
        agg = dict(dag_pol=0.0, anc_pol=0.0, kl=0.0, val=0.0, loss=0.0)

        for _ in range(accum):
            # DAgger half
            di = rng.integers(n_dag, size=half_dag)
            dt = d_tok[di]
            dm = np.zeros((half_dag, 1968), dtype=np.bool_)
            for k, ridx in enumerate(di):
                dm[k, d_legals[int(ridx)]] = True
            dl = d_lbl[di]
            dv = d_val[di]
            dw = d_w[di]

            # Supervised Lichess anchor half
            at, am, al, av, avalid, apw = anchor_pool.sample(half_anc, rng)

            tok_t = torch.as_tensor(np.concatenate([dt, at], axis=0), dtype=torch.long, device=device)
            mask_t = torch.as_tensor(np.concatenate([dm, am], axis=0), dtype=torch.bool, device=device)
            lbl_t = torch.as_tensor(np.concatenate([dl, al], axis=0), dtype=torch.long, device=device)
            val_t = torch.as_tensor(np.concatenate([dv, av], axis=0), dtype=torch.float32, device=device)
            vvalid_t = torch.as_tensor(
                np.concatenate([np.ones(half_dag, dtype=np.float32), avalid], axis=0),
                dtype=torch.float32,
                device=device,
            )
            dw_t = torch.as_tensor(dw, dtype=torch.float32, device=device)
            apw_t = torch.as_tensor(apw, dtype=torch.float32, device=device)

            with torch.no_grad():
                anc_logits, _ = anchor_model(tok_t)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, pred_val = model(tok_t)

            masked_logits = logits.float().masked_fill(~mask_t, -1e9)
            logp = masked_logits.log_softmax(-1)
            per_ce = -logp[torch.arange(micro_batch, device=device), lbl_t]
            dag_pol = (per_ce[:half_dag] * dw_t).sum() / dw_t.sum().clamp_min(1e-6)
            anc_pol = (per_ce[half_dag:] * apw_t).sum() / apw_t.sum().clamp_min(1.0)

            with torch.no_grad():
                anc_logp = anc_logits.float().masked_fill(~mask_t, -1e9).log_softmax(-1)
                anc_p = anc_logp.exp()
            kl = (anc_p * (anc_logp - logp)).sum(-1).mean()
            val_loss = (
                F.binary_cross_entropy_with_logits(pred_val.float(), val_t, reduction="none") * vvalid_t
            ).sum() / vvalid_t.sum().clamp_min(1.0)

            loss = 0.5 * dag_pol + 0.5 * anc_pol + kl_weight * kl + value_weight * val_loss
            (loss / accum).backward()

            agg["dag_pol"] += float(dag_pol.detach()) / accum
            agg["anc_pol"] += float(anc_pol.detach()) / accum
            agg["kl"] += float(kl.detach()) / accum
            agg["val"] += float(val_loss.detach()) / accum
            agg["loss"] += float(loss.detach()) / accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for ep, pm in zip(ema.parameters(), model.parameters()):
                ep.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)

        last_log = agg
        if step == 1 or step % 200 == 0 or step == steps:
            print(
                f"    step {step:4d}/{steps}: dag_pol={agg['dag_pol']:.3f} anc_pol={agg['anc_pol']:.3f} "
                f"kl={agg['kl']:.4f} val={agg['val']:.3f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
        if step % eval_every == 0 or step == steps:
            sp = out_dir / f"step-{step:04d}.pt"
            raw_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            ema_state = {k: v.detach().cpu() for k, v in ema.state_dict().items()}
            torch.save(
                dict(config=asdict(model.config), model=raw_state, ema=ema_state, step=step, stage="sf19-dagger"),
                sp,
            )
            snaps.append(sp)

    del model, ema, anchor_model, opt
    torch.cuda.empty_cache()
    return snaps, last_log


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init-checkpoint", required=True)
    ap.add_argument("--anchor-checkpoint", required=True)
    ap.add_argument("--anchor-data", required=True)
    ap.add_argument("--opening-book", default=None)
    ap.add_argument("--stockfish", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--duration-hours", type=float, default=24.0)
    ap.add_argument("--max-rounds", type=int, default=0, help="If >0, stop after this many rounds")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--pairs-per-level", type=int, default=45, help="45 pairs x 4 levels = 360 games/round")
    ap.add_argument("--play-movetime", type=float, default=0.05)
    ap.add_argument("--max-coach-positions", type=int, default=12000)
    ap.add_argument("--coach-depth", type=int, default=12)
    ap.add_argument("--coach-time", type=float, default=0.06)
    ap.add_argument("--window-rounds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--micro-batch", type=int, default=64)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--kl-weight", type=float, default=0.15)
    ap.add_argument("--gate-pairs-per-level", type=int, default=20, help="20 pairs x 4 levels = 160 paired gate games")
    ap.add_argument("--gate-movetime", type=float, default=0.06)
    ap.add_argument("--promote-margin", type=float, default=0.012, help="Require >= +1.2% (~+8.5 Elo) across 1500..2300")
    args = ap.parse_args()

    out_root = Path(args.output)
    shards_dir = out_root / "shards"
    promoted_dir = out_root / "promoted"
    tmp_dir = out_root / "tmp_snaps"
    for d in (out_root, shards_dir, promoted_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    best_path = out_root / "best.pt"
    progress_path = out_root / "progress.jsonl"
    if not best_path.exists():
        shutil.copy2(args.init_checkpoint, best_path)
        print(f"Initialized best.pt from {args.init_checkpoint}", flush=True)

    opening_fens = None
    if args.opening_book and Path(args.opening_book).is_file():
        opening_fens = [ln.strip() for ln in Path(args.opening_book).read_text().splitlines() if ln.strip()]
        print(f"Loaded {len(opening_fens):,} balanced Lichess opening FENs.", flush=True)

    anchor_pool = AnchorPool(Path(args.anchor_data))
    deadline = time.time() + args.duration_hours * 3600.0

    # Auto-resume round index
    existing_shards = sorted(shards_dir.glob("round-*.npz"))
    round_num = int(existing_shards[-1].stem.split("-")[1]) + 1 if existing_shards else 1
    promotions_total = len(list(promoted_dir.glob("round-*.pt")))

    play_levels = [1500, 1800, 2100, 2400]
    gate_levels = [1500, 1800, 2050, 2300]

    print(
        f"\n=== Starting Local Stockfish 19 DAgger ({args.duration_hours:.1f}h, workers={args.workers}, "
        f"round={round_num}, promotions={promotions_total}) ===",
        flush=True,
    )
    rounds_done_this_run = 0

    while time.time() < deadline:
        if args.max_rounds > 0 and rounds_done_this_run >= args.max_rounds:
            break
        rem_h = (deadline - time.time()) / 3600.0
        print(f"\n==================== ROUND {round_num:03d} ({rem_h:.2f}h remaining) ====================", flush=True)
        r_t0 = time.monotonic()

        # 1. Play on-policy games against multi-level Stockfish 19
        best_model = load_policy_value(str(best_path), "cuda", use_ema=True)
        best_batcher = ArgmaxBatcher(best_model, "cuda")
        play_stats, recorded = play_games_vs_sf(
            best_batcher,
            args.stockfish,
            play_levels,
            pairs_per_level=args.pairs_per_level,
            seed=10000 + round_num,
            movetime=args.play_movetime,
            max_plies=220,
            workers=args.workers,
            opening_fens=opening_fens,
            explore_plies=10,
            explore_prob=0.08,
            collect_positions=True,
        )
        del best_model, best_batcher
        torch.cuda.empty_cache()
        print(
            f"  [1/4 PLAY] {play_stats['total_games']}g vs SF {play_levels}: "
            f"score={play_stats['total_score']*100:.1f}% | raw_positions={len(recorded):,} ({play_stats['elapsed_s']}s)",
            flush=True,
        )

        # 2. Coach all on-policy positions with full-strength Stockfish 19 (MultiPV=2)
        labeled, coach_stats = coach_positions_with_sf19(
            recorded,
            args.stockfish,
            max_positions=args.max_coach_positions,
            coach_depth=args.coach_depth,
            coach_time=args.coach_time,
            workers=args.workers,
            seed=20000 + round_num,
        )
        shard_path = shards_dir / f"round-{round_num:03d}.npz"
        save_dagger_shard(shard_path, labeled)
        print(
            f"  [2/4 COACH SF19 d{args.coach_depth}] labeled={coach_stats['positions']:,} | "
            f"match={coach_stats['exact_match_pct']}% close={coach_stats['close_2nd_pct']}% "
            f"mistakes(3x)={coach_stats['mistake_pct']}% ({coach_stats['elapsed_s']}s)",
            flush=True,
        )

        # 3. Load sliding window of DAgger shards + train 50/50 with Lichess anchor
        recent_shards = sorted(shards_dir.glob("round-*.npz"))[-args.window_rounds:]
        dagger_data = load_dagger_shards(recent_shards)
        # Scale steps smoothly on first 3 rounds so early small pools don't overfit
        round_steps = min(args.steps, max(300, int(round(1.5 * len(dagger_data[0]) / (args.micro_batch * args.accum * 0.5)))))
        round_eval_every = min(args.eval_every, round_steps)
        print(
            f"  [3/4 TRAIN 50/50] dagger_pool={len(dagger_data[0]):,} ({len(recent_shards)} shards) "
            f"+ 50% Lichess anchor | steps={round_steps} (eff_bs={args.micro_batch*args.accum}, kl={args.kl_weight})",
            flush=True,
        )
        for p in tmp_dir.glob("*.pt"):
            p.unlink(missing_ok=True)
        snaps, train_metrics = train_dagger_round(
            best_path=best_path,
            anchor_ckpt_path=Path(args.anchor_checkpoint),
            dagger_data=dagger_data,
            anchor_pool=anchor_pool,
            out_dir=tmp_dir,
            steps=round_steps,
            micro_batch=args.micro_batch,
            accum=args.accum,
            lr=args.lr,
            kl_weight=args.kl_weight,
            value_weight=0.5,
            ema_decay=0.99,
            eval_every=round_eval_every,
            seed=30000 + round_num,
            device="cuda",
        )

        # 4. Broad Multi-Level Stockfish 19 Paired Promotion Gate (1500 / 1800 / 2050 / 2300)
        gate_seed = 90000 + round_num
        best_model = load_policy_value(str(best_path), "cuda", use_ema=True)
        best_gate, _ = play_games_vs_sf(
            ArgmaxBatcher(best_model, "cuda"),
            args.stockfish,
            gate_levels,
            pairs_per_level=args.gate_pairs_per_level,
            seed=gate_seed,
            movetime=args.gate_movetime,
            max_plies=220,
            workers=args.workers,
            opening_fens=opening_fens,
        )
        del best_model
        torch.cuda.empty_cache()
        b_1500 = best_gate["levels"]["1500"]["score"]
        print(
            f"  [4/4 GATE SF19 {best_gate['total_games']}g] BEST: total={best_gate['total_score']*100:.2f}% "
            f"(1500={b_1500*100:.1f}% 1800={best_gate['levels']['1800']['score']*100:.1f}% "
            f"2050={best_gate['levels']['2050']['score']*100:.1f}% 2300={best_gate['levels']['2300']['score']*100:.1f}%) "
            f"({best_gate['elapsed_s']}s)",
            flush=True,
        )

        best_cand, best_cand_gate = None, None
        for sp in snaps:
            cm = load_policy_value(str(sp), "cuda", use_ema=True)
            cg, _ = play_games_vs_sf(
                ArgmaxBatcher(cm, "cuda"),
                args.stockfish,
                gate_levels,
                pairs_per_level=args.gate_pairs_per_level,
                seed=gate_seed,
                movetime=args.gate_movetime,
                max_plies=220,
                workers=args.workers,
                opening_fens=opening_fens,
            )
            del cm
            torch.cuda.empty_cache()
            c_1500 = cg["levels"]["1500"]["score"]
            delta = cg["total_score"] - best_gate["total_score"]
            print(
                f"    CAND {sp.name}: total={cg['total_score']*100:.2f}% (delta={delta*100:+.2f}%, "
                f"1500={c_1500*100:.1f}% 1800={cg['levels']['1800']['score']*100:.1f}% "
                f"2050={cg['levels']['2050']['score']*100:.1f}% 2300={cg['levels']['2300']['score']*100:.1f}%) "
                f"({cg['elapsed_s']}s)",
                flush=True,
            )
            if best_cand_gate is None or cg["total_score"] > best_cand_gate["total_score"]:
                best_cand, best_cand_gate = sp, cg

        delta_best = round(best_cand_gate["total_score"] - best_gate["total_score"], 4)
        c_1500 = best_cand_gate["levels"]["1500"]["score"]
        promoted = False
        promoted_file = None
        if delta_best >= args.promote_margin and c_1500 >= (b_1500 - 0.05):
            promoted = True
            promotions_total += 1
            tmp_best = best_path.with_suffix(".tmp")
            shutil.copy2(best_cand, tmp_best)
            tmp_best.replace(best_path)
            promoted_file = promoted_dir / f"round-{round_num:03d}-{best_cand.stem}.pt"
            shutil.copy2(best_cand, promoted_file)
            print(
                f"  >>> PROMOTED #{promotions_total}: {promoted_file.name} -> best.pt "
                f"(+{delta_best*100:.2f}% across SF 1500..2300!) <<<",
                flush=True,
            )
        else:
            print(
                f"  --- KEPT best.pt (delta={delta_best*100:+.2f}% vs +{args.promote_margin*100:.1f}% bar, "
                f"SF1500 {c_1500*100:.1f}% vs {b_1500*100:.1f}%) ---",
                flush=True,
            )

        for p in tmp_dir.glob("*.pt"):
            p.unlink(missing_ok=True)

        # Every 5th promotion, run the official 276-game Stockfish 19 Elo ladder
        official_elo = None
        if promoted and (promotions_total % 5 == 0):
            rep_path = out_root / f"elo_official_promo{promotions_total:02d}_r{round_num:03d}.json"
            print(f"  [OFFICIAL 276g SF19 LADDER] Running milestone benchmark -> {rep_path.name} ...", flush=True)
            subprocess.run(
                [
                    sys.executable, "-u", r"F:\pawnstar\tools\elo_test_stockfish.py",
                    "--checkpoint", str(best_path),
                    "--stockfish", str(args.stockfish),
                    "--output", str(rep_path),
                    "--device", "cuda",
                    "--movetime", "0.10",
                    "--workers", str(min(16, args.workers)),
                    "--bracket-pairs", "12",
                    "--precision-pairs", "30",
                ],
                check=False,
            )
            if rep_path.is_file():
                d_rep = json.loads(rep_path.read_text())
                official_elo = dict(mle_elo=d_rep.get("mle_elo"), ci=d_rep.get("mle_95ci"))
                print(f"  [OFFICIAL MILESTONE ELO] {official_elo}", flush=True)

        entry = dict(
            round=round_num,
            ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            elapsed_s=round(time.monotonic() - r_t0, 1),
            play_score=play_stats["total_score"],
            coach=coach_stats,
            dagger_pool=len(dagger_data[0]),
            train_metrics=train_metrics,
            gate_best=best_gate["total_score"],
            gate_cand=best_cand_gate["total_score"],
            gate_delta=delta_best,
            gate_cand_levels={k: v["score"] for k, v in best_cand_gate["levels"].items()},
            promoted=promoted,
            promoted_file=str(promoted_file) if promoted_file else None,
            official_elo=official_elo,
        )
        with progress_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")

        round_num += 1
        rounds_done_this_run += 1

    print("\n=== 24h Stockfish 19 DAgger Complete! Running final official 276-game SF19 Elo ladder ===", flush=True)
    final_rep = out_root / "elo_official_final.json"
    subprocess.run(
        [
            sys.executable, "-u", r"F:\pawnstar\tools\elo_test_stockfish.py",
            "--checkpoint", str(best_path),
            "--stockfish", str(args.stockfish),
            "--output", str(final_rep),
            "--device", "cuda",
            "--movetime", "0.10",
            "--workers", str(min(16, args.workers)),
            "--bracket-pairs", "12",
            "--precision-pairs", "30",
            "--compare-182550", str(args.anchor_checkpoint),
        ],
        check=False,
    )
    print(f"=== ALL DONE! Final best.pt: {best_path} | Report: {final_rep} ===", flush=True)


if __name__ == "__main__":
    main()
