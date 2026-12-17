"""Warm-start knowledge-distilled + supervised trainer for Pawnstar `large` (156.2M params).

Combines:
  - Exact legal-move masking on BOTH teacher KL and student CE (computed asynchronously in
    parallel CPU worker processes with packed uint8 IPC for zero GPU bottleneck).
  - Ground-truth Stockfish-evaluated Lichess move + value labels (shard-*.npz, split == 0),
    with policy-only filtering on dead-lost / getting-mated positions (mate < 0 or cp < -600)
    while keeping 100% value supervision and 100% opponent-blunder refutations.
  - Soft legal-masked policy + value distillation from a frozen `medium` RL teacher
    (round-041-step-0600.pt via FastPolicyValueBF16, ~0.15 GB VRAM).
  - CPU-resident EMA (zero extra GPU VRAM) so `large` trains in ~5.6 GB VRAM on RTX 4070 SUPER.
"""
from __future__ import annotations

import argparse
from collections import deque
import concurrent.futures
from dataclasses import asdict
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import chess
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocess.core import MOVE_ID
from training.data import policy_weights
from training.fast_cuda import FastPolicyValueBF16
from training.legal import packed_mask_from_tokens
from training.model import CONFIGS, Config, PolicyValue, build_adamw, load_adamw_state


def fast_packed_legal_mask(tokens_row: np.ndarray) -> np.ndarray:
    """Fast bitboard legal mask for a canonical white-to-move 69-token row, packed as 246 uint8 bytes."""
    return packed_mask_from_tokens(tokens_row, validate=False)


def _compute_packed_masks_batch(tokens_batch: np.ndarray) -> np.ndarray:
    """Top-level picklable worker function for ProcessPoolExecutor."""
    n = len(tokens_batch)
    out = np.empty((n, 246), dtype=np.uint8)
    for i in range(n):
        out[i] = fast_packed_legal_mask(tokens_batch[i])
    return out


def unpack_legal_masks(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=1, bitorder="little").astype(np.bool_)


def unpack_legal_masks_gpu(packed_gpu: torch.Tensor, bit_shifts: torch.Tensor) -> torch.Tensor:
    """Unpack little-endian uint8 [B, 246] legal masks directly on GPU -> bool [B, 1968]."""
    return ((packed_gpu.unsqueeze(-1) >> bit_shifts) & 1).bool().reshape(packed_gpu.shape[0], 1968)


def compute_policy_keep_mask(cp: np.ndarray, mate: np.ndarray, min_policy_cp: float = -600.0) -> np.ndarray:
    """Keep policy supervision on playable and winning positions (including opponent blunders),
    while filtering out policy loss on positions where our side is already dead lost or getting mated.

    Value supervision is kept on 100% of positions so PUCT accurately evaluates losing states.
    """
    is_getting_mated = mate < 0
    is_dead_lost = (mate == 0) & np.isfinite(cp) & (cp < min_policy_cp)
    keep = ~(is_getting_mated | is_dead_lost)
    return keep.astype(np.float32)


def compute_distill_alphas(
    base_alpha: float,
    is_mate: torch.Tensor,
    vt: torch.Tensor,
    vd: torch.Tensor,
    t_gt_prob: torch.Tensor,
    gate_teacher: bool = True,
    teacher_min_gt_prob: float = 0.02,
) -> torch.Tensor:
    """Per-position teacher distillation weight in [0, base_alpha].

    - On proven forced mates (mate != 0), trust exact Stockfish ground truth (alpha = 0).
    - On clearly winning positions (vt >= 0.60, ~+162 cp) where the frozen medium teacher
      assigns < teacher_min_gt_prob to Stockfish's best move, downweight teacher KL by 4x
      so the 156M student surpasses the 50M teacher's tactical blind spots.
    """
    alphas = torch.full_like(vt, float(base_alpha))
    if not gate_teacher or base_alpha <= 0.0:
        return alphas
    blindspot = (~is_mate) & (vd > 0.5) & (vt >= 0.60) & (t_gt_prob < teacher_min_gt_prob)
    alphas = torch.where(blindspot, alphas * 0.25, alphas)
    alphas = torch.where(is_mate, torch.zeros_like(alphas), alphas)
    return alphas


def _extract_split(
    npz_path: Path,
    split_id: int,
    min_policy_cp: float = -600.0,
    mate_policy_weight: float = 1.5,
):
    with np.load(npz_path, allow_pickle=False) as d:
        mask = d["split"] == split_id
        if not np.any(mask):
            return None
        tok = d["tokens"][mask, :69].astype(np.uint8, copy=True)
        lbl = d["labels"][mask].astype(np.int16, copy=True)
        cp = d["cp"][mask].astype(np.float32, copy=True)
        mate = d["mate"][mask].astype(np.int16, copy=True)
        val = np.full(len(tok), 0.5, dtype=np.float32)
        vld = np.zeros(len(tok), dtype=np.float32)
        has_mate = mate != 0
        val[has_mate] = (mate[has_mate] > 0).astype(np.float32)
        vld[has_mate] = 1.0
        has_cp = (~has_mate) & np.isfinite(cp)
        val[has_cp] = 1.0 / (1.0 + np.exp(-np.clip(cp[has_cp] / 400.0, -20.0, 20.0)))
        vld[has_cp] = 1.0
        pol_w = policy_weights(cp, mate, min_policy_cp=min_policy_cp, mate_policy_weight=mate_policy_weight)
        return tok, lbl, val, vld, pol_w, has_mate


def _raw_batch_iterator(
    data_dir: Path,
    micro_batch: int,
    seed: int,
    start_epoch: int = 0,
    start_shard_cursor: int = 0,
    min_policy_cp: float = -600.0,
    mate_policy_weight: float = 1.5,
):
    epoch = start_epoch
    group_size = 4
    while True:
        shards = sorted(data_dir.glob("shard-*.npz"))
        if not shards:
            raise FileNotFoundError(f"No shard-*.npz found in {data_dir}")
        n_shards = len(shards)
        rng = np.random.default_rng(seed + epoch * 7919)
        order = rng.permutation(n_shards)
        init_g = 0
        if epoch == start_epoch and 0 < start_shard_cursor < n_shards:
            init_g = (start_shard_cursor // group_size) * group_size
        for g_start in range(init_g, n_shards, group_size):
            tok_l, lbl_l, val_l, vld_l, pm_l, mt_l = [], [], [], [], [], []
            g_end = min(n_shards, g_start + group_size)
            for idx in order[g_start:g_end]:
                chunk = _extract_split(
                    shards[int(idx)], 0,
                    min_policy_cp=min_policy_cp,
                    mate_policy_weight=mate_policy_weight,
                )
                if chunk is not None:
                    tok_l.append(chunk[0])
                    lbl_l.append(chunk[1])
                    val_l.append(chunk[2])
                    vld_l.append(chunk[3])
                    pm_l.append(chunk[4])
                    mt_l.append(chunk[5])
            if not tok_l:
                continue
            tok = np.concatenate(tok_l, axis=0)
            lbl = np.concatenate(lbl_l, axis=0)
            val = np.concatenate(val_l, axis=0)
            vld = np.concatenate(vld_l, axis=0)
            pm = np.concatenate(pm_l, axis=0)
            mt = np.concatenate(mt_l, axis=0)
            perm = rng.permutation(len(tok))
            n_full = (len(perm) // micro_batch) * micro_batch
            next_cursor = 0 if g_end >= n_shards else g_end
            next_ep = epoch + 1 if g_end >= n_shards else epoch
            for pos in range(0, n_full, micro_batch):
                sel = perm[pos:pos + micro_batch]
                is_last_in_epoch = (g_end >= n_shards) and (pos + micro_batch >= n_full)
                rep_ep = next_ep if is_last_in_epoch else epoch
                rep_cur = next_cursor if (pos + micro_batch >= n_full) else g_start
                yield rep_ep, n_shards, rep_cur, tok[sel], lbl[sel], val[sel], vld[sel], pm[sel], mt[sel]
        epoch += 1


def shard_batch_iterator(
    data_dir: Path,
    micro_batch: int,
    seed: int,
    start_epoch: int = 0,
    start_shard_cursor: int = 0,
    min_policy_cp: float = -600.0,
    mate_policy_weight: float = 1.5,
    mask_workers: int = 6,
    prefetch: int = 32,
    return_packed: bool = False,
):
    """Streams shuffled micro-batches with async parallel CPU legal-mask generation."""
    raw = _raw_batch_iterator(
        data_dir,
        micro_batch,
        seed,
        start_epoch=start_epoch,
        start_shard_cursor=start_shard_cursor,
        min_policy_cp=min_policy_cp,
        mate_policy_weight=mate_policy_weight,
    )
    if mask_workers <= 0:
        for epoch, n_sh, cur_sh, tok, lbl, val, vld, pm, mt in raw:
            packed = _compute_packed_masks_batch(tok)
            masks_out = packed if return_packed else unpack_legal_masks(packed)
            yield epoch, n_sh, cur_sh, tok, lbl, val, vld, pm, mt, masks_out
        return

    with concurrent.futures.ProcessPoolExecutor(max_workers=mask_workers) as pool:
        queue = deque()
        for _ in range(prefetch):
            item = next(raw)
            fut = pool.submit(_compute_packed_masks_batch, item[3])
            queue.append((item, fut))
        while True:
            item, fut = queue.popleft()
            next_item = next(raw)
            queue.append((next_item, pool.submit(_compute_packed_masks_batch, next_item[3])))
            epoch, n_sh, cur_sh, tok, lbl, val, vld, pm, mt = item
            packed = fut.result()
            masks_out = packed if return_packed else unpack_legal_masks(packed)
            yield epoch, n_sh, cur_sh, tok, lbl, val, vld, pm, mt, masks_out


def load_val_set(data_dir: Path, max_positions: int = 8192, mask_workers: int = 6):
    shards = sorted(data_dir.glob("shard-*.npz"))
    tok_l, lbl_l, val_l, vld_l, keep_l = [], [], [], [], []
    count = 0
    for sp in shards:
        chunk = _extract_split(sp, 1, mate_policy_weight=1.0)
        if chunk is not None:
            tok_l.append(chunk[0])
            lbl_l.append(chunk[1])
            val_l.append(chunk[2])
            vld_l.append(chunk[3])
            keep_l.append(chunk[4])
            count += len(chunk[0])
            if count >= max_positions:
                break
    if not tok_l:
        return None
    tok = np.concatenate(tok_l, axis=0)[:max_positions]
    lbl = np.concatenate(lbl_l, axis=0)[:max_positions]
    val = np.concatenate(val_l, axis=0)[:max_positions]
    vld = np.concatenate(vld_l, axis=0)[:max_positions]
    keep = np.concatenate(keep_l, axis=0)[:max_positions]
    if mask_workers > 1 and len(tok) >= 512:
        chunks = np.array_split(tok, mask_workers)
        with concurrent.futures.ProcessPoolExecutor(max_workers=mask_workers) as pool:
            packed = np.concatenate(list(pool.map(_compute_packed_masks_batch, chunks)), axis=0)
    else:
        packed = _compute_packed_masks_batch(tok)
    masks = unpack_legal_masks(packed)
    return tok, lbl, val, vld, masks, keep


@torch.inference_mode()
def eval_val(model: PolicyValue, val_data, device: str, batch_size: int = 128) -> dict:
    if val_data is None:
        return {}
    was_train = model.training
    model.eval()
    tok_all, lbl_all, val_all, vld_all, mask_all = val_data[:5]
    keep_all = val_data[5] if len(val_data) > 5 else None
    n_total = len(tok_all)
    pol_sum = val_sum = vld_sum = top1_sum = 0.0
    play_top1_sum = play_cnt = 0.0
    use_bf16 = device.startswith("cuda")
    for s in range(0, n_total, batch_size):
        tok = torch.as_tensor(tok_all[s:s + batch_size], dtype=torch.long, device=device)
        lbl = torch.as_tensor(lbl_all[s:s + batch_size], dtype=torch.long, device=device)
        vt = torch.as_tensor(val_all[s:s + batch_size], dtype=torch.float32, device=device)
        vd = torch.as_tensor(vld_all[s:s + batch_size], dtype=torch.float32, device=device)
        msk = torch.as_tensor(mask_all[s:s + batch_size], dtype=torch.bool, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, vp = model(tok)
        lg_m = logits.float().masked_fill(~msk, -1e9)
        pol_sum += float(F.cross_entropy(lg_m, lbl, reduction="sum").item())
        val_sum += float((F.binary_cross_entropy_with_logits(vp.float(), vt, reduction="none") * vd).sum().item())
        vld_sum += float(vd.sum().item())
        hits = (lg_m.argmax(-1) == lbl).float()
        top1_sum += float(hits.sum().item())
        if keep_all is not None:
            kp = torch.as_tensor(keep_all[s:s + batch_size] > 0.0, dtype=torch.float32, device=device)
            play_top1_sum += float((hits * kp).sum().item())
            play_cnt += float(kp.sum().item())
    model.train(was_train)
    out = dict(
        val_policy=round(pol_sum / n_total, 4),
        val_value=round(val_sum / max(1.0, vld_sum), 4),
        val_top1=round(top1_sum / n_total, 4),
        val_positions=n_total,
    )
    if keep_all is not None and play_cnt > 0:
        out["val_playable_top1"] = round(play_top1_sum / play_cnt, 4)
    return out


@torch.inference_mode()
def eval_val_with_ema(
    model: PolicyValue,
    ema_state: dict[str, torch.Tensor] | None,
    val_data,
    device: str,
    batch_size: int = 128,
) -> dict:
    if val_data is None:
        return {}
    res = eval_val(model, val_data, device, batch_size=batch_size)
    if ema_state:
        saved = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        try:
            model.load_state_dict(ema_state, strict=True)
            ema_res = eval_val(model, val_data, device, batch_size=batch_size)
            res["ema_val_policy"] = ema_res["val_policy"]
            res["ema_val_value"] = ema_res["val_value"]
            res["ema_val_top1"] = ema_res["val_top1"]
            if "val_playable_top1" in ema_res:
                res["ema_val_playable_top1"] = ema_res["val_playable_top1"]
        finally:
            model.load_state_dict(saved, strict=True)
    return res


def update_cpu_ema(ema_state: dict[str, torch.Tensor], model: PolicyValue, decay: float):
    """Non-stalling batched D2H EMA update using vectorized multi-tensor CPU lerp."""
    with torch.no_grad():
        items = list(model.state_dict().items())
        staged = [(k, v.detach().to("cpu", dtype=torch.float32, non_blocking=True)) for k, v in items]
        if items and items[0][1].is_cuda:
            torch.cuda.current_stream(items[0][1].device).synchronize()
        existing_ema, existing_src = [], []
        for k, v_cpu in staged:
            if k in ema_state:
                existing_ema.append(ema_state[k])
                existing_src.append(v_cpu)
            else:
                ema_state[k] = v_cpu.clone()
        if existing_ema:
            torch._foreach_lerp_(existing_ema, existing_src, 1.0 - decay)


def resolve_resume_schedule_start(
    saved_schedule_start: int,
    resumed_step: int,
    warm_restart: bool = False,
    warm_restart_min_step: int = 0,
) -> tuple[int, bool]:
    """Determine (schedule_start, did_warm_restart) when resuming from latest.pt.

    When `warm_restart` is enabled, resets `schedule_start = resumed_step` (restarting warmup +
    cosine LR while keeping AdamW optimizer state). If `warm_restart_min_step > 0`, only triggers
    when `saved_schedule_start < warm_restart_min_step` so subsequent Colab reconnects continue
    smoothly along the restarted cosine curve instead of re-spiking LR.
    """
    if warm_restart and (warm_restart_min_step <= 0 or saved_schedule_start < warm_restart_min_step):
        return int(resumed_step), True
    return int(saved_schedule_start), False


def save_ckpt(
    path: Path,
    model: PolicyValue,
    ema_state: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    step: int,
    consumed: int,
    epoch: int,
    schedule_start: int,
    eff_bs: int,
    metrics: dict,
    include_optimizer: bool = True,
    epoch_seed_base: int | None = None,
    shard_cursor: int = 0,
    shard_count: int = 0,
):
    payload = dict(
        config=asdict(model.config),
        model={k: v.detach().cpu() for k, v in model.state_dict().items()},
        ema={k: v.detach().cpu() for k, v in ema_state.items()},
        step=step,
        consumed=consumed,
        epoch=epoch,
        schedule_start=schedule_start,
        eff_bs=eff_bs,
        masked_policy=True,
        stage="large-distill-supervised-masked",
        metrics=metrics,
        shard_cursor=int(shard_cursor),
        shard_count=int(shard_count),
    )
    if epoch_seed_base is not None:
        payload["epoch_seed_base"] = int(epoch_seed_base)
    if include_optimizer:
        payload["optimizer"] = optimizer.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="large", choices=list(CONFIGS.keys()))
    ap.add_argument("--data", required=True, help="Directory with Lichess shard-*.npz files")
    ap.add_argument("--teacher", required=True, help="Frozen teacher checkpoint (e.g. round-041-step-0600.pt)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--init-checkpoint", default=None, help="Optional initial weights if latest.pt not present")
    ap.add_argument("--stockfish", default=None, help="Optional Stockfish 19 binary for periodic Elo checks")
    ap.add_argument("--total-steps", type=int, default=0, help="Hard step cap if >0 (<=0 runs continuously)")
    ap.add_argument("--schedule-steps", type=int, default=160000, help="Cosine LR schedule length from schedule_start")
    ap.add_argument("--max-steps", type=int, default=0, help="Stop after N steps in this invocation (for smoke tests)")
    ap.add_argument("--micro-batch", type=int, default=64)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--mask-workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--warm-restart", action=argparse.BooleanOptionalAction, default=False,
                    help="On resume, restart warmup + cosine LR at current step while keeping AdamW optimizer state")
    ap.add_argument("--warm-restart-min-step", type=int, default=0,
                    help="If >0, only trigger --warm-restart when saved schedule_start < this step (reconnect-safe)")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--decouple-wd", action=argparse.BooleanOptionalAction, default=True,
                    help="Exclude LayerNorm, biases, and embeddings from AdamW weight decay on fresh/upgraded schedules")
    ap.add_argument("--distill-start", type=float, default=0.50)
    ap.add_argument("--distill-end", type=float, default=0.15)
    ap.add_argument("--distill-anneal-steps", type=int, default=40000)
    ap.add_argument("--gate-teacher", action=argparse.BooleanOptionalAction, default=True,
                    help="Disable teacher KL on forced mates and downweight teacher tactical blind spots")
    ap.add_argument("--teacher-min-gt-prob", type=float, default=0.02)
    ap.add_argument("--value-weight", type=float, default=0.50)
    ap.add_argument("--min-policy-cp", type=float, default=-600.0)
    ap.add_argument("--mate-policy-weight", type=float, default=1.5,
                    help="Policy loss upweighting for forced-mate conversion positions (>=1.0)")
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--ema-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--elo-every", type=int, default=15000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.output)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_path = out_dir / "latest.pt"
    progress_path = out_dir / "progress.jsonl"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda"
    if use_bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)

    cfg = CONFIGS[args.config]
    model = PolicyValue(cfg).to(device).train()
    n_params = sum(p.numel() for p in model.parameters())

    step = 0
    consumed = 0
    start_epoch = 0
    start_shard_cursor = 0
    epoch_seed_base = args.seed
    schedule_start = 0
    eff_bs = args.micro_batch * args.accum
    ema_state: dict[str, torch.Tensor] = {}
    total_shards_on_disk = len(list(Path(args.data).glob("shard-*.npz")))

    if latest_path.is_file():
        ck = torch.load(latest_path, map_location="cpu", weights_only=True)
        was_masked = bool(ck.get("masked_policy", False))
        prev_eff_bs = int(ck.get("eff_bs", 256))
        step = int(ck.get("step", 0))
        consumed = int(ck.get("consumed", 0))
        start_epoch = int(ck.get("epoch", 0))
        if "epoch_seed_base" in ck:
            epoch_seed_base = int(ck["epoch_seed_base"])
            if int(ck.get("shard_count", 0)) == total_shards_on_disk and total_shards_on_disk > 0:
                start_shard_cursor = int(ck.get("shard_cursor", 0)) % total_shards_on_disk
        else:
            epoch_seed_base = args.seed + step
        # Load EMA weights + reset optimizer/schedule when transitioning unmasked->masked or changing eff_bs!
        if was_masked and prev_eff_bs == eff_bs:
            model.load_state_dict(ck["model"])
            opt_state = ck.get("optimizer")
            optimizer = build_adamw(
                model, lr=args.lr, weight_decay=args.weight_decay,
                betas=(0.9, 0.95), decouple_wd=args.decouple_wd,
            )
            load_adamw_state(optimizer, model, opt_state, args.weight_decay)
            ema_state = {k: v.float().clone() for k, v in ck.get("ema", ck["model"]).items()}
            saved_sched = int(ck.get("schedule_start", 0))
            schedule_start, did_wr = resolve_resume_schedule_start(
                saved_sched,
                step,
                warm_restart=args.warm_restart,
                warm_restart_min_step=args.warm_restart_min_step,
            )
            sched_str = (
                f"WARM-RESTART schedule_start {saved_sched:,}->{schedule_start:,}"
                if did_wr
                else f"schedule_start={schedule_start:,}"
            )
            note = (
                f"restored masked optimizer + {sched_str} "
                f"(eff_bs={eff_bs}, shard_cursor={start_shard_cursor}/{total_shards_on_disk})"
            )
        else:
            src_w = ck.get("ema", ck["model"])
            model.load_state_dict(src_w)
            optimizer = build_adamw(
                model, lr=args.lr, weight_decay=args.weight_decay,
                betas=(0.9, 0.95), decouple_wd=args.decouple_wd,
            )
            ema_state = {k: v.float().clone() for k, v in src_w.items()}
            schedule_start = step
            reason = "unmasked->LEGAL-MASKED" if not was_masked else f"eff_bs {prev_eff_bs}->{eff_bs}"
            note = f"upgraded {reason} (loaded EMA weights, reset optimizer & schedule at step {schedule_start:,})"
        print(f"Resumed {args.config} from {latest_path} at step={step:,} consumed={consumed:,} ({note})", flush=True)
    else:
        if args.init_checkpoint and Path(args.init_checkpoint).is_file():
            ck = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(ck["model"])
            print(f"Initialized {args.config} from {args.init_checkpoint}", flush=True)
        optimizer = build_adamw(
            model, lr=args.lr, weight_decay=args.weight_decay,
            betas=(0.9, 0.95), decouple_wd=args.decouple_wd,
        )
        ema_state = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}

    # Load frozen teacher in pure BF16 (~150 MB VRAM for medium)
    t_ck = torch.load(args.teacher, map_location="cpu", weights_only=True)
    t_raw = PolicyValue(Config(**t_ck["config"])).eval()
    t_raw.load_state_dict(t_ck.get("ema", t_ck["model"]))
    teacher = FastPolicyValueBF16(t_raw).to(device).eval().requires_grad_(False)
    del t_raw, t_ck

    val_data = load_val_set(Path(args.data), max_positions=8192, mask_workers=args.mask_workers)
    print(
        f"=== Pawnstar {args.config} LEGAL-MASKED ({n_params:,} params) | teacher={Path(args.teacher).name} | "
        f"eff_bs={eff_bs} ({args.micro_batch}x{args.accum}) | mask_workers={args.mask_workers} | "
        f"lr={args.lr}->{args.min_lr} | distill={args.distill_start}->{args.distill_end} "
        f"(gate_teacher={args.gate_teacher}, mate_w={args.mate_policy_weight}) ===",
        flush=True,
    )

    # Print baseline legal-masked val right at startup!
    init_val = eval_val_with_ema(model, ema_state, val_data, device)
    print(f"  [INIT MASKED VAL step {step:7d}] {init_val}", flush=True)

    use_gpu_unpack = device == "cuda"
    bit_shifts = torch.arange(8, dtype=torch.uint8, device=device) if use_gpu_unpack else None
    data_iter = shard_batch_iterator(
        Path(args.data),
        args.micro_batch,
        epoch_seed_base,
        start_epoch=start_epoch,
        start_shard_cursor=start_shard_cursor,
        min_policy_cp=args.min_policy_cp,
        mate_policy_weight=args.mate_policy_weight,
        mask_workers=args.mask_workers,
        return_packed=use_gpu_unpack,
    )
    t_start = time.monotonic()
    t_window = t_start
    steps_in_window = 0
    steps_run = 0
    cur_epoch = start_epoch
    cur_shard_cursor = start_shard_cursor
    n_shards = total_shards_on_disk
    model_params = list(model.parameters())

    while True:
        if args.max_steps > 0 and steps_run >= args.max_steps:
            break
        if args.total_steps > 0 and step >= args.total_steps:
            break

        step += 1
        steps_run += 1
        steps_in_window += 1
        rel_step = max(1, step - schedule_start)

        # Learning rate schedule (warmup + cosine decay from schedule_start)
        if rel_step <= args.warmup_steps:
            cur_lr = args.lr * (rel_step / max(1, args.warmup_steps))
        else:
            prog = min(1.0, (rel_step - args.warmup_steps) / max(1, args.schedule_steps - args.warmup_steps))
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # Smooth distillation weight annealing from schedule_start
        d_prog = min(1.0, rel_step / max(1, args.distill_anneal_steps))
        alpha = args.distill_start + (args.distill_end - args.distill_start) * d_prog

        optimizer.zero_grad(set_to_none=True)
        metrics_t = torch.zeros(4, dtype=torch.float32, device=device)

        for _ in range(args.accum):
            cur_epoch, n_shards, cur_shard_cursor, tok_np, lbl_np, val_np, vld_np, pm_np, mt_np, msk_np = next(data_iter)
            tok = torch.as_tensor(tok_np, dtype=torch.long, device=device)
            lbl = torch.as_tensor(lbl_np, dtype=torch.long, device=device)
            vt = torch.as_tensor(val_np, dtype=torch.float32, device=device)
            vd = torch.as_tensor(vld_np, dtype=torch.float32, device=device)
            pm = torch.as_tensor(pm_np, dtype=torch.float32, device=device)
            is_mate = torch.as_tensor(mt_np, dtype=torch.bool, device=device)
            if use_gpu_unpack:
                packed_gpu = torch.as_tensor(msk_np, dtype=torch.uint8, device=device)
                msk = unpack_legal_masks_gpu(packed_gpu, bit_shifts)
            else:
                msk = torch.as_tensor(msk_np, dtype=torch.bool, device=device)

            with torch.no_grad():
                t_logits, t_val_logits = teacher(tok)
                # LEGAL-MASKED teacher distribution: 100% probability mass on legal moves!
                t_logp = t_logits.masked_fill(~msk, -1e9).log_softmax(dim=-1)
                t_p = t_logp.exp()
                t_wp = torch.sigmoid(t_val_logits)
                t_gt_prob = t_p.gather(1, lbl.unsqueeze(1)).squeeze(1)
                alpha_row = compute_distill_alphas(
                    alpha, is_mate, vt, vd, t_gt_prob,
                    gate_teacher=args.gate_teacher,
                    teacher_min_gt_prob=args.teacher_min_gt_prob,
                )

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                s_logits, s_val = model(tok)

            # LEGAL-MASKED student policy: 100% gradient capacity on ranking legal moves!
            s_logp = s_logits.float().masked_fill(~msk, -1e9).log_softmax(dim=-1)
            pm_denom = pm.sum().clamp_min(1.0)
            ce_per = F.nll_loss(s_logp, lbl, reduction="none")
            kl_per = (t_p * (t_logp - s_logp)).sum(dim=-1)
            pol_per = (1.0 - alpha_row) * ce_per + alpha_row * kl_per
            loss_ce = (ce_per * pm).sum() / pm_denom
            loss_kl = (kl_per * pm).sum() / pm_denom
            loss_pol = (pol_per * pm).sum() / pm_denom

            # Hybrid value target: keep 100% of positions (including lost ones) so PUCT sees losing evals
            blended_val = torch.where(vd > 0.5, (1.0 - alpha_row) * vt + alpha_row * t_wp, t_wp)
            loss_val = F.binary_cross_entropy_with_logits(s_val.float(), blended_val)

            loss = (loss_pol + args.value_weight * loss_val) / args.accum
            loss.backward()

            with torch.no_grad():
                metrics_t[0] += loss.detach()
                metrics_t[1] += loss_ce.detach() / args.accum
                metrics_t[2] += loss_kl.detach() / args.accum
                metrics_t[3] += loss_val.detach() / args.accum
            consumed += len(tok_np)

        torch.nn.utils.clip_grad_norm_(model_params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        m_cpu = metrics_t.cpu().numpy()
        tot_loss, tot_ce, tot_kl, tot_val = float(m_cpu[0]), float(m_cpu[1]), float(m_cpu[2]), float(m_cpu[3])
        if not math.isfinite(tot_loss):
            raise RuntimeError(f"Nonfinite loss at step {step}")

        if step % args.ema_every == 0:
            eff_decay = args.ema_decay ** args.ema_every
            update_cpu_ema(ema_state, model, eff_decay)

        metrics = dict(
            step=step,
            epoch=cur_epoch,
            shards=n_shards,
            shard_cursor=cur_shard_cursor,
            consumed=consumed,
            loss=round(tot_loss, 4),
            ce=round(tot_ce, 4),
            kl=round(tot_kl, 4),
            val=round(tot_val, 4),
            alpha=round(alpha, 3),
            lr=cur_lr,
            masked_policy=True,
        )

        if step == 1 or steps_run == 1 or step % args.log_every == 0 or (args.max_steps > 0 and steps_run == args.max_steps):
            dt = max(1e-3, time.monotonic() - t_window)
            pos_s = (steps_in_window * eff_bs) / dt
            vram_mb = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else 0.0
            print(
                f"step {step:7d} (ep={cur_epoch} sh={n_shards}) | loss={tot_loss:.3f} ce={tot_ce:.3f} "
                f"kl={tot_kl:.3f} val={tot_val:.3f} a={alpha:.2f} lr={cur_lr:.2e} | "
                f"{pos_s:.0f} pos/s | vram={vram_mb:.0f}MB",
                flush=True,
            )
            t_window = time.monotonic()
            steps_in_window = 0

        val_report = None
        if step % args.eval_every == 0 or (args.max_steps > 0 and steps_run == args.max_steps):
            val_report = eval_val_with_ema(model, ema_state, val_data, device)
            metrics["val_eval"] = val_report
            print(f"  [MASKED VAL step {step:7d}] {val_report}", flush=True)

        if step % args.save_every == 0 or (args.max_steps > 0 and steps_run == args.max_steps):
            if step % args.ema_every != 0:
                update_cpu_ema(ema_state, model, args.ema_decay)
            save_ckpt(
                latest_path, model, ema_state, optimizer, step, consumed, cur_epoch,
                schedule_start, eff_bs, metrics, include_optimizer=True,
                epoch_seed_base=epoch_seed_base, shard_cursor=cur_shard_cursor, shard_count=n_shards,
            )
            mile_path = ckpt_dir / f"large-step-{step:07d}.pt"
            save_ckpt(
                mile_path, model, ema_state, optimizer, step, consumed, cur_epoch,
                schedule_start, eff_bs, metrics, include_optimizer=False,
                epoch_seed_base=epoch_seed_base, shard_cursor=cur_shard_cursor, shard_count=n_shards,
            )
            print(f"  [SAVED] {mile_path.name} + latest.pt", flush=True)

            if args.stockfish and args.elo_every > 0 and step % args.elo_every == 0:
                elo_script = str(ROOT / "scripts" / "elo_test_stockfish.py")
                elo_res = {}
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
                for tag, sims, b_elos in (
                    ("searchless", 0, ["1500", "1800", "2100"]),
                    ("puct32", 32, ["2000", "2300", "2550"]),
                ):
                    rep = out_dir / f"elo_{tag}_step{step:07d}.json"
                    subprocess.run(
                        [
                            sys.executable, "-u", elo_script,
                            "--checkpoint", str(mile_path),
                            "--stockfish", str(args.stockfish),
                            "--output", str(rep),
                            "--device", "cuda",
                            "--simulations", str(sims),
                            "--movetime", "0.06",
                            "--workers", "10",
                            "--bracket-pairs", "10",
                            "--bracket-elos", *b_elos,
                            "--skip-precision",
                        ],
                        check=False,
                    )
                    if rep.is_file():
                        d = json.loads(rep.read_text())
                        elo_res[tag] = dict(mle_elo=d.get("mle_elo"), ci=d.get("mle_95ci"))
                metrics["elo_milestone"] = elo_res
                print(f"  [ELO MILESTONE step {step:7d}] {elo_res}", flush=True)

        if val_report is not None or step % args.save_every == 0:
            with progress_path.open("a") as f:
                f.write(json.dumps(metrics) + "\n")

    print(f"Finished large training at step={step:,} consumed={consumed:,} ({(time.monotonic()-t_start)/60:.1f}m)", flush=True)


if __name__ == "__main__":
    main()
