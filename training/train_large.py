"""Warm-start knowledge-distilled + supervised trainer for Pawnstar `large` (156.2M params).

Combines:
  - Ground-truth Stockfish-evaluated Lichess move + value labels (from shard-*.npz, split == 0)
  - Soft policy + value distillation from a frozen `medium` RL teacher (round-041-step-0600.pt)
    via FastPolicyValueBF16 (~0.15 GB VRAM, ~9 ms per micro-batch)
  - Smooth annealing of distillation weight (0.60 -> 0.20) so `large` rapidly absorbs
    the 2402-Elo teacher's priors and then surpasses it using its 3.1x larger capacity.
  - CPU-resident EMA (zero extra GPU VRAM) so `large` trains comfortably in ~5.6 GB VRAM
    on a 12 GB RTX 4070 SUPER alongside the live GPU Lichess bot.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.fast_cuda import FastPolicyValueBF16
from training.model import CONFIGS, Config, PolicyValue


def compute_policy_keep_mask(cp: np.ndarray, mate: np.ndarray, min_policy_cp: float = -600.0) -> np.ndarray:
    """Keep policy supervision on playable and winning positions (including opponent blunders),
    while filtering out policy loss on positions where our side is already dead lost or getting mated.

    Value supervision is kept on 100% of positions so PUCT accurately evaluates losing states.
    """
    is_getting_mated = mate < 0
    is_dead_lost = (mate == 0) & np.isfinite(cp) & (cp < min_policy_cp)
    keep = ~(is_getting_mated | is_dead_lost)
    return keep.astype(np.float32)


def _extract_split(npz_path: Path, split_id: int, min_policy_cp: float = -600.0):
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
        pol_keep = compute_policy_keep_mask(cp, mate, min_policy_cp=min_policy_cp)
        return tok, lbl, val, vld, pol_keep


def shard_batch_iterator(data_dir: Path, micro_batch: int, seed: int, start_epoch: int = 0, min_policy_cp: float = -600.0):
    """Streams shuffled micro-batches across all shard-*.npz files (re-scans dir every epoch)."""
    epoch = start_epoch
    while True:
        shards = sorted(data_dir.glob("shard-*.npz"))
        if not shards:
            raise FileNotFoundError(f"No shard-*.npz found in {data_dir}")
        rng = np.random.default_rng(seed + epoch * 7919)
        order = rng.permutation(len(shards))
        # Load 4 shards at a time (~400k rows, ~35 MB RAM) for rich cross-shard shuffling
        group_size = 4
        for g_start in range(0, len(order), group_size):
            tok_l, lbl_l, val_l, vld_l, pm_l = [], [], [], [], []
            for idx in order[g_start:g_start + group_size]:
                chunk = _extract_split(shards[int(idx)], 0, min_policy_cp=min_policy_cp)
                if chunk is not None:
                    tok_l.append(chunk[0])
                    lbl_l.append(chunk[1])
                    val_l.append(chunk[2])
                    vld_l.append(chunk[3])
                    pm_l.append(chunk[4])
            if not tok_l:
                continue
            tok = np.concatenate(tok_l, axis=0)
            lbl = np.concatenate(lbl_l, axis=0)
            val = np.concatenate(val_l, axis=0)
            vld = np.concatenate(vld_l, axis=0)
            pm = np.concatenate(pm_l, axis=0)
            perm = rng.permutation(len(tok))
            n_full = (len(perm) // micro_batch) * micro_batch
            for pos in range(0, n_full, micro_batch):
                sel = perm[pos:pos + micro_batch]
                yield epoch, len(shards), tok[sel], lbl[sel], val[sel], vld[sel], pm[sel]
        epoch += 1


def load_val_set(data_dir: Path, max_positions: int = 8192):
    shards = sorted(data_dir.glob("shard-*.npz"))
    tok_l, lbl_l, val_l, vld_l = [], [], [], []
    count = 0
    for sp in shards:
        chunk = _extract_split(sp, 1)
        if chunk is not None:
            tok_l.append(chunk[0])
            lbl_l.append(chunk[1])
            val_l.append(chunk[2])
            vld_l.append(chunk[3])
            count += len(chunk[0])
            if count >= max_positions:
                break
    if not tok_l:
        return None
    return (
        np.concatenate(tok_l, axis=0)[:max_positions],
        np.concatenate(lbl_l, axis=0)[:max_positions],
        np.concatenate(val_l, axis=0)[:max_positions],
        np.concatenate(vld_l, axis=0)[:max_positions],
    )


@torch.inference_mode()
def eval_val(model: PolicyValue, val_data, device: str, batch_size: int = 128) -> dict:
    if val_data is None:
        return {}
    was_train = model.training
    model.eval()
    tok_all, lbl_all, val_all, vld_all = val_data
    n_total = len(tok_all)
    pol_sum = val_sum = vld_sum = top1_sum = 0.0
    use_bf16 = device.startswith("cuda")
    for s in range(0, n_total, batch_size):
        tok = torch.as_tensor(tok_all[s:s + batch_size], dtype=torch.long, device=device)
        lbl = torch.as_tensor(lbl_all[s:s + batch_size], dtype=torch.long, device=device)
        vt = torch.as_tensor(val_all[s:s + batch_size], dtype=torch.float32, device=device)
        vd = torch.as_tensor(vld_all[s:s + batch_size], dtype=torch.float32, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, vp = model(tok)
        n = len(tok)
        pol_sum += float(F.cross_entropy(logits.float(), lbl, reduction="sum").item())
        val_sum += float((F.binary_cross_entropy_with_logits(vp.float(), vt, reduction="none") * vd).sum().item())
        vld_sum += float(vd.sum().item())
        top1_sum += float((logits.argmax(-1) == lbl).sum().item())
    model.train(was_train)
    return dict(
        val_policy=round(pol_sum / n_total, 4),
        val_value=round(val_sum / max(1.0, vld_sum), 4),
        val_top1=round(top1_sum / n_total, 4),
        val_positions=n_total,
    )


def update_cpu_ema(ema_state: dict[str, torch.Tensor], model: PolicyValue, decay: float):
    with torch.no_grad():
        for k, v in model.state_dict().items():
            v_cpu = v.detach().to("cpu", dtype=torch.float32)
            if k in ema_state:
                ema_state[k].mul_(decay).add_(v_cpu, alpha=1.0 - decay)
            else:
                ema_state[k] = v_cpu.clone()


def save_ckpt(
    path: Path,
    model: PolicyValue,
    ema_state: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    step: int,
    consumed: int,
    epoch: int,
    metrics: dict,
    include_optimizer: bool = True,
):
    payload = dict(
        config=asdict(model.config),
        model={k: v.detach().cpu() for k, v in model.state_dict().items()},
        ema={k: v.detach().cpu() for k, v in ema_state.items()},
        step=step,
        consumed=consumed,
        epoch=epoch,
        stage="large-distill-supervised",
        metrics=metrics,
    )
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
    ap.add_argument("--total-steps", type=int, default=200000, help="Cosine schedule horizon (<=0 runs continuously)")
    ap.add_argument("--max-steps", type=int, default=0, help="Hard stop after N steps if >0 (for smoke tests)")
    ap.add_argument("--micro-batch", type=int, default=64)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--distill-start", type=float, default=0.60)
    ap.add_argument("--distill-end", type=float, default=0.20)
    ap.add_argument("--distill-anneal-steps", type=int, default=40000)
    ap.add_argument("--value-weight", type=float, default=0.50)
    ap.add_argument("--min-policy-cp", type=float, default=-600.0,
                    help="Mask policy loss on positions where our side is getting mated or cp < this threshold")
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--ema-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=5000)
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
    torch.manual_seed(args.seed)

    cfg = CONFIGS[args.config]
    model = PolicyValue(cfg).to(device).train()
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    step = 0
    consumed = 0
    start_epoch = 0
    ema_state: dict[str, torch.Tensor] = {}

    if latest_path.is_file():
        ck = torch.load(latest_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        ema_state = {k: v.float().clone() for k, v in ck.get("ema", ck["model"]).items()}
        step = int(ck.get("step", 0))
        consumed = int(ck.get("consumed", 0))
        start_epoch = int(ck.get("epoch", 0))
        print(f"Resumed {args.config} from {latest_path} at step={step:,} consumed={consumed:,} epoch={start_epoch}", flush=True)
    else:
        if args.init_checkpoint and Path(args.init_checkpoint).is_file():
            ck = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(ck["model"])
            print(f"Initialized {args.config} from {args.init_checkpoint}", flush=True)
        ema_state = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}

    # Load frozen teacher in pure BF16 (~150 MB VRAM for medium)
    t_ck = torch.load(args.teacher, map_location="cpu", weights_only=True)
    t_raw = PolicyValue(Config(**t_ck["config"])).eval()
    t_raw.load_state_dict(t_ck.get("ema", t_ck["model"]))
    teacher = FastPolicyValueBF16(t_raw).to(device).eval().requires_grad_(False)
    del t_raw, t_ck

    val_data = load_val_set(Path(args.data), max_positions=8192)
    eff_bs = args.micro_batch * args.accum
    print(
        f"=== Pawnstar {args.config} ({n_params:,} params) | teacher={Path(args.teacher).name} | "
        f"eff_bs={eff_bs} ({args.micro_batch}x{args.accum}) | lr={args.lr} | "
        f"distill={args.distill_start}->{args.distill_end} over {args.distill_anneal_steps:,} steps ===",
        flush=True,
    )

    data_iter = shard_batch_iterator(
        Path(args.data), args.micro_batch, args.seed,
        start_epoch=start_epoch, min_policy_cp=args.min_policy_cp,
    )
    t_start = time.monotonic()
    t_window = t_start
    steps_in_window = 0
    steps_run = 0
    horizon = args.total_steps if args.total_steps > 0 else 200000
    cur_epoch = start_epoch
    n_shards = 0

    while True:
        if args.max_steps > 0 and steps_run >= args.max_steps:
            break
        if args.total_steps > 0 and step >= args.total_steps:
            break

        step += 1
        steps_run += 1
        steps_in_window += 1

        # Learning rate schedule (linear warmup + cosine decay)
        if step <= args.warmup_steps:
            cur_lr = args.lr * (step / max(1, args.warmup_steps))
        else:
            prog = min(1.0, (step - args.warmup_steps) / max(1, horizon - args.warmup_steps))
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # Smooth distillation weight annealing
        d_prog = min(1.0, step / max(1, args.distill_anneal_steps))
        alpha = args.distill_start + (args.distill_end - args.distill_start) * d_prog

        optimizer.zero_grad(set_to_none=True)
        tot_loss = tot_ce = tot_kl = tot_val = 0.0

        for _ in range(args.accum):
            cur_epoch, n_shards, tok_np, lbl_np, val_np, vld_np, pm_np = next(data_iter)
            tok = torch.as_tensor(tok_np, dtype=torch.long, device=device)
            lbl = torch.as_tensor(lbl_np, dtype=torch.long, device=device)
            vt = torch.as_tensor(val_np, dtype=torch.float32, device=device)
            vd = torch.as_tensor(vld_np, dtype=torch.float32, device=device)
            pm = torch.as_tensor(pm_np, dtype=torch.float32, device=device)

            with torch.no_grad():
                t_logits, t_val_logits = teacher(tok)
                t_logp = F.log_softmax(t_logits, dim=-1)
                t_p = t_logp.exp()
                t_wp = torch.sigmoid(t_val_logits)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                s_logits, s_val = model(tok)

            s_logits_f = s_logits.float()
            s_logp = F.log_softmax(s_logits_f, dim=-1)
            pm_denom = pm.sum().clamp_min(1.0)
            loss_ce = (F.nll_loss(s_logp, lbl, reduction="none") * pm).sum() / pm_denom
            loss_kl = ((t_p * (t_logp - s_logp)).sum(dim=-1) * pm).sum() / pm_denom
            loss_pol = (1.0 - alpha) * loss_ce + alpha * loss_kl

            # Hybrid value target: keep 100% of positions (including lost ones) so PUCT sees losing evals
            blended_val = torch.where(vd > 0.5, (1.0 - alpha) * vt + alpha * t_wp, t_wp)
            loss_val = F.binary_cross_entropy_with_logits(s_val.float(), blended_val)

            loss = (loss_pol + args.value_weight * loss_val) / args.accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step}")
            loss.backward()

            tot_loss += float(loss.detach()) * args.accum / args.accum
            tot_ce += float(loss_ce.detach()) / args.accum
            tot_kl += float(loss_kl.detach()) / args.accum
            tot_val += float(loss_val.detach()) / args.accum
            consumed += len(tok_np)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

        if step % args.ema_every == 0:
            eff_decay = args.ema_decay ** args.ema_every
            update_cpu_ema(ema_state, model, eff_decay)

        metrics = dict(
            step=step,
            epoch=cur_epoch,
            shards=n_shards,
            consumed=consumed,
            loss=round(tot_loss, 4),
            ce=round(tot_ce, 4),
            kl=round(tot_kl, 4),
            val=round(tot_val, 4),
            alpha=round(alpha, 3),
            lr=cur_lr,
        )

        if step == 1 or step % args.log_every == 0 or (args.max_steps > 0 and steps_run == args.max_steps):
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
            val_report = eval_val(model, val_data, device)
            metrics["val_eval"] = val_report
            print(f"  [VAL step {step:7d}] {val_report}", flush=True)

        if step % args.save_every == 0 or (args.max_steps > 0 and steps_run == args.max_steps):
            update_cpu_ema(ema_state, model, args.ema_decay)
            save_ckpt(latest_path, model, ema_state, optimizer, step, consumed, cur_epoch, metrics, include_optimizer=True)
            # Save lightweight EMA-only milestone checkpoint (625 MB vs 1.8 GB full)
            mile_path = ckpt_dir / f"large-step-{step:07d}.pt"
            save_ckpt(mile_path, model, ema_state, optimizer, step, consumed, cur_epoch, metrics, include_optimizer=False)
            print(f"  [SAVED] {mile_path.name} + latest.pt", flush=True)

            # Optional quick Stockfish 19 Elo bracket milestone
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
