"""Finite offline distillation stage with optional sliding replay window, cosine LR, and EMA."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from training.model import Config, PolicyValue, build_adamw
from training.rl.search import Network
from training.rl.selfplay import selfplay, save_replay, load_replay
from training.rl.evaluate import evaluate


def load_model(path, device="cpu", require_ema=False, supervised=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if supervised and state.get("stage", "").startswith("rl"):
        raise ValueError("Anchor must be the original supervised checkpoint, not RL weights")
    if require_ema and "ema" not in state:
        raise ValueError("Self-play initialization requires a supervised EMA checkpoint")
    model = PolicyValue(Config(**state["config"]))
    model.load_state_dict(state["ema"] if "ema" in state else state["model"])
    return model.to(device).eval()


def batch(records, indices, device):
    rows = [records[int(i)] for i in indices]
    n = len(rows)
    tokens = torch.as_tensor(np.stack([r[0] for r in rows]), dtype=torch.long, device=device)
    mask_np = np.zeros((n, 1968), dtype=np.bool_)
    pi_np = np.zeros((n, 1968), dtype=np.float32)
    lengths = np.array([len(r[1]) for r in rows], dtype=np.int64)
    if int(lengths.sum()) > 0:
        row_ix = np.repeat(np.arange(n, dtype=np.int64), lengths)
        col_ix = np.concatenate([np.asarray(r[1], dtype=np.int64) for r in rows])
        vals = np.concatenate([np.asarray(r[2], dtype=np.float32) for r in rows])
        mask_np[row_ix, col_ix] = True
        pi_np[row_ix, col_ix] = vals
    mask = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
    pi = torch.as_tensor(pi_np, dtype=torch.float32, device=device)
    value = torch.as_tensor(np.array([r[3] for r in rows], dtype=np.float32), device=device)
    valid = torch.as_tensor(np.array([r[4] for r in rows], dtype=np.float32), device=device)
    return tokens, mask, pi, value, valid


def objective(outputs, anchor_logits, data, kl_weight=1., value_weight=.5):
    _, mask, pi, value, valid = data
    logits, predicted = outputs
    logp = logits.float().masked_fill(~mask, -1e9).log_softmax(-1)
    with torch.no_grad():
        anchor_logp = anchor_logits.float().masked_fill(~mask, -1e9).log_softmax(-1)
        anchor_p = anchor_logp.exp()
    policy_loss = -(pi*logp).sum(-1).mean()
    kl = (anchor_p*(anchor_logp-logp)).sum(-1).mean()
    value_loss = (F.binary_cross_entropy_with_logits(predicted.float(), value,
                  reduction="none")*valid).sum()/valid.sum().clamp_min(1)
    loss = policy_loss + kl_weight*kl + value_weight*value_loss
    return loss, dict(policy=float(policy_loss.detach()), kl=float(kl.detach()),
                      value=float(value_loss.detach()), loss=float(loss.detach()))


def fingerprint(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--anchor", help="Original supervised EMA; required after first RL stage")
    p.add_argument("--output", required=True)
    p.add_argument("--replay", help="Reuse a validated NPZ rather than generate games")
    p.add_argument("--extra-replay", nargs="*", default=[],
                   help="Additional prior replay NPZ shards to mix into the sliding training window")
    p.add_argument("--device", default="cpu")
    p.add_argument("--games", type=int, default=32)
    p.add_argument("--parallel", type=int, default=32)
    p.add_argument("--simulations", type=int, default=32)
    p.add_argument("--max-plies", type=int, default=300)
    p.add_argument("--temperature-plies", type=int, default=20)
    p.add_argument("--noise", type=float, default=0.25)
    p.add_argument("--post-noise", type=float, default=0.0)
    p.add_argument("--fpu-reduction", type=float, default=0.10)
    p.add_argument("--random-opening-frac", type=float, default=0.0)
    p.add_argument("--random-opening-plies", type=int, default=6)
    p.add_argument("--opening-book", help="Path to newline-separated balanced FENs for diverse self-play starts")
    p.add_argument("--opening-book-frac", type=float, default=0.0)
    p.add_argument("--q-value-weight", type=float, default=0.0)
    p.add_argument("--policy-temp", type=float, default=1.0,
                   help="Sharpen replay visit targets via pi^(1/tau) when < 1.0")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--max-epochs", type=float, default=0.0,
                   help="If >0, cap steps to avoid overfitting smaller early replay buffers")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--cosine-lr", action="store_true")
    p.add_argument("--ema-decay", type=float, default=0.0)
    p.add_argument("--kl-weight", type=float, default=1.)
    p.add_argument("--value-weight", type=float, default=.5)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-pairs", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if (min(args.steps, args.batch_size, args.eval_every, args.eval_pairs,
            args.games, args.parallel, args.simulations, args.max_plies) < 1
            or args.lr <= 0 or args.kl_weight <= 0 or args.value_weight < 0):
        p.error("Positive bounds, learning rate and KL weight required")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        p.error("Output must be empty; never overwrite a previous run")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    previous = load_model(args.checkpoint, args.device, require_ema=True)
    anchor = load_model(args.anchor or args.checkpoint, args.device, require_ema=True, supervised=True)
    anchor.requires_grad_(False)
    previous.requires_grad_(False)
    model = deepcopy(previous).requires_grad_(True)
    ema_model = deepcopy(previous).requires_grad_(False) if args.ema_decay > 0 else None
    manifest = dict(args=vars(args), checkpoint_sha256=fingerprint(args.checkpoint),
                    anchor_sha256=fingerprint(args.anchor or args.checkpoint),
                    torch=str(torch.__version__))
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.replay:
        fresh_records, results = load_replay(args.replay), {"reused": True}
    else:
        opening_fens = None
        if args.opening_book:
            opening_fens = [ln.strip() for ln in Path(args.opening_book).read_text().splitlines() if ln.strip()]
        fresh_records, results = selfplay(
            Network(previous, args.device, batch_size=max(256, args.parallel)),
            args.games, args.parallel, args.simulations, args.max_plies, args.seed,
            temperature_plies=args.temperature_plies, noise=args.noise,
            post_noise=args.post_noise, fpu_reduction=args.fpu_reduction,
            random_opening_frac=args.random_opening_frac,
            random_opening_plies=args.random_opening_plies,
            q_value_weight=args.q_value_weight,
            opening_fens=opening_fens,
            opening_book_frac=args.opening_book_frac)
    save_replay(out/"replay.npz", fresh_records)

    records = list(fresh_records)
    for ep in args.extra_replay:
        p_extra = Path(ep)
        if p_extra.is_file():
            records.extend(load_replay(p_extra, validate_legal=False))
    if args.policy_temp > 0 and abs(args.policy_temp - 1.0) > 1e-6:
        inv_t = 1.0 / args.policy_temp
        sharpened = []
        for tok, ids, pi, val, valid in records:
            p = np.power(np.maximum(pi, 1e-12), inv_t)
            s = p.sum()
            p = (p / s).astype(np.float32) if s > 0 else pi
            sharpened.append((tok, ids, p, val, valid))
        records = sharpened
    total_steps = args.steps
    if args.max_epochs > 0:
        cap = max(200, int(round(args.max_epochs * len(records) / args.batch_size)))
        total_steps = min(args.steps, cap)
    print(f"distill pool_positions={len(records)} (fresh={len(fresh_records)}, extra_shards={len(args.extra_replay)}, policy_temp={args.policy_temp}) total_steps={total_steps}", flush=True)

    optimizer = build_adamw(model, lr=args.lr, weight_decay=.01, decouple_wd=True)
    metrics = []
    warmup = max(1, int(0.05 * total_steps))
    for step in range(1, total_steps+1):
        if args.cosine_lr:
            if step <= warmup:
                cur_lr = args.lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                cur_lr = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
        data = batch(records, rng.integers(len(records), size=args.batch_size), args.device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        use_bf16 = torch.device(args.device).type == "cuda"
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            anchor_logits, _ = anchor(data[0])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            outputs = model(data[0])
        loss, report = objective(outputs, anchor_logits, data,
                                 args.kl_weight, args.value_weight)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite RL loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if ema_model is not None:
            with torch.no_grad():
                d = args.ema_decay
                for ep_p, p_m in zip(ema_model.parameters(), model.parameters()):
                    ep_p.mul_(d).add_(p_m, alpha=1.0 - d)
        report["step"] = step
        is_eval = (step % args.eval_every == 0) or (step == total_steps)
        if is_eval:
            eval_net_model = ema_model if ema_model is not None else model
            report["eval"] = evaluate(Network(eval_net_model, args.device),
                                      Network(previous, args.device),
                                      args.eval_pairs, args.max_plies, args.seed+1)
            raw_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            ema_state = {k: v.detach().cpu() for k, v in eval_net_model.state_dict().items()}
            path = out/f"step-{step:09d}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(dict(config=asdict(model.config), model=raw_state, ema=ema_state,
                            step=step, stage="rl-distillation", provenance=manifest), tmp)
            tmp.replace(path)
        metrics.append(report)
        if step == 1 or step % 50 == 0 or is_eval:
            print(json.dumps(report), flush=True)
        if is_eval:
            (out/"report.json").write_text(json.dumps(dict(results=results,
                positions=len(records), fresh_positions=len(fresh_records),
                value_positions=sum(r[4] for r in records),
                metrics=metrics), indent=2))


if __name__ == "__main__":
    main()


