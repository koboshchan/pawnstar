#!/usr/bin/env bash
set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

WORKDIR="$HOME/pawnstar-rl-48h"
REPO="$WORKDIR/repo"
ANCHOR="$HOME/pawnstar/runs/medium-v3/step-000182550.pt"
BEST="$WORKDIR/best.pt"
STAGES="$WORKDIR/stages"
PROMOTED="$WORKDIR/promoted"
LOG="$WORKDIR/rl-48h.log"
PROGRESS="$WORKDIR/progress.jsonl"
V2_MIN_STAGE="${RL_V2_MIN_STAGE:-20}"
REPLAY_WINDOW="${RL_REPLAY_WINDOW:-16}"
OPENING_BOOK="$WORKDIR/lichess_openings.txt"
SF_BIN="${RL_SF_BIN:-$WORKDIR/stockfish/stockfish/stockfish-linux-x86-64-universal}"

mkdir -p "$WORKDIR" "$REPO" "$STAGES" "$PROMOTED"
exec > >(tee -a "$LOG") 2>&1

PY=/usr/bin/python3
export PATH="$HOME/.local/bin:/usr/bin:$PATH"

echo "=== [$(date -u +%FT%TZ)] Starting v4 Stockfish-19-Gated RL (128 sims, FPU=0.10, 75% Lichess openings, q_val=0.5, tau=1.0, kl=0.30, lr=1e-5, eval@400/800/1200, window=${REPLAY_WINDOW}, double gate: 1000g vs_best>=50.5% AND 120g paired SF19>=best+0.8%) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ ! -f "$ANCHOR" ]; then
  echo "ERROR: Missing anchor checkpoint $ANCHOR"
  exit 1
fi
if [ ! -x "$SF_BIN" ]; then
  echo "ERROR: Missing executable Stockfish binary $SF_BIN"
  exit 1
fi
if [ ! -f "$BEST" ]; then
  cp -a "$ANCHOR" "$BEST"
  echo "Initialized best.pt from $ANCHOR"
fi

START_EPOCH=$(date +%s)
MAX_SECONDS=167400
DEADLINE_EPOCH="${RL_DEADLINE_EPOCH:-$((START_EPOCH + MAX_SECONDS))}"

# Determine next stage index (auto-resume safe)
STAGE=1
while [ -d "$STAGES/$(printf 'stage-%03d' "$STAGE")" ]; do
  if [ -f "$STAGES/$(printf 'stage-%03d' "$STAGE")/stage_eval.json" ]; then
    STAGE=$((STAGE + 1))
  else
    rm -rf "$STAGES/$(printf 'stage-%03d' "$STAGE")"
    break
  fi
done

cd "$REPO"

while true; do
  NOW=$(date +%s)
  REMAINING=$((DEADLINE_EPOCH - NOW))
  if [ "$NOW" -ge "$DEADLINE_EPOCH" ]; then
    echo "=== [$(date -u +%FT%TZ)] Reached deadline. Exiting stage loop for final confirmation. ==="
    break
  fi

  SNAME=$(printf 'stage-%03d' "$STAGE")
  OUT="$STAGES/$SNAME"
  SEED=$((2000 + STAGE))

  # Collect up to (REPLAY_WINDOW - 1) most recent clean replay.npz shards (stage >= V2_MIN_STAGE)
  EXTRA_REPLAYS=()
  MAX_EXTRA=$((REPLAY_WINDOW - 1))
  for ((k=STAGE-1; k>=V2_MIN_STAGE; k--)); do
    CAND_RP="$STAGES/$(printf 'stage-%03d' "$k")/replay.npz"
    if [ -f "$CAND_RP" ]; then
      EXTRA_REPLAYS+=("$CAND_RP")
      if [ "${#EXTRA_REPLAYS[@]}" -ge "$MAX_EXTRA" ]; then
        break
      fi
    fi
  done

  echo ""
  echo "=== [$(date -u +%FT%TZ)] Starting v4 $SNAME (seed=$SEED, extra_replays=${#EXTRA_REPLAYS[@]}, remaining=${REMAINING}s) ==="

  TRAIN_ARGS=(
    --checkpoint "$BEST"
    --anchor "$ANCHOR"
    --output "$OUT"
    --device cuda
    --games 256
    --parallel 256
    --simulations 128
    --max-plies 300
    --temperature-plies 12
    --noise 0.15
    --post-noise 0.0
    --fpu-reduction 0.10
    --q-value-weight 0.5
    --policy-temp 1.0
    --steps 1200
    --max-epochs 1.5
    --batch-size 128
    --lr 1e-5
    --cosine-lr
    --ema-decay 0.99
    --kl-weight 0.30
    --value-weight 0.5
    --eval-every 400
    --eval-pairs 16
    --seed "$SEED"
  )
  if [ -f "$OPENING_BOOK" ]; then
    TRAIN_ARGS+=(--opening-book "$OPENING_BOOK" --opening-book-frac 0.75)
  fi
  if [ "${#EXTRA_REPLAYS[@]}" -gt 0 ]; then
    TRAIN_ARGS+=(--extra-replay "${EXTRA_REPLAYS[@]}")
  fi

  "$PY" -u -m training.rl.train "${TRAIN_ARGS[@]}"

  echo "=== [$(date -u +%FT%TZ)] Evaluating v4 $SNAME candidates (200g screen + 1000g vs_best + paired 120g Stockfish 19 gate) ==="
  PYTHONPATH=. "$PY" -u - "$STAGE" "$OUT" "$BEST" "$ANCHOR" "$PROMOTED" "$PROGRESS" "$SF_BIN" <<'PYEOF'
import json, math, shutil, sys, time
from pathlib import Path
from training.rl.train import load_model
from training.rl.search import Network
from training.rl.evaluate import evaluate
from training.rl.sf_eval import evaluate_vs_stockfish

stage = int(sys.argv[1])
out_dir = Path(sys.argv[2])
best_path = Path(sys.argv[3])
anchor_path = Path(sys.argv[4])
promoted_dir = Path(sys.argv[5])
progress_path = Path(sys.argv[6])
sf_bin = sys.argv[7]

anchor = Network(load_model(str(anchor_path), "cuda", require_ema=True, supervised=True), "cuda", batch_size=256)
best_is_anchor = (best_path.stat().st_size == anchor_path.stat().st_size and best_path.read_bytes()[:256] == anchor_path.read_bytes()[:256])
cur_best = anchor if best_is_anchor else Network(load_model(str(best_path), "cuda", require_ema=True, supervised=False), "cuda", batch_size=256)

def run_match(cand, opp, pairs, seed, label):
    t0 = time.monotonic()
    ev = evaluate(cand, opp, pairs=pairs, max_plies=300, seed=seed)
    dt = time.monotonic() - t0
    score = ev["score"]
    pair_avgs = [sum(p) / 2.0 for p in ev["pair_scores"] if None not in p]
    n = len(pair_avgs)
    mean = sum(pair_avgs) / n
    se = (sum((x - mean) ** 2 for x in pair_avgs) / (n * (n - 1))) ** 0.5
    elo = -400 * math.log10(1 / score - 1) if 0 < score < 1 else (999.0 if score == 1 else -999.0)
    elo_lo = -400 * math.log10(1 / max(1e-6, score - 1.96 * se) - 1)
    elo_hi = -400 * math.log10(1 / min(1 - 1e-6, score + 1.96 * se) - 1)
    return dict(
        label=label, games=ev["games"], wins=ev["wins"], draws=ev["draws"], losses=ev["losses"],
        truncated=ev["truncated"], score=round(score, 4), complete_pairs=n,
        pair_se=round(se, 4), elo_delta=round(elo, 1),
        elo_95ci=[round(elo_lo, 1), round(elo_hi, 1)],
        elapsed_s=round(dt, 1), seed=seed,
    )

# Stage A: 200-game screen on all saved snapshots vs current_best
snap_paths = sorted(out_dir.glob("step-*.pt"))
eval_seed_screen = 5000 + stage
candidates = {}
winner_path, winner_score = None, -1.0
for sp in snap_paths:
    cand = Network(load_model(str(sp), "cuda", require_ema=True, supervised=False), "cuda", batch_size=256)
    r_best = run_match(cand, cur_best, 100, eval_seed_screen, f"s{stage:03d}_{sp.stem}_screen200")
    candidates[sp.name] = dict(screen_200g_vs_best=r_best)
    print(f"  [SCREEN 200g] {sp.name}: vs_best={r_best['score']*100:.2f}% ({r_best['elo_delta']:+.1f} Elo, {r_best['wins']}W/{r_best['draws']}D/{r_best['losses']}L)", flush=True)
    if r_best["score"] > winner_score:
        winner_score = r_best["score"]
        winner_path = sp

winner_name = winner_path.name
winner_step = int(winner_path.stem.split("-")[1])
confirm_vs_best = None
sf_cand = None
sf_best = None
sf_delta = None
confirm_vs_anchor = None
promoted = False
promoted_file = None

# Stage B: 1000-game confirmation vs best.pt when screen >= 50.5%
if winner_score >= 0.505:
    cand = Network(load_model(str(winner_path), "cuda", require_ema=True, supervised=False), "cuda", batch_size=256)
    confirm_vs_best = run_match(cand, cur_best, 500, 8000 + stage, f"s{stage:03d}_{winner_path.stem}_confirm1000_vs_best")
    print(f"  [GATE 1000g vs_best] {winner_name}: {confirm_vs_best['score']*100:.2f}% ({confirm_vs_best['elo_delta']:+.1f} Elo, CI={confirm_vs_best['elo_95ci']}, {confirm_vs_best['wins']}W/{confirm_vs_best['draws']}D/{confirm_vs_best['losses']}L)", flush=True)
    if confirm_vs_best["score"] >= 0.505:
        # Stage C: Paired external Stockfish 19 gate on identical fresh 120 games (60 pairs @ SF 1950)
        sf_seed = 7000 + stage
        sf_cand = evaluate_vs_stockfish(cand, sf_bin, sf_elo=1950, pairs=60, seed=sf_seed, movetime=0.08, max_plies=240, workers=6)
        sf_best = evaluate_vs_stockfish(cur_best, sf_bin, sf_elo=1950, pairs=60, seed=sf_seed, movetime=0.08, max_plies=240, workers=6)
        sf_delta = round(sf_cand["score"] - sf_best["score"], 4)
        print(f"  [GATE SF19 120g @1950] cand={sf_cand['score']*100:.2f}% ({sf_cand['implied_elo']} Elo, {sf_cand['wins']}W/{sf_cand['draws']}D/{sf_cand['losses']}L) vs best={sf_best['score']*100:.2f}% ({sf_best['implied_elo']} Elo, {sf_best['wins']}W/{sf_best['draws']}D/{sf_best['losses']}L) | delta={sf_delta*100:+.2f}%", flush=True)
        if sf_delta >= 0.008:
            promoted = True
            tmp = best_path.with_suffix(".tmp")
            shutil.copy2(winner_path, tmp)
            tmp.replace(best_path)
            promoted_file = promoted_dir / f"stage-{stage:03d}-step-{winner_step:04d}.pt"
            shutil.copy2(winner_path, promoted_file)
            print(f"PROMOTED stage-{stage:03d} {winner_name} -> best.pt (1000g vs_best={confirm_vs_best['score']*100:.2f}% / {confirm_vs_best['elo_delta']:+.1f} Elo, SF19 delta={sf_delta*100:+.2f}%)", flush=True)
            confirm_vs_anchor = run_match(cand, anchor, 500, 2026, f"stage-{stage:03d}_best_vs_182550_1000g")
            print("CONFIRM_1000G_VS_182550:", json.dumps(confirm_vs_anchor), flush=True)
        else:
            print(f"KEPT previous best.pt (SF19 paired delta {sf_delta*100:+.2f}% < +0.80%; blocked self-play overfitting!)", flush=True)
    else:
        print(f"KEPT previous best.pt (1000g gate {confirm_vs_best['score']*100:.2f}% < 50.5% vs current best)", flush=True)
else:
    print(f"KEPT previous best.pt (200g screen {winner_score*100:.2f}% < 50.5% vs current best; replay shard kept)", flush=True)

# Clean up intermediate .pt files in out_dir (promoted copy is already in promoted/)
for p in out_dir.glob("step-*.pt"):
    p.unlink(missing_ok=True)

# Keep bounded number of promoted checkpoints on VM disk (local sync keeps all)
prom_files = sorted(promoted_dir.glob("stage-*.pt"))
if len(prom_files) > 16:
    for old_p in prom_files[2:-14]:
        old_p.unlink(missing_ok=True)

summary = dict(
    stage=stage,
    v4=True,
    timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    winner=winner_name,
    promoted=promoted,
    promoted_file=str(promoted_file) if promoted_file else None,
    candidates=candidates,
    confirm_vs_best=confirm_vs_best,
    sf19_cand=sf_cand,
    sf19_best=sf_best,
    sf19_delta=sf_delta,
    confirm_1000g=confirm_vs_anchor,
)
(out_dir / "stage_eval.json").write_text(json.dumps(summary, indent=2))
with progress_path.open("a") as f:
    f.write(json.dumps(dict(
        stage=stage,
        v4=True,
        ts=summary["timestamp"],
        promoted=promoted,
        winner=winner_name,
        screen_200g_score=winner_score,
        screen_200g_elo=candidates[winner_name]["screen_200g_vs_best"]["elo_delta"],
        gate_1000g_vs_best_elo=confirm_vs_best["elo_delta"] if confirm_vs_best else None,
        sf19_cand_elo=sf_cand["implied_elo"] if sf_cand else None,
        sf19_best_elo=sf_best["implied_elo"] if sf_best else None,
        sf19_delta=sf_delta,
        confirm_1000g_elo=confirm_vs_anchor["elo_delta"] if confirm_vs_anchor else None,
        confirm_1000g_ci=confirm_vs_anchor["elo_95ci"] if confirm_vs_anchor else None,
    )) + "\n")
PYEOF

  STAGE=$((STAGE + 1))
done

echo "=== [$(date -u +%FT%TZ)] Running FINAL 1000g vs 182550 + 160g Stockfish 19 confirmation ==="
PYTHONPATH=. "$PY" -u - "$BEST" "$ANCHOR" "$SF_BIN" "$WORKDIR/final_confirm_1000g.json" <<'PYEOF'
import json, math, sys, time
from pathlib import Path
from training.rl.train import load_model
from training.rl.search import Network
from training.rl.evaluate import evaluate
from training.rl.sf_eval import evaluate_vs_stockfish

best_path, anchor_path, sf_bin, out_path = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
anchor = Network(load_model(str(anchor_path), "cuda", require_ema=True, supervised=True), "cuda", batch_size=256)
best = Network(load_model(str(best_path), "cuda", require_ema=True, supervised=False), "cuda", batch_size=256)
t0 = time.monotonic()
ev = evaluate(best, anchor, pairs=500, max_plies=300, seed=2026)
dt = time.monotonic() - t0
score = ev["score"]
pair_avgs = [sum(p) / 2.0 for p in ev["pair_scores"] if None not in p]
n = len(pair_avgs)
mean = sum(pair_avgs) / n
se = (sum((x - mean) ** 2 for x in pair_avgs) / (n * (n - 1))) ** 0.5
elo = -400 * math.log10(1 / score - 1) if 0 < score < 1 else None
elo_lo = -400 * math.log10(1 / max(1e-6, score - 1.96 * se) - 1)
elo_hi = -400 * math.log10(1 / min(1 - 1e-6, score + 1.96 * se) - 1)
sf_best = evaluate_vs_stockfish(best, sf_bin, sf_elo=1950, pairs=80, seed=2026, movetime=0.08, max_plies=240, workers=6)
sf_anchor = evaluate_vs_stockfish(anchor, sf_bin, sf_elo=1950, pairs=80, seed=2026, movetime=0.08, max_plies=240, workers=6)
res = dict(
    match="final_48h_best_vs_182550_ema",
    games=ev["games"], wins=ev["wins"], draws=ev["draws"], losses=ev["losses"],
    truncated=ev["truncated"], score=round(score, 4), complete_pairs=n,
    pair_se=round(se, 4), elo_delta=round(elo, 1) if elo is not None else None,
    elo_95ci=[round(elo_lo, 1), round(elo_hi, 1)], elapsed_s=round(dt, 1), seed=2026,
    sf19_best_160g=sf_best,
    sf19_anchor_160g=sf_anchor,
)
out_path.write_text(json.dumps(res, indent=2))
print("FINAL_CONFIRM_1000G:", json.dumps(res), flush=True)
PYEOF

echo "DONE $(date -u +%FT%TZ)" > "$WORKDIR/RL48H_DONE"
echo "=== [$(date -u +%FT%TZ)] 48h RL complete! Waiting 10m for local SCP sync, then stopping VM (keeping disk)... ==="
sleep 600
sudo shutdown -h now
