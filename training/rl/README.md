# Training-only RL distillation

This optional offline stage initializes from the supervised v3 EMA and teaches the
same 1968-action policy head to imitate training-time PUCT visit distributions.
The shipped website, UCI player, and Lichess bot remain **pure legal argmax**.
Nothing here is imported by serving code. There is no deployment, allocation,
continuous controller, automatic promotion, or unattended retry.

## Run a finite stage

From the repository root, with the existing training requirements installed:

```sh
python -m pytest training/tests training/rl/tests -q
python -m training.rl.train \
  --checkpoint /path/to/supervised-v3-ema.pt \
  --anchor /path/to/supervised-v3-ema.pt \
  --output runs/rl-stage-001 --device cuda \
  --games 128 --parallel 32 --simulations 32 --max-plies 300 \
  --steps 100 --batch-size 64 --lr 1e-6 --kl-weight 1 \
  --eval-every 50 --eval-pairs 16
```

The checkpoint must contain EMA weights. For a subsequent stage, use the previous
RL checkpoint as `--checkpoint`, but keep `--anchor` fixed to the **original
supervised EMA**. RL-produced anchors are rejected. Only load checkpoints from a
trusted source; loading explicitly uses PyTorch's restricted `weights_only=True`.
Output directories must be empty. The command runs exactly one finite stage.
A validated existing `--replay replay.npz` can replace self-play generation.

## Search and targets

PUCT retains the complete python-chess move stack, including repetition and
draw-claim history. Each simulation selects one leaf per independent root and
batches network inference across roots. Rules, castling, en passant, promotion,
and black-side canonicalization reuse python-chess and Pawnstar's existing
encoder/move vocabulary, not another engine or evaluator.

Values are **side-to-move win probabilities**, not signed scores. The v3 value
logit is sigmoid-transformed; each backup complements the probability at every
ply. Checkmate is 0 for the checkmated side; draws are 0.5. Root priors mix 25%
Dirichlet(alpha=0.3) noise. Moves sample visit counts for the first 24 plies, then
choose the most visited move. Only legal root visit probabilities become policy
targets. Search budgets must be positive.

Completed game outcomes provide white/black-relative value targets of 1, 0,
or 0.5. A move-cap game is marked **truncated**: its policy targets remain usable,
but its value loss is masked out. It is never silently relabeled a draw.
Reports include truncation and value-supervised position counts.

The objective is masked visit-target cross entropy + `kl_weight * KL(anchor || current)`
on legal actions + `value_weight * BCE(outcome)`. The anchor is frozen and stays
in eval mode. Positive KL weight is mandatory. AdamW, a conservative learning
rate, gradient clipping, and nonfinite checks provide additional safeguards.
This does not guarantee improvement or prevent all distribution shift.

Sparse, compressed NPZ replay stores tokens, legal IDs, visit distributions,
outcomes, and value-valid bits. Replay loading forbids pickled arrays and
validates legality and probability normalization.

## Evaluation and artifacts

Every `--eval-every` updates and at the final step, the current network plays the
fixed previous checkpoint using **only legal policy argmax on both sides**.
Seeded random legal openings are paired with colors swapped. There is no tree,
value reranking, root noise, or sampling during match play. Each game has an
explicit ply cap. Truncations are reported separately with null pair scores and
are excluded from completed-game score, not counted as draws. Small smoke
matches and heavily truncated samples are not strength evidence.

Outputs are `manifest.json` (source/anchor SHA256, seed and settings),
`replay.npz`, `report.json`, and atomic `step-*.pt` snapshots compatible with the
existing searchless Player/exporter. The output EMA key deliberately holds the
current distilled parameters, not a second moving average. Periodic snapshots
compare to the fixed input checkpoint; this command does not auto-promote a winner
or run multiple stages. Inspect paired results and use an independent adequate
match before choosing another stage or requesting deployment.

Memory use scales with positions in one stage and roots times simulations.
This is a small auditable reference stage, not a large distributed trainer.
Use a GPU for the medium network. A four-simulation smoke checks plumbing only;
use a meaningful search budget for a separately approved training experiment.

## Upgraded PUCT RL & Stockfish 19 DAgger

### Search & Self-Play Enhancements
- `training/play.py`: Direct bitboard `encode_board` and tuple `MOVE_ID` lookup (2.8× faster than FEN round-trip, bit-exact) plus value-aware threefold/twofold repetition, stalemate, and mate-in-1 handling in `Player.move`.
- `training/rl/search.py`: Proper First-Play Urgency (`parent_q - fpu_reduction`), `push/pop` tree traversal, cached leaf terminals, BF16 CUDA inference, and optional `return_q=True`.
- `training/rl/selfplay.py`: Configurable `--post-noise`, balanced `--opening-book` starts, search-backed value blending (`--q-value-weight`), and fast trusted shard reloading (`load_replay(..., validate_legal=False)`).
- `training/rl/train.py`: Multi-shard sliding replay window (`--extra-replay`), `--max-epochs`, cosine LR schedule (`--cosine-lr`), weight EMA (`--ema-decay`), BF16 autocast, and `--policy-temp`.
- `training/rl/sf_eval.py`: Parallel `UCI_LimitStrength` Stockfish evaluator used for external promotion gating in `scripts/vm-rl-48h.sh`.

### Local Stockfish 19 DAgger (`training/rl/dagger_sf19.py`)
Interactive on-policy coaching against multi-level Stockfish 19 (`1500 / 1800 / 2100 / 2400`):
1. Plays pure 0-search legal-argmax games from balanced openings to expose on-policy mistakes.
2. Labels positions with full-strength Stockfish 19 (`MultiPV=2`, `depth=12`), upweighting mistakes `3×` and winning repetition/stalemate blunders `5×`.
3. Trains in BF16 on 50% sliding-window DAgger positions + 50% original Lichess supervised anchor shards with KL anchoring (`kl_weight=0.25`) and EMA (`0.99`).
4. Gates promotions on fresh 160-game paired Stockfish 19 matches across `1500 / 1800 / 2050 / 2300` and runs the full 276-game calibrated ladder (`scripts/elo_test_stockfish.py`) every 5th promotion.

```sh
python -m training.rl.dagger_sf19 \
  --init-checkpoint /path/to/best.pt \
  --anchor-checkpoint /path/to/step-000182550.pt \
  --anchor-data /path/to/lichess-anchor-shards \
  --stockfish /path/to/stockfish \
  --output runs/dagger-sf19
```

