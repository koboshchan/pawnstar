$ErrorActionPreference = 'Continue'

$py = "F:\pawnstar\pawnstar-train\.venv\Scripts\python.exe"
$script = "F:\pawnstar\pawnstar-train\training\train_large.py"
$outDir = "F:\pawnstar\pawnstar-runs\large-v1"
New-Item -ItemType Directory -Force $outDir | Out-Null
$logFile = Join-Path $outDir "train_large.log"

$env:PYTHONUNBUFFERED = "1"

& $py -u $script `
  --config large `
  --data "F:\pawnstar\dagger-anchor-data" `
  --teacher "F:\pawnstar\pawnstar-runs\puct32-rl\promoted\round-041-step-0600.pt" `
  --init-checkpoint "F:\pawnstar\pawnstar-runs\large-v1\init-step-000000000.pt" `
  --stockfish "F:\pawnstar\tools\stockfish\stockfish\stockfish-windows-x86-64-universal.exe" `
  --output $outDir `
  --total-steps 0 `
  --schedule-steps 160000 `
  --micro-batch 64 `
  --accum 4 `
  --mask-workers 6 `
  --lr 1.5e-4 `
  --min-lr 1.5e-5 `
  --warmup-steps 500 `
  --weight-decay 0.05 `
  --distill-start 0.50 `
  --distill-end 0.15 `
  --distill-anneal-steps 40000 `
  --value-weight 0.50 `
  --min-policy-cp -600 `
  --ema-decay 0.998 `
  --ema-every 10 `
  --eval-every 1000 `
  --save-every 2500 `
  --elo-every 15000 `
  --log-every 100 `
  *>> $logFile
