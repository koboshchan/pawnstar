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
  --schedule-steps 200000 `
  --micro-batch 64 `
  --accum 16 `
  --mask-workers 6 `
  --lr 1.2e-4 `
  --min-lr 1.2e-5 `
  --warmup-steps 200 `
  --weight-decay 0.05 `
  --distill-start 0.15 `
  --distill-end 0.05 `
  --distill-anneal-steps 50000 `
  --value-weight 0.50 `
  --min-policy-cp -600 `
  --ema-decay 0.9995 `
  --ema-every 4 `
  --eval-every 250 `
  --save-every 1000 `
  --elo-every 5000 `
  --log-every 25 `
  *>> $logFile
