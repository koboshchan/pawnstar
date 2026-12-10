$ErrorActionPreference = 'Continue'

$py = "F:\pawnstar\pawnstar-train\.venv\Scripts\python.exe"
$script = "F:\pawnstar\pawnstar-train\training\rl\puct32_rl.py"
$outDir = "F:\pawnstar\pawnstar-runs\puct32-rl"
New-Item -ItemType Directory -Force $outDir | Out-Null
$logFile = Join-Path $outDir "puct32_rl.log"

$env:PYTHONUNBUFFERED = "1"

& $py -u $script `
  --init-checkpoint "F:\pawnstar\pawnstar-runs\rl-182550-48h\promoted\stage-013-step-1500.pt" `
  --anchor-checkpoint "F:\pawnstar\pawnstar-runs\medium-v3\step-000182550.pt" `
  --anchor-data "F:\pawnstar\dagger-anchor-data" `
  --opening-book "F:\pawnstar\pawnstar-runs\rl-182550-48h\lichess_openings.txt" `
  --stockfish "F:\pawnstar\tools\stockfish\stockfish\stockfish-windows-x86-64-universal.exe" `
  --output $outDir `
  --duration-hours 48 `
  --workers 10 `
  --selfplay-games 64 `
  --selfplay-parallel 64 `
  --full-sims 192 `
  --fast-sims 32 `
  --full-frac 0.30 `
  --max-audit 2500 `
  --audit-depth 12 `
  --audit-time 0.05 `
  --window-rounds 16 `
  --steps 600 `
  --eval-every 300 `
  --micro-batch 64 `
  --accum 2 `
  --lr 3e-6 `
  --kl-weight 0.20 `
  --value-weight 1.50 `
  --gate-sf32-pairs 12 `
  --gate-h2h32-pairs 32 `
  --gate-h2h0-pairs 64 `
  --gate-sf0-pairs 16 `
  --min-joint-gain 0.020 `
  --min-h2h32 0.515 `
  --min-h2h0 0.495 `
  --max-sf-drop 0.040 `
  *>> $logFile
