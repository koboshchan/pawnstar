param(
  [string]$InitCheckpoint = "F:\pawnstar\pawnstar-runs\rl-182550-48h\promoted\stage-013-step-1500.pt",
  [string]$AnchorCheckpoint = "F:\pawnstar\pawnstar-runs\medium-v3\step-000182550.pt",
  [string]$AnchorData = "F:\pawnstar\dagger-anchor-data",
  [string]$OpeningBook = "F:\pawnstar\pawnstar-runs\rl-182550-48h\lichess_openings.txt",
  [string]$Stockfish = "F:\pawnstar\tools\stockfish\stockfish\stockfish-windows-x86-64-universal.exe",
  [string]$OutputDir = "F:\pawnstar\pawnstar-runs\dagger-sf19-24h",
  [double]$DurationHours = 24.0,
  [int]$Workers = 20
)
$ErrorActionPreference = 'Continue'
$repoRoot = Split-Path -Parent $PSScriptRoot
$py = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (!(Test-Path $py)) { $py = "python" }
New-Item -ItemType Directory -Force $OutputDir | Out-Null
$logFile = Join-Path $OutputDir "dagger.log"

Push-Location $repoRoot
try {
  & $py -u -m training.rl.dagger_sf19 `
    --init-checkpoint $InitCheckpoint `
    --anchor-checkpoint $AnchorCheckpoint `
    --anchor-data $AnchorData `
    --opening-book $OpeningBook `
    --stockfish $Stockfish `
    --output $OutputDir `
    --duration-hours $DurationHours `
    --workers $Workers `
    --pairs-per-level 45 `
    --play-movetime 0.05 `
    --max-coach-positions 12000 `
    --coach-depth 12 `
    --coach-time 0.06 `
    --window-rounds 20 `
    --steps 1000 `
    --eval-every 500 `
    --micro-batch 64 `
    --accum 2 `
    --lr 5e-6 `
    --kl-weight 0.25 `
    --gate-pairs-per-level 20 `
    --gate-movetime 0.06 `
    --promote-margin 0.025 `
    2>&1 | Tee-Object -FilePath $logFile -Append
} finally {
  Pop-Location
}