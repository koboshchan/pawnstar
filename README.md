# pawnstar

Searchless transformer chess engine (`50.6M`-parameter bidirectional Pre-LN encoder, policy + value heads).

- **Pretrained weights:** [huggingface.co/koboshchan/pawnstar](https://huggingface.co/koboshchan/pawnstar)
- **Best pure 0-search rating:** **`1946.6` Stockfish 19 `UCI_Elo`** (`95% CI [1900.2, 1991.7]`, 276 paired games, `movetime=100ms`)
- **With `128`-sim PUCT search:** **`2585.2` Stockfish 19 `UCI_Elo`** (`50.0%` vs SF 2750)

## Repository Structure

- `preprocess/` — Lichess evaluation export to slim token shards (Python reference + Rust fast path)
- `training/` — `PolicyValue` encoder, supervised trainer, ONNX INT8 exporter, and fast bitboard UCI player
- `training/rl/` — Training-only PUCT self-play distillation, Stockfish 19 DAgger, and paired Stockfish evaluation
- `engine/` — CPU ONNX UCI engine with value-aware repetition/stalemate/mate-in-1 safeguards
- `scripts/` — Calibrated Stockfish Elo ladder (`elo_test_stockfish.py`), cloud RL runner (`vm-rl-48h.sh`), and local DAgger launcher (`run-dagger-24h.ps1`)
- `lichess/` — Docker Lichess bot deployment
- `web/` — Browser client using ONNX Runtime Web

## Benchmarks (Stockfish 19 `UCI_LimitStrength`, `movetime=100ms`)

| Model & Mode | MLE Elo | 95% CI | Games |
|---|---:|---|---:|
| `medium-v3` (`step-000182550`, supervised, 0-search) | `1903.6` | `[1850.7, 1958.1]` | 274 |
| `medium-v3` + PUCT RL (`stage-013`, 0-search) | `1922.2` | `[1873.3, 1971.1]` | 276 |
| **`medium-v3` + SF19 DAgger (`round-031`, 0-search)** | **`1946.6`** | **`[1900.2, 1991.7]`** | **276** |
| `medium-v3` + `128`-sim PUCT (`FPU=0.10`) | `2585.2` | `[2495.3, 2683.0]` | 95 |

## Quick Links

- Preprocessing: [preprocess/README.md](preprocess/README.md)
- Supervised training & continuation: [training/README.md](training/README.md)
- PUCT RL & Stockfish 19 DAgger: [training/rl/README.md](training/rl/README.md)
- CPU ONNX UCI engine: [engine/README.md](engine/README.md)
- Docker Lichess bot: [lichess/README.md](lichess/README.md)
