import chess
import numpy as np
import torch
import pytest
from training.legal import mask_from_tokens
from training.model import Config, PolicyValue
from training.play import encode_board
from training.train_large import (
    _raw_batch_iterator,
    compute_distill_alphas,
    compute_policy_keep_mask,
    eval_val_with_ema,
    fast_packed_legal_mask,
    unpack_legal_masks,
    unpack_legal_masks_gpu,
    update_cpu_ema,
)


def test_policy_keep_mask_filters_our_lost_positions_and_keeps_opponent_blunders():
    # Positions:
    # 0: opponent blundered (+800 cp) -> keep (1.0)
    # 1: we have forced mate (+3) -> keep (1.0)
    # 2: equal position (0 cp) -> keep (1.0)
    # 3: slightly worse (-400 cp) -> keep (1.0)
    # 4: we blundered / dead lost (-800 cp) -> filter out (0.0)
    # 5: we are getting forced mated (-4) -> filter out (0.0)
    cp = np.array([800.0, np.nan, 0.0, -400.0, -800.0, np.nan], dtype=np.float32)
    mate = np.array([0, 3, 0, 0, 0, -4], dtype=np.int16)
    keep = compute_policy_keep_mask(cp, mate, min_policy_cp=-600.0)
    assert keep.tolist() == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]


def test_fast_packed_legal_mask_matches_reference_mask_from_tokens():
    fens = [
        chess.STARTING_FEN,
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1",
    ]
    toks = np.stack([encode_board(chess.Board(f)) for f in fens], axis=0)
    packed = np.stack([fast_packed_legal_mask(t) for t in toks], axis=0)
    got = unpack_legal_masks(packed)
    for i, f in enumerate(fens):
        expected = mask_from_tokens(toks[i])
        assert np.array_equal(got[i], expected), f


def test_eval_val_with_ema_restores_raw_weights_and_reports_ema_metrics():
    cfg = Config(width=32, layers=1, heads=2)
    model = PolicyValue(cfg)
    ema_state = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
    orig_weight = model.policy.weight.detach().clone()

    tok = encode_board(chess.Board())[None, :]
    msk = unpack_legal_masks(fast_packed_legal_mask(tok[0])[None, :])
    lbl = np.array([int(np.flatnonzero(msk[0])[0])], dtype=np.int16)
    val = np.array([0.5], dtype=np.float32)
    vld = np.array([1.0], dtype=np.float32)

    out = eval_val_with_ema(model, ema_state, (tok, lbl, val, vld, msk), device="cpu", batch_size=4)
    assert "val_policy" in out and "ema_val_policy" in out and "ema_val_top1" in out
    assert torch.equal(model.policy.weight.detach(), orig_weight)


def test_distill_gating_on_forced_mates_and_teacher_blindspots():
    is_mate = torch.tensor([True, False, False, False])
    vt = torch.tensor([1.0, 0.75, 0.75, 0.50])
    vd = torch.tensor([1.0, 1.0, 1.0, 1.0])
    t_gt_prob = torch.tensor([0.80, 0.005, 0.25, 0.005])
    alphas = compute_distill_alphas(0.20, is_mate, vt, vd, t_gt_prob, gate_teacher=True, teacher_min_gt_prob=0.02)
    assert alphas[0].item() == pytest.approx(0.0)   # Forced mate -> 100% exact ground truth
    assert alphas[1].item() == pytest.approx(0.05)  # Winning position + teacher <2% on GT move -> 4x downweight
    assert alphas[2].item() == pytest.approx(0.20)  # Teacher agrees -> full alpha
    assert alphas[3].item() == pytest.approx(0.20)  # Equal position -> full alpha


def test_gpu_unpack_and_ema_and_shard_cursor_resume(tmp_path):
    # 1. Packed mask bit-unpacking parity
    toks = np.stack([encode_board(chess.Board()) for _ in range(4)], axis=0)
    packed = np.stack([fast_packed_legal_mask(t) for t in toks], axis=0)
    shifts = torch.arange(8, dtype=torch.uint8)
    unpacked_t = unpack_legal_masks_gpu(torch.from_numpy(packed), shifts).numpy()
    assert np.array_equal(unpacked_t, unpack_legal_masks(packed))

    # 2. Batched update_cpu_ema matches exact lerp
    model = PolicyValue(Config(width=32, layers=1, heads=2))
    ema_state = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
    update_cpu_ema(ema_state, model, decay=0.75)
    for k, v in model.state_dict().items():
        assert torch.allclose(ema_state[k], 0.25 * v.detach().float())

    # 3. Shard cursor resume traverses remaining unseen shard groups without replacement
    tok_row = encode_board(chess.Board())
    for s_idx in range(8):
        # Tag each shard with a distinct valid label id in [0..7]
        np.savez(
            tmp_path / f"shard-{s_idx:04d}.npz",
            tokens=np.repeat(tok_row[None, :], 4, axis=0),
            labels=np.full(4, s_idx, dtype=np.uint16),
            cp=np.zeros(4, dtype=np.float32),
            mate=np.zeros(4, dtype=np.int16),
            split=np.zeros(4, dtype=np.uint8),
        )
    it1 = _raw_batch_iterator(tmp_path, micro_batch=16, seed=123, start_epoch=0, start_shard_cursor=0)
    ep1, n_sh1, cur1, _, lbl1, *_ = next(it1)
    assert ep1 == 0 and n_sh1 == 8 and cur1 == 4
    seen_first_half = set(lbl1.tolist())
    assert len(seen_first_half) == 4

    # Resume from saved shard_cursor=4: must yield the exact remaining 4 shards with zero overlap!
    it2 = _raw_batch_iterator(tmp_path, micro_batch=16, seed=123, start_epoch=0, start_shard_cursor=cur1)
    ep2, _, cur2, _, lbl2, *_ = next(it2)
    seen_second_half = set(lbl2.tolist())
    assert len(seen_second_half) == 4
    assert seen_first_half.isdisjoint(seen_second_half)
    assert seen_first_half | seen_second_half == set(range(8))
    assert ep2 == 1 and cur2 == 0

