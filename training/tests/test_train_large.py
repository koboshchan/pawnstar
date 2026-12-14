import chess
import numpy as np
from training.legal import mask_from_tokens
from training.play import encode_board
from training.train_large import (
    compute_policy_keep_mask,
    fast_packed_legal_mask,
    unpack_legal_masks,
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

