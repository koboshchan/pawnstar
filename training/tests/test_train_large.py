import numpy as np
from training.train_large import compute_policy_keep_mask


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
