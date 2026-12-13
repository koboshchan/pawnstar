import chess
import numpy as np
import pytest

from training.play import legal_ids
from training.rl.search import Node, prune_policy, search
from training.rl.puct32_rl import (
    blend_tactical_target,
    dual_gate_decision,
    move_to_canonical_id,
    soft_sf_policy,
)


def _uniform(boards):
    return [
        (legal_ids(b), np.ones(b.legal_moves.count()) / b.legal_moves.count(), 0.5)
        for b in boards
    ]


def test_prune_policy_strips_bad_exploration_visits_and_keeps_good_alternatives():
    b = chess.Board()
    legal = legal_ids(b)
    root = Node(visits=200, total=110.0)
    root.children = {m: Node(prior=0.02) for m, _ in legal}

    # Best move: 120 visits, strong Q = 0.65 (child.total in opponent perspective = 0.35 * 120)
    m_best = legal[0][0]
    root.children[m_best] = Node(prior=0.35, visits=120, total=120 * 0.35)

    # Strong alternative: 55 visits, close Q = 0.63
    m_good = legal[1][0]
    root.children[m_good] = Node(prior=0.25, visits=55, total=55 * 0.37)

    # Bad move probed twice due to high prior / noise: 2 visits, awful Q = 0.15
    m_bad = legal[2][0]
    root.children[m_bad] = Node(prior=0.30, visits=2, total=2 * 0.85)

    pi_pruned = prune_policy(root, legal, c_puct=1.5, fpu_reduction=0.10)
    assert pi_pruned.sum() == pytest.approx(1.0)
    assert pi_pruned[0] > pi_pruned[1] > 0.10  # Both strong moves keep soft mass
    assert pi_pruned[2] == pytest.approx(0.0)  # Bad noisy probe is pruned to 0


def test_search_with_prune_targets_returns_valid_distribution():
    b = chess.Board()
    (legal, pi, root_q), = search([b], _uniform, simulations=24, noise=0.0, return_q=True, prune_targets=True)
    assert len(legal) == 20
    assert pi.sum() == pytest.approx(1.0)
    assert np.all(pi >= 0.0)
    assert 0.0 <= root_q <= 1.0


def test_virtual_loss_batched_search_finds_mate_and_preserves_board():
    b = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
    before = b.fen()
    (legal, pi, root_q), = search([b], _uniform, simulations=64, noise=0.0, return_q=True, leaf_batch=4)
    assert b.fen() == before
    assert pi.sum() == pytest.approx(1.0)
    b2 = b.copy()
    b2.push(legal[int(pi.argmax())][0])
    assert b2.is_checkmate()
    assert root_q > 0.7


def test_soft_sf_policy_stays_soft_on_equal_moves():
    b = chess.Board()
    lids = [mid for _, mid in legal_ids(b)]
    m1 = chess.Move.from_uci("e2e4")
    m2 = chess.Move.from_uci("d2d4")
    m3 = chess.Move.from_uci("g1f3")
    infos = [
        {"pv": [m1], "score": chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE)},
        {"pv": [m2], "score": chess.engine.PovScore(chess.engine.Cp(20), chess.WHITE)},
        {"pv": [m3], "score": chess.engine.PovScore(chess.engine.Cp(-400), chess.WHITE)},
    ]
    sf_pi, sf_wp, best_cp, move_cps = soft_sf_policy(lids, infos, b, temp_cp=75.0, max_drop_cp=300.0)
    assert sf_pi is not None
    assert sf_pi.sum() == pytest.approx(1.0)
    i1 = lids.index(move_to_canonical_id(b, m1))
    i2 = lids.index(move_to_canonical_id(b, m2))
    i3 = lids.index(move_to_canonical_id(b, m3))
    assert sf_pi[i1] > 0.45 and sf_pi[i2] > 0.45  # Equal moves share mass (NOT 1-hot!)
    assert sf_pi[i3] == pytest.approx(0.0)        # Blunder >300cp dropped
    assert best_cp == pytest.approx(25.0)
    assert 0.5 < sf_wp < 0.7


def test_blend_tactical_target_repairs_blindspot_without_one_hot_collapse():
    lids = [10, 20, 30]
    pi_puct = np.array([0.7, 0.2, 0.1], dtype=np.float32)
    sf_pi = np.array([0.0, 0.6, 0.4], dtype=np.float32)
    move_cps = {20: 250.0, 30: 220.0, 10: -100.0}

    # Blind spot: teacher top move loses 350 cp and value error is 0.40
    pi_fin, v_fin, w, cat = blend_tactical_target(
        lids, pi_puct, v_hybrid=0.45, root_q=0.45,
        sf_pi=sf_pi, sf_wp=0.90, best_cp=250.0, move_cps=move_cps, rep_draw=False,
    )
    assert cat == 1
    assert w == pytest.approx(2.5)
    assert pi_fin.sum() == pytest.approx(1.0)
    assert int(pi_fin.argmax()) == 1      # Repaired to Stockfish's best move
    assert pi_fin[2] > 0.25               # Still soft on the 2nd good move!
    assert v_fin > 0.75                   # Value pulled toward Stockfish truth

    # Clean agreement: teacher matches SF best move and value agrees
    pi_ok, v_ok, w_ok, cat_ok = blend_tactical_target(
        lids, np.array([0.05, 0.65, 0.30], dtype=np.float32),
        v_hybrid=0.82, root_q=0.84, sf_pi=sf_pi, sf_wp=0.88,
        best_cp=250.0, move_cps=move_cps, rep_draw=False,
    )
    assert cat_ok == 0
    assert w_ok == pytest.approx(1.0)
    assert np.allclose(pi_ok, [0.05, 0.65, 0.30])


def test_dual_gate_decision_blocks_single_mode_regression():
    # Improves both H2H and holds SF -> promote
    d_both = dual_gate_decision(0.50, 0.52, h2h_32=0.54, best_sf0=0.60, cand_sf0=0.61, h2h_0=0.52)
    assert d_both["promoted"] is True
    assert d_both["joint_gain"] > 0.020

    # Noisy SF32 spike (+11%) CANNOT override an H2H32 loss (40.4%) -> REJECT!
    d_sf_mask = dual_gate_decision(0.43, 0.54, h2h_32=0.404, best_sf0=0.48, cand_sf0=0.52, h2h_0=0.53)
    assert d_sf_mask["promoted"] is False

    # Strong PUCT32 H2H (+5%) but 0-search H2H regressed (48%) -> REJECT!
    d_hurt_0 = dual_gate_decision(0.50, 0.52, h2h_32=0.55, best_sf0=0.60, cand_sf0=0.59, h2h_0=0.48)
    assert d_hurt_0["promoted"] is False

    # Both H2H improved, but external SF32 collapsed (-6%) -> REJECT (anti-drift guard)!
    d_drift = dual_gate_decision(0.50, 0.44, h2h_32=0.55, best_sf0=0.60, cand_sf0=0.61, h2h_0=0.53)
    assert d_drift["promoted"] is False

    # KL exceeds ceiling (0.070 > 0.055) -> REJECT (blocks long-run KL drift)!
    d_kl = dual_gate_decision(0.50, 0.53, h2h_32=0.56, best_sf0=0.60, cand_sf0=0.62, h2h_0=0.53, kl=0.070, max_kl=0.055)
    assert d_kl["promoted"] is False
    assert d_kl["kl_ok"] is False
