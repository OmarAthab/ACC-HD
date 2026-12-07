"""Unit tests for the uncertainty layer. Run: python -m pytest tests  (or: python tests/test_core.py)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import conformal as cf
from models.calibration import expected_calibration_error


def _probs_from_scores(s_true, K=4):
    """Probabilities whose true-class score 1 - p equals s_true (label 0)."""
    P = np.zeros((len(s_true), K))
    P[:, 0] = 1.0 - s_true
    P[:, 1:] = (s_true / (K - 1))[:, None]
    return P, np.zeros(len(s_true), dtype=int)


def test_qhat_is_kth_order_statistic():
    s = np.linspace(0.01, 0.99, 100)
    P, y = _probs_from_scores(s)
    for a in (0.02, 0.05, 0.10, 0.30):
        k = int(np.ceil((100 + 1) * (1 - a)))
        assert np.isclose(cf.split_conformal_qhat(P, y, a), np.sort(s)[k - 1])


def test_qhat_infinite_when_k_exceeds_n():
    s = np.linspace(0.1, 0.9, 10)              # n = 10, alpha = 0.05 -> k = 11 > n
    P, y = _probs_from_scores(s)
    assert np.isinf(cf.split_conformal_qhat(P, y, 0.05))
    assert cf.prediction_sets(P, np.inf).all()


def test_qhat_ties():
    s = np.full(50, 0.3)
    P, y = _probs_from_scores(s)
    assert np.isclose(cf.split_conformal_qhat(P, y, 0.1), 0.3)


def test_prediction_set_rule():
    P = np.array([[0.7, 0.2, 0.1]])
    assert cf.prediction_sets(P, 0.75).tolist() == [[True, False, False]]
    assert cf.prediction_sets(P, 0.80).tolist() == [[True, True, False]]


def test_split_conformal_marginal_coverage_exchangeable():
    rng = np.random.default_rng(0)
    cov = []
    for _ in range(300):
        s = rng.uniform(size=501)
        P, y = _probs_from_scores(s[:500])
        q = cf.split_conformal_qhat(P, y, 0.1)
        cov.append(s[500] <= q)
    m = np.mean(cov)
    assert 0.85 <= m <= 0.96, m                  # E = 1 - alpha .. 1 - alpha + 1/(n+1)


def test_ece_zero_for_perfect_confident_predictions():
    P = np.eye(5)[np.arange(100) % 5]
    assert expected_calibration_error(P, np.arange(100) % 5) < 1e-9


def test_ece_detects_overconfidence():
    P = np.tile([0.9, 0.1], (100, 1)); y = np.r_[np.zeros(50), np.ones(50)].astype(int)
    assert abs(expected_calibration_error(P, y) - 0.4) < 1e-6


def test_aci_uses_labels_only_after_delay():
    from experiments import revision_analysis as RA
    rng = np.random.default_rng(1)
    n = 400
    P = rng.dirichlet(np.ones(5), size=n); y = rng.integers(0, 5, n); tau = np.arange(n)
    q0 = 0.5
    # delay longer than the stream: no label is ever revealed, so the threshold stays q0
    sets, _ = RA.online_class(P, y, tau, 0.1, q0, 0.05, 1000, delay=n + 10)
    assert np.array_equal(sets, (1.0 - P) <= q0)


# ------------------------------------------------------------------ handover replay
def _two_cell_track(n=60, cross=30, good=10.0, bad=-20.0):
    """One UE, two cells: cell 0 good then bad, cell 1 bad then good (SINR in dB)."""
    sinr = np.full((n, 2), bad)
    sinr[:cross, 0] = good
    sinr[cross:, 1] = good
    return sinr


def test_replay_timely_handover_no_failure():
    from metrics.ho_replay_detail import replay
    n, cross = 60, 30
    sinr = _two_cell_track(n, cross)
    serving = np.zeros(n, int)
    scores = np.zeros((n, 2)); scores[:, 0] = 1.0
    scores[cross - 3:, 0] = 0.0; scores[cross - 3:, 1] = 1.0       # predicts cell 1 shortly before the crossing
    agg, per, _ = replay(sinr, serving, np.zeros(n, int), scores, hyst=0.0, ttt=1)
    assert agg["ho_per_ue"] == 1 and agg["rlf_per_ue"] == 0 and agg["ping_pong_rate"] == 0


def test_replay_no_handover_gives_rlf():
    from metrics.ho_replay_detail import replay
    from config.config import CFG
    n, cross = 60, 30
    sinr = _two_cell_track(n, cross)
    scores = np.zeros((n, 2)); scores[:, 0] = 1.0                  # never leaves cell 0
    agg, _, _ = replay(sinr, np.zeros(n, int), np.zeros(n, int), scores, hyst=0.0, ttt=1)
    # the link drops below Q_out for longer than T310 -> one RLF and re-establishment; later commands
    # back to the dead cell 0 cannot execute (counted as HOF, none executed)
    assert agg["rlf_per_ue"] == 1 and agg["reestab_per_ue"] == 1 and agg["executed_per_ue"] == 0
    assert n - cross > CFG.hexec.t310_steps


def test_replay_blocks_direct_return_within_tcrit():
    """The replay does not trigger a return to the previous cell within Tcrit steps."""
    from metrics.ho_replay_detail import replay
    n = 60
    sinr = np.full((n, 2), 10.0)                                     # both cells servable
    scores = np.zeros((n, 2)); scores[:, 0] = 1.0
    scores[10:12, :] = [0.0, 1.0]                                    # brief switch to cell 1, then back
    agg, per, _ = replay(sinr, np.zeros(n, int), np.zeros(n, int), scores, hyst=0.0, ttt=1)
    assert per[0]["executed"] == 2 and per[0]["pp"] == 0             # the return happens only after Tcrit


def test_replay_counts_ping_pong_when_landing_on_previous_cell():
    """A CHO execution that lands on the previous cell within Tcrit is a ping-pong."""
    from metrics.ho_replay_detail import replay
    n = 60
    sinr = np.full((n, 3), 10.0); sinr[:, 2] = -30.0                 # cell 2 never servable
    scores = np.zeros((n, 3)); scores[:, 0] = 1.0
    scores[10:12] = [0.0, 1.0, 0.0]                                  # 0 -> 1
    scores[12:14] = [0.0, 0.0, 1.0]                                  # 1 -> 2 commanded, 2 not servable
    sets = np.zeros((n, 3), bool); sets[12:14] = [True, False, True] # prepared list {0, 2}
    agg, per, _ = replay(sinr, np.zeros(n, int), np.zeros(n, int), scores, cand_sets=sets, hyst=0.0, ttt=1)
    assert per[0]["pp"] >= 1 and agg["ping_pong_rate"] > 0



def test_replay_counts_returns_within_5_and_10_s():
    """Returns to the previous cell after T_crit are counted in the 5 s and 10 s windows (reporting only)."""
    from metrics.ho_replay_detail import replay
    n = 220
    sinr = np.full((n, 2), 10.0)                                     # both cells servable
    scores = np.zeros((n, 2)); scores[:, 0] = 1.0
    scores[10:25] = [0.0, 1.0]                                       # 0 -> 1, back after about 3 s
    scores[110:150] = [0.0, 1.0]                                     # > 10 s later: 0 -> 1, back after about 8 s
    agg, per, _ = replay(sinr, np.zeros(n, int), np.zeros(n, int), scores, hyst=0.0, ttt=1, step_seconds=0.2)
    c = per[0]
    assert c["executed"] == 4 and c["pp"] == 0
    assert c["ret5"] == 1 and c["ret10"] == 2
    assert agg["return5s_frac"] == 0.25 and agg["return10s_frac"] == 0.5

# ------------------------------------------------------------------ temperature guard
def test_temperature_guard_keeps_t1_when_calibrated_and_scales_overconfident():
    from models.calibration import fit_temperature_ece
    rng = np.random.default_rng(3)
    n, K = 4000, 5
    z = rng.normal(size=(n, K)) * 1.5
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = np.array([rng.choice(K, p=row) for row in p])                # labels drawn from p: calibrated
    half = n // 2
    assert fit_temperature_ece(z[:half], y[:half], z[half:], y[half:]) == 1.0 or \
        abs(fit_temperature_ece(z[:half], y[:half], z[half:], y[half:]) - 1.0) < 0.1
    zo = 3.0 * z                                                     # over-confident logits
    T = fit_temperature_ece(zo[:half], y[:half], zo[half:], y[half:])
    assert T > 2.0


# ------------------------------------------------------------------ B0 on measured RSRP
def test_a3_scores_use_absolute_rsrp():
    from baselines.a3_measured import a3_scores, topm_by_rsrp
    r = np.array([[-90.0, -85.0, -100.0], [-70.0, -75.0, -72.0]])
    assert a3_scores(r).argmax(1).tolist() == [1, 0]
    assert np.allclose(a3_scores(r + 7.0) - a3_scores(r), 7.0)       # a common offset keeps all dB margins
    assert topm_by_rsrp(r, 2).tolist() == [[True, True, False], [True, False, True]]


# ------------------------------------------------------------------ data splits
def test_splits_are_ue_disjoint():
    """UE ids are re-indexed inside each split, so disjointness is checked on the UE tracks
    themselves: the raw SINR trace of every UE must not appear in any other split."""
    from config.config import CFG
    from pathlib import Path
    root = os.environ.get("REV_DATA_ROOT")
    d = (Path(root) / "seed0" / "urban") if root else (Path(CFG.data_dir) / "urban")
    if not (d / "train.npz").exists():
        return                                                       # data not generated in this checkout
    fp = {}
    for sp in ("train", "val", "calib", "test"):
        z = np.load(d / f"{sp}.npz"); ue, sr = z["ue"], z["sinr_raw"]
        fp[sp] = {np.round(sr[np.argmax(ue == u)], 3).tobytes() for u in np.unique(ue)}
        assert len(fp[sp]) == len(np.unique(ue))                     # fingerprints identify UEs
    names = list(fp)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            assert not (fp[names[a]] & fp[names[b]]), (names[a], names[b])

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)


# ------------------------------------------------------------------ mobility (F-1)
def test_mobility_reflection_keeps_ues_off_the_edges():
    """Specular reflection: UEs must not accumulate along any area edge (the earlier
    rule pi - h at the y-walls trapped them there)."""
    from config.config import CFG
    from simulator.mobility import generate_ue_trajectory
    from simulator.scenarios import SCENARIOS
    area = CFG.network.area_size_m
    rng = np.random.default_rng(1)
    P = np.concatenate([generate_ue_trajectory(rng, SCENARIOS["urban"])[0] for _ in range(8)])
    assert P.min() >= 0 and P.max() <= area
    for d in (0, 1):
        near = np.mean((P[:, d] < 10) | (P[:, d] > area - 10))
        assert near < 0.08, (d, near)          # uniform spread: 20 m / 1200 m = 1.7 %


# ------------------------------------------------------------------ causal CHO landing (F-3)
def test_cho_landing_is_causal_and_ignores_the_label():
    from metrics.ho_replay_detail import replay
    n = 40
    sinr = np.full((n, 3), 10.0); sinr[:, 1] = 12.0; sinr[:, 2] = 20.0
    scores = np.zeros((n, 3)); scores[:, 0] = 1.0; scores[10:, 1] = 2.0      # commands cell 1
    sets = np.zeros((n, 3), bool); sets[10:] = [False, True, True]          # prepared {1, 2}
    y_lab = np.full(n, 1)                                                   # label says cell 1
    _, per, _ = replay(sinr, np.zeros(n, int), np.zeros(n, int), scores, cand_sets=sets,
                       y_true=y_lab, hyst=0.0, ttt=1)
    _, per2, _ = replay(sinr, np.zeros(n, int), np.zeros(n, int), scores, cand_sets=sets,
                        y_true=None, hyst=0.0, ttt=1)
    assert per[0] == per2[0]                                                # label has no effect
    # the landing rule itself: highest measured SINR among the prepared, servable cells
    from metrics.ho_execution import causal_landing
    assert causal_landing(sinr, np.arange(10, 15), [1, 2], -6.0) == 2
    s2 = sinr.copy(); s2[10, 2] = -30.0                                     # cell 2 not yet servable at t=10
    assert causal_landing(s2, np.arange(10, 15), [1, 2], -6.0) == 1         # executes at t=10 to cell 1


# ------------------------------------------------------------------ DDQN environment (F-14)
def test_ddqn_env_state_equals_dataset_features_and_depends_on_action():
    import json
    from simulator import dataset as ds
    from baselines.b2_dqn_env import TrajEnv
    rng = np.random.default_rng(0)
    T, K, W, stride, H = 80, 4, 20, 2, 10
    rsrp = rng.normal(-90, 8, size=(T, K)).astype(np.float32)
    sinr = rng.normal(5, 6, size=(T, K)).astype(np.float32)
    serving = rsrp.argmax(1)
    targets = np.r_[serving[H:], np.full(H, -1)]
    feats = ds.FEATURES; ds.FEATURES = "rawdb"
    try:
        out = ds._windows_from_ue(rsrp, sinr, serving, targets, W, stride)
    finally:
        ds.FEATURES = feats
    stats = {"rel_rsrp_db": [-10.0, 9.0], "sinr_db": [4.0, 6.5]}
    X = out["X"].copy()
    X[:, :, :K] = np.clip((X[:, :, :K] - stats["rel_rsrp_db"][0]) / stats["rel_rsrp_db"][1], -6, 6)
    X[:, :, K:2 * K] = np.clip((X[:, :, K:2 * K] - stats["sinr_db"][0]) / stats["sinr_db"][1], -6, 6)
    env = TrajEnv({"rsrp": rsrp[None], "sinr": sinr[None], "serving": serving[None]}, stats, W, stride, H)
    j = 3; t = int(out["t_now"][j])
    x = env.state(np.array([0]), np.array([t]), serving[t - W + 1:t + 1][None])
    assert np.allclose(x[0], X[j], atol=1e-5)
    other = (serving[t - W + 1:t + 1] + 1) % K                              # a different serving history
    x2 = env.state(np.array([0]), np.array([t]), other[None])
    assert not np.allclose(x2, x)                                           # the action changes the state
    r = env.reward(np.array([0, 0]), np.array([t, t]), np.array([rsrp[t].argmax(), rsrp[t].argmin()]),
                   np.array([rsrp[t].argmax(), rsrp[t].argmax()]), 1.0, 0.3)
    assert r[0] == 0.0 and r[1] < -0.3                                      # best cell, no HO: zero cost


# ------------------------------------------------------------------ (seed, UE) bootstrap
def test_cluster_bootstrap_with_different_ue_populations_per_seed():
    import experiments.revision_analysis as A
    per_a = [[{"hof": 1, "ho": 10}] * 5, [{"hof": 2, "ho": 10}] * 7]       # 5 and 7 UEs
    per_b = [[{"hof": 1, "ho": 10}] * 5, [{"hof": 2, "ho": 10}] * 7]
    diff, lo, hi, p = A.cluster_boot(per_a, per_b, B=200)
    assert diff == 0.0 and lo == 0.0 and hi == 0.0


def test_data_check_exact_labels_tolerant_features(tmp_path):
    import json
    from experiments.revision_build_data import fingerprint, verify_tolerant
    rng = np.random.default_rng(0)
    d = tmp_path / "seed0" / "urban"; d.mkdir(parents=True)
    X = rng.normal(size=(50, 4, 3)).astype(np.float32); y = rng.integers(0, 3, 50)
    np.savez(d / "val.npz", X=X, y=y)
    json.dump({"seed0/urban/val.npz": fingerprint(d / "val.npz")}, open(tmp_path / "fp.json", "w"))
    np.savez(d / "val.npz", X=X + np.float32(8e-6), y=y)
    assert verify_tolerant(tmp_path, "fp.json") == []                   # rounding-level difference
    y2 = y.copy(); y2[3] = (y2[3] + 1) % 3
    np.savez(d / "val.npz", X=X, y=y2)
    assert verify_tolerant(tmp_path, "fp.json") != []                   # any label change fails
