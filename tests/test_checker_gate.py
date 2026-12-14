import numpy as np

from src.checker import (
    Thresholds, embedding_collapsed, fit_optical_consistency, fit_sar_limits,
    group_columns, optical_degradation, optical_inconsistent, participation_ratio,
    sar_valid, select_vmax,
)
from src.gate import (
    DEFER, PREDICT, REPAIR, R_BOTH_FAIL, R_EMBED_COLLAPSE, R_SAR_ONLY, R_WIDE,
    apply_embed_collapse_check, initial_action,
)
from src.injection import inject
from src.system import run_system
from tests.helpers import GROUPS, DummyModel, dummy_embed_fn, make_X


def thr(v_max=1.0, **kw):
    return Thresholds(v_max=v_max, sar_lo=[-5, -5], sar_hi=[5, 5], tolerance=0.2, **kw)


def test_checker_flags_missing_optical_and_invalid_sar():
    X = np.zeros((4, 6))
    X[1, 2] = np.nan            # optical missing
    X[2, 0] = 99.0              # SAR out of limits
    X[3, 1] = np.nan            # SAR missing
    cols = group_columns(GROUPS)
    assert optical_degradation(X, cols["optical"]).tolist() == [0, 1, 0, 0]
    assert sar_valid(X, cols["sar"], thr()).tolist() == [True, True, False, False]


def test_gate_table_and_fail_closed_default():
    d = np.array([0, 1, 1, 0])
    sar_ok = np.array([True, True, False, False])
    act, reason = initial_action(d, sar_ok)
    assert act.tolist() == [PREDICT, REPAIR, DEFER, DEFER]
    assert reason[2] == R_BOTH_FAIL            # both fail -> defer
    assert reason[3] == R_SAR_ONLY             # SAR fails, optical ok: unenumerated -> defer (fail closed)


def test_wide_interval_is_withheld_and_repair_masks_optical():
    X = make_X()
    X[:50, 2:4] = np.nan                        # first 50 rows: optical missing
    model = DummyModel()
    mean, std = np.zeros(6), np.ones(6)
    res = run_system(X, model, mean, std, GROUPS, thr(v_max=1.0))
    assert (res["action"][:50] == REPAIR).all() and (res["action"][50:] == PREDICT).all()
    Z, mask = model.calls[0]
    assert (mask[:50, 1] == 0).all() and (mask[50:, 1] == 1).all()   # optical group masked only when repaired
    res2 = run_system(X, DummyModel(), mean, std, GROUPS, thr(v_max=0.01))   # interval width ~0.2 > 0.01
    assert (res2["action"] == DEFER).all() and (res2["reason"] == R_WIDE).all()


def test_estimates_never_negative_and_lower_bound_clipped():
    X = make_X()
    res = run_system(X, lambda Z, m: (np.full(len(Z), 0.01), np.full(len(Z), 1.0)), np.zeros(6), np.ones(6),
                     GROUPS, thr(v_max=10.0))
    ok = res["action"] != DEFER
    assert (res["lower"][ok] >= 0).all() and (res["estimate"][ok] >= 0).all()


def test_injection_is_deterministic_and_typed():
    X = make_X()
    a, fa = inject(X, GROUPS, {"cloud": 0.5, "sar_fault": 0.2, "silent_optical": 0.3}, 7, np.zeros(6))
    b, fb = inject(X, GROUPS, {"cloud": 0.5, "sar_fault": 0.2, "silent_optical": 0.3}, 7, np.zeros(6))
    assert np.array_equal(a, b, equal_nan=True) and all(np.array_equal(fa[k], fb[k]) for k in fa)
    cols = group_columns(GROUPS)
    assert np.isnan(a[np.ix_(fa["cloud"], cols["optical"])]).all()
    assert not (fa["silent_optical"] & fa["cloud"]).any()


def test_silent_corruption_bypasses_missing_and_sar_checks():
    """silent_optical keeps values finite and in-range; missing/SAR checks alone do not flag it."""
    X = make_X()
    Xi, flags = inject(X, GROUPS, {"silent_optical": 0.5}, 3, np.zeros(6))
    cols = group_columns(GROUPS)
    t = Thresholds(v_max=1.0, sar_lo=[-50, -50], sar_hi=[50, 50])
    assert optical_degradation(Xi, cols["optical"]).sum() == 0 and sar_valid(Xi, cols["sar"], t).all()
    assert flags["silent_optical"].any()


def test_fit_limits_and_select_vmax():
    X = make_X(1000)
    lo, hi = fit_sar_limits(X, [0, 1])
    assert len(lo) == 2 and all(l < h for l, h in zip(lo, hi))
    rng = np.random.default_rng(0)
    width = rng.uniform(0.1, 2.0, 500)
    err = np.where(width > 1.5, 1.0, 0.0)       # wide intervals are the wrong ones
    v, q = select_vmax(width, err, 0.2)
    assert 1.2 <= v <= 1.6
    # Higher defer_weight penalises unnecessary deferral more -> v_max non-decreasing
    v_lo, _ = select_vmax(width, err, 0.2, defer_weight=0.1)
    v_hi, _ = select_vmax(width, err, 0.2, defer_weight=2.0)
    assert v_lo <= v_hi


def test_fit_scaler_leaves_constant_columns_at_unit_scale():
    from src.pipeline import fit_scaler
    Xtr = np.zeros((50, 3), dtype=np.float32)
    Xtr[:, 0] = np.linspace(-1, 1, 50)
    Xtr[:, 1] = 2.0        # constant column (e.g., unseen snowclass one-hot)
    Xtr[:, 2] = 0.0        # all-zero column
    mean, std = fit_scaler(Xtr)
    assert std[0] > 0.1
    assert std[1] == 1.0 and std[2] == 1.0
    # Unseen test indicator 1.0 stays O(1), never explodes to 1e6
    z_unseen = (np.array([0.0, 3.0, 1.0], dtype=np.float32) - mean) / std
    assert np.allclose(z_unseen[1:], [1.0, 1.0])


def test_optical_consistency_flags_inconsistent_and_passes_consistent():
    """Fit on clean train; optical much lower than predicted is flagged; a consistent row is not."""
    X = make_X(400, seed=1)
    Xtr, Xva = X[:300], X[300:]
    fields = fit_optical_consistency(Xtr, Xva, GROUPS, fpr_target=0.01)
    assert np.isfinite(fields["opt_consist_resid_max"])
    assert fields["opt_consist_score"] == "standardized_one_sided_l2"
    t = thr(**fields)
    # Consistent held-out rows: most should pass (FPR ~1% on val by construction)
    clean = make_X(50, seed=99)
    assert optical_inconsistent(clean, t).mean() < 0.15
    # Synthetic inconsistent: optical driven far BELOW the linear prediction (one-sided score)
    bad = clean.copy()
    bad[:, 2:4] = -10.0
    assert optical_inconsistent(bad, t).all()
    # Optical driven ABOVE prediction should NOT trip the one-sided "too low" check
    high = clean.copy()
    high[:, 2:4] = 10.0
    assert not optical_inconsistent(high, t).any()
    # Gate: inconsistent + SAR ok -> REPAIR
    mean, std = np.zeros(6), np.ones(6)
    res = run_system(bad[:5], DummyModel(), mean, std, GROUPS, t)
    assert (res["optical_inconsistent"][:5]).all()
    assert (res["action"][:5] == REPAIR).all()
    assert (res["d"][:5] == 1).all()


def test_collapsed_embedding_blocks_repair():
    X = make_X(40)
    X[:20, 2:4] = np.nan
    mean, std = np.zeros(6), np.ones(6)
    healthy = np.linspace(-1, 1, 8)
    t = thr(v_max=10.0, embed_min_dim_std=0.1, embed_min_eff_rank=1.5)
    # Healthy embeddings -> repair proceeds
    res_ok = run_system(X, DummyModel(), mean, std, GROUPS, t, embed_fn=dummy_embed_fn(healthy))
    assert (res_ok["action"][:20] == REPAIR).all()
    # Collapsed embeddings -> repair blocked -> DEFER
    res_bad = run_system(X, DummyModel(), mean, std, GROUPS, t,
                         embed_fn=dummy_embed_fn(healthy, collapsed_rows={"all"}))
    assert (res_bad["action"][:20] == DEFER).all()
    assert (res_bad["reason"][:20] == R_EMBED_COLLAPSE).all()
    assert res_bad["checker"]["embed_collapse_blocked"] == 20
    # Unit: apply_embed_collapse_check itself
    act = np.array([REPAIR, REPAIR, PREDICT], dtype=np.uint8)
    reason = np.zeros(3, dtype=np.uint8)
    act2, reason2 = apply_embed_collapse_check(act, reason, np.array([True, False, False]))
    assert act2.tolist() == [DEFER, REPAIR, PREDICT] and reason2[0] == R_EMBED_COLLAPSE
    assert embedding_collapsed(np.zeros((3, 8)), t).all()
    assert not embedding_collapsed(np.tile(healthy, (3, 1)), t).any()
    # Equal-energy dims -> PR = n_dims; a one-hot spike -> PR = 1
    assert participation_ratio(np.ones((2, 4))).tolist() == [4.0, 4.0]
    assert participation_ratio(np.array([[1.0, 0, 0, 0]])).tolist() == [1.0]


def test_oracle_checker_non_deployable_baseline():
    """Oracle checker reads injected-failure flags directly and keeps the same v_max gate."""
    from src.checker import oracle_checker_flags
    from src.system import run_system_oracle

    X = make_X(12, seed=7)
    flags = {
        "cloud": np.array([True, True] + [False] * 10),
        "silent_optical": np.array([False, False, True, True] + [False] * 8),
        "sar_fault": np.array([False] * 4 + [True, True] + [False] * 6),
    }
    d_miss, inc, d, sar_ok = oracle_checker_flags(12, flags)
    assert d_miss[:2].all() and not d_miss[2:].any()
    assert inc[2:4].all() and not inc[4:].any()
    assert d[:4].all() and not d[4:].any()
    assert (~sar_ok[4:6]).all() and sar_ok[6:].all()

    mean, std = np.zeros(6), np.ones(6)
    res = run_system_oracle(X, flags, DummyModel(), mean, std, GROUPS, thr(v_max=0.5))
    assert res["checker_mode"] == "ORACLE_NON_DEPLOYABLE"
    assert (res["action"][:4] == REPAIR).all()
    assert (res["action"][4:6] == DEFER).all()
    assert (res["action"][6:] == PREDICT).all()

    # Tight v_max still defers everything even under the oracle
    res_tight = run_system_oracle(X, flags, DummyModel(), mean, std, GROUPS, thr(v_max=0.05))
    assert (res_tight["action"] == DEFER).all()
