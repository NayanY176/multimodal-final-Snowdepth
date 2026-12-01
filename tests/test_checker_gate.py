import numpy as np

from src.checker import Thresholds, fit_sar_limits, group_columns, optical_degradation, sar_valid, select_vmax
from src.gate import DEFER, PREDICT, REPAIR, R_BOTH_FAIL, R_SAR_ONLY, R_WIDE, initial_action
from src.injection import inject
from src.system import run_system
from tests.helpers import GROUPS, DummyModel, make_X


def thr(v_max=1.0):
    return Thresholds(v_max=v_max, sar_lo=[-5, -5], sar_hi=[5, 5], tolerance=0.2)


def test_checker_flags_missing_optical_and_invalid_sar():
    X = np.zeros((4, 5))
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
    mean, std = np.zeros(5), np.ones(5)
    res = run_system(X, model, mean, std, GROUPS, thr(v_max=1.0))
    assert (res["action"][:50] == REPAIR).all() and (res["action"][50:] == PREDICT).all()
    Z, mask = model.calls[0]
    assert (mask[:50, 1] == 0).all() and (mask[50:, 1] == 1).all()   # optical group masked only when repaired
    res2 = run_system(X, DummyModel(), mean, std, GROUPS, thr(v_max=0.01))   # interval width ~0.2 > 0.01
    assert (res2["action"] == DEFER).all() and (res2["reason"] == R_WIDE).all()


def test_estimates_never_negative_and_lower_bound_clipped():
    X = make_X()
    res = run_system(X, lambda Z, m: (np.full(len(Z), 0.01), np.full(len(Z), 1.0)), np.zeros(5), np.ones(5),
                     GROUPS, thr(v_max=10.0))
    ok = res["action"] != DEFER
    assert (res["lower"][ok] >= 0).all() and (res["estimate"][ok] >= 0).all()


def test_injection_is_deterministic_and_typed():
    X = make_X()
    a, fa = inject(X, GROUPS, {"cloud": 0.5, "sar_fault": 0.2, "silent_optical": 0.3}, 7, np.zeros(5))
    b, fb = inject(X, GROUPS, {"cloud": 0.5, "sar_fault": 0.2, "silent_optical": 0.3}, 7, np.zeros(5))
    assert np.array_equal(a, b, equal_nan=True) and all(np.array_equal(fa[k], fb[k]) for k in fa)
    cols = group_columns(GROUPS)
    assert np.isnan(a[np.ix_(fa["cloud"], cols["optical"])]).all()
    assert not (fa["silent_optical"] & fa["cloud"]).any()


def test_silent_corruption_is_not_detected_by_checker():
    X = make_X()
    Xi, flags = inject(X, GROUPS, {"silent_optical": 0.5}, 3, np.zeros(5))
    cols = group_columns(GROUPS)
    t = Thresholds(v_max=1.0, sar_lo=[-50, -50], sar_hi=[50, 50])
    assert optical_degradation(Xi, cols["optical"]).sum() == 0 and sar_valid(Xi, cols["sar"], t).all()


def test_fit_limits_and_select_vmax():
    X = make_X(1000)
    lo, hi = fit_sar_limits(X, [0, 1])
    assert len(lo) == 2 and all(l < h for l, h in zip(lo, hi))
    rng = np.random.default_rng(0)
    width = rng.uniform(0.1, 2.0, 500)
    err = np.where(width > 1.5, 1.0, 0.0)       # wide intervals are the wrong ones
    v, q = select_vmax(width, err, 0.2)
    assert 1.2 <= v <= 1.6
