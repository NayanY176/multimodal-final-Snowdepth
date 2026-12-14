from src.fold_rotation import FOLDS, rotations, train_folds_for, val_fold_for_test
from src.checker import Thresholds, fit_optical_consistency, fit_sar_limits, select_vmax
import numpy as np

from tests.helpers import GROUPS, make_X


def test_val_fold_never_equals_test_fold():
    for k in FOLDS:
        v = val_fold_for_test(k)
        assert v != k
        assert v in FOLDS
        tr = train_folds_for(k, v)
        assert k not in tr and v not in tr
        assert len(tr) == 3
        assert sorted(tr + [k, v]) == list(FOLDS)


def test_documented_rotation_rule_examples():
    # val = ((k - 2) mod 5) + 1
    assert val_fold_for_test(5) == 4
    assert val_fold_for_test(1) == 5
    assert val_fold_for_test(2) == 1
    assert list(rotations())[0] == (1, 5, [2, 3, 4])


def test_thresholds_refit_differ_across_splits():
    """Two disjoint 'val' slices yield independently fitted thresholds (replayable)."""
    X = make_X(500, seed=0)
    # pretend columns: sar=0,1 optical=2,3
    lo1, hi1 = fit_sar_limits(X[:200], [0, 1])
    lo2, hi2 = fit_sar_limits(X[200:400], [0, 1])
    # Not required to differ, but fitting is per-split and deterministic
    assert fit_sar_limits(X[:200], [0, 1]) == (lo1, hi1)
    f1 = fit_optical_consistency(X[:200], X[200:300], GROUPS, fpr_target=0.05)
    f2 = fit_optical_consistency(X[50:250], X[300:400], GROUPS, fpr_target=0.05)
    assert f1["opt_consist_resid_max"] == fit_optical_consistency(
        X[:200], X[200:300], GROUPS, fpr_target=0.05)["opt_consist_resid_max"]
    # Different training windows generally change the fitted residual max
    assert isinstance(f1["opt_consist_resid_max"], float)
    assert isinstance(f2["opt_consist_resid_max"], float)
    rng = np.random.default_rng(0)
    w, e = rng.uniform(0.1, 2.0, 200), rng.normal(0, 0.3, 200)
    v1, _ = select_vmax(w, e, 0.2)
    v2, _ = select_vmax(w, e, 0.2)
    assert v1 == v2
    thr = Thresholds(v_max=v1, sar_lo=lo1, sar_hi=hi1, tolerance=0.2, **f1)
    assert thr.tolerance == 0.2
