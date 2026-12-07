import numpy as np

from src.calibration import (
    calibration_bundle, ece_95, gaussian_nll_np, interval_ece, mean_ci, ogr, paired_diff_ci,
)


def test_ogr_and_nll_ece_on_synthetic():
    rng = np.random.default_rng(0)
    y = rng.normal(1.0, 0.5, 1000)
    # Well-calibrated: mu=y noise, sd matches
    mu = y + rng.normal(0, 0.2, 1000)
    sd = np.full(1000, 0.2)
    nll = gaussian_nll_np(mu, sd, y)
    ece, cov = ece_95(mu, sd, y)
    assert np.isfinite(nll)
    # Mis-specified wide sd should raise NLL
    assert gaussian_nll_np(mu, np.full_like(sd, 2.0), y) > nll
    assert 0.9 < cov < 0.98
    assert ece < 0.05
    assert interval_ece(mu, sd, y) < 0.05
    bundle = calibration_bundle(mu, sd, y)
    assert set(bundle) >= {"nll", "ece_95", "ci95_coverage", "interval_ece"}
    # OGR: test worse than train => > 1
    assert ogr(0.5, 0.25) == 2.0
    assert ogr(0.2, 0.2) == 1.0


def test_mean_and_paired_ci():
    xs = [0.1, 0.2, 0.15, 0.12, 0.18]
    m = mean_ci(xs)
    assert m["n"] == 5 and m["ci95_low"] < m["mean"] < m["ci95_high"]
    a = [0.4, 0.5, 0.45, 0.42, 0.48]
    b = [0.5, 0.6, 0.55, 0.52, 0.58]   # a consistently lower
    d = paired_diff_ci(a, b)
    assert d["mean"] < 0 and d["excludes_zero"] and d["direction"] == "a_lower"
