"""Calibration and generalization diagnostics: Gaussian NLL, interval ECE, OGR, CIs.

Definitions (fixed, documented — not tuned on the test fold):
  NLL          : mean Gaussian negative log-likelihood of y under N(mu, sigma^2)
  ECE_95       : |empirical 95% PI coverage - 0.95|  (A2: calibrated intervals feed v_max)
  interval_ECE : mean absolute gap between nominal and empirical coverage over a grid of z-levels
  OGR          : RMSE_test / max(RMSE_train, eps) at the same optical-loss rate
                 (Wang-style overfitting-to-generalization diagnostic for regression;
                  >1 means test error exceeds train error under matched dropout)
"""
from __future__ import annotations

import numpy as np

Z95 = 1.96
EPS = 1e-8


def gaussian_nll_np(mu, sd, y):
    """Mean NLL of y under Independent Normal(mu, sd^2)."""
    sd = np.maximum(np.asarray(sd, dtype=np.float64), EPS)
    mu = np.asarray(mu, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(0.5 * np.mean(np.log(2 * np.pi) + 2 * np.log(sd) + ((y - mu) / sd) ** 2))


def ece_95(mu, sd, y):
    """Absolute gap between empirical 95% PI coverage and the nominal 0.95."""
    cov = float(np.mean(np.abs(y - mu) <= Z95 * sd))
    return float(abs(cov - 0.95)), cov


# Two-sided Normal z for nominal PI coverage c = 2*Phi(z)-1
_Z_FOR_COVERAGE = {
    0.50: 0.67448975,
    0.60: 0.84162123,
    0.70: 1.03643339,
    0.80: 1.28155157,
    0.90: 1.64485363,
    0.95: 1.95996398,
}


def interval_ece(mu, sd, y, levels=None):
    """Average |empirical_coverage(z) - nominal| over a z-grid (default ~50..95%)."""
    if levels is None:
        levels = list(_Z_FOR_COVERAGE)
    gaps = []
    for c in levels:
        z = _Z_FOR_COVERAGE.get(c)
        if z is None:
            continue
        emp = float(np.mean(np.abs(y - mu) <= z * sd))
        gaps.append(abs(emp - c))
    return float(np.mean(gaps)) if gaps else 0.0


def ogr(rmse_test, rmse_train):
    """Overfitting-to-generalization ratio: test RMSE / train RMSE (matched dropout)."""
    return float(rmse_test / max(float(rmse_train), EPS))


def mean_ci(xs, alpha=0.05):
    """Mean and normal-approx 95% CI over a list of replicates (fold x seed). Also reports median."""
    a = np.asarray(xs, dtype=np.float64)
    a = a[np.isfinite(a)]
    n = len(a)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "ci95_low": None, "ci95_high": None, "std": None}
    m = float(a.mean())
    s = float(a.std(ddof=1)) if n > 1 else 0.0
    # z_{0.975} ≈ 1.96
    half = 1.96 * s / max(np.sqrt(n), EPS)
    return {"n": int(n), "mean": m, "median": float(np.median(a)),
            "ci95_low": m - half, "ci95_high": m + half, "std": s}

def paired_diff_ci(a, b, alpha=0.05):
    """Paired differences a-b with 95% CI. CI excludes 0 => significant at ~5% (normal approx)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = a - b
    d = d[np.isfinite(d)]
    out = mean_ci(d, alpha=alpha)
    out["excludes_zero"] = (
        out["ci95_low"] is not None and out["ci95_high"] is not None
        and not (out["ci95_low"] <= 0.0 <= out["ci95_high"])
    )
    out["direction"] = (
        None if out["mean"] is None else ("a_lower" if out["mean"] < 0 else "a_higher")
    )
    return out


def calibration_bundle(mu, sd, y):
    ece, cov = ece_95(mu, sd, y)
    return {
        "nll": gaussian_nll_np(mu, sd, y),
        "ece_95": ece,
        "ci95_coverage": cov,
        "interval_ece": interval_ece(mu, sd, y),
        "ci95_width": float(np.mean(2 * Z95 * sd)),
    }
