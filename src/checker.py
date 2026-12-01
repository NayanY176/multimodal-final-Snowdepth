"""Deterministic checker: evaluates the verification obligations on raw (unstandardised) queries.

A query is one station on one date. The checker never looks at labels and never calls a model.
Optical degradation d = 1 when any optical input is missing / non-finite (e.g. cloud-masked), else 0.
SAR is valid when every SAR input is finite and inside limits fitted on training data.
"""
from dataclasses import asdict, dataclass

import numpy as np

OBLIGATIONS = {
    "O1": "optical group available, or the claim is marked as repaired",
    "O2": "confidence-interval width <= v_max",
    "O3": "SAR inputs valid (finite and within limits)",
    "O4": "provenance complete",
    "O5": "estimate and interval lower bound clipped at 0",
}


@dataclass
class Thresholds:
    v_max: float
    sar_lo: list
    sar_hi: list
    tolerance: float = 0.2          # |error| above this makes an issued claim a false admission

    def to_dict(self):
        out = asdict(self)
        return {k: ([float(x) for x in v] if isinstance(v, list) else float(v)) for k, v in out.items()}


def group_columns(groups):
    cols, i = {}, 0
    for g, c in groups.items():
        cols[g] = list(range(i, i + len(c)))
        i += len(c)
    return cols


def optical_degradation(X, opt_cols):
    """d = 1 if the optical group is missing (any non-finite input), else 0."""
    return (~np.isfinite(X[:, opt_cols]).all(axis=1)).astype(np.uint8)


def sar_valid(X, sar_cols, thr):
    S = X[:, sar_cols]
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(S) & (S >= np.asarray(thr.sar_lo)) & (S <= np.asarray(thr.sar_hi))
    return ok.all(axis=1)


def fit_sar_limits(Xtr, sar_cols, lo_q=0.1, hi_q=99.9):
    S = Xtr[:, sar_cols]
    return np.percentile(S, lo_q, axis=0).tolist(), np.percentile(S, hi_q, axis=0).tolist()


def select_vmax(width, err, tol, quantiles=None):
    """Pick v_max on a validation set (clean predictions): minimise
    #(issued and wrong) + 0.5 * #(deferred but would have been within tolerance)."""
    qs = np.linspace(0.5, 1.0, 11) if quantiles is None else quantiles
    best = None
    for q in qs:
        v = float(np.quantile(width, q))
        issued = width <= v
        cost = (issued & (np.abs(err) > tol)).sum() + 0.5 * ((~issued) & (np.abs(err) <= tol)).sum()
        if best is None or cost < best[0] - 1e-12:
            best = (float(cost), v, float(q))
    return best[1], best[2]
