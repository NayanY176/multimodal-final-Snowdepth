"""Seeded failure injection on raw (unstandardised) queries. Deterministic for a given seed.

cloud           : optical inputs become missing (NaN) for a fraction of queries (detectable via d_missing)
sar_fault       : SAR inputs set far outside limits for a fraction of queries (detectable)
silent_optical  : optical inputs replaced by plausible 'no snow ever' values (train-min of optical cols).
                  Missing/SAR checks alone do not see this; the optical-consistency residual check may.
                  The consistency detector is calibrated on CLEAN residuals, not on this injection.
"""
import numpy as np

from .checker import group_columns

SAR_FAULT_VALUE = 1.0e3


def inject(X, groups, spec, seed, train_min):
    X = X.copy()
    n = len(X)
    cols = group_columns(groups)
    flags = {}
    if spec.get("cloud"):
        sel = np.random.default_rng(seed).random(n) < spec["cloud"]
        X[np.ix_(sel, cols["optical"])] = np.nan
        flags["cloud"] = sel
    if spec.get("sar_fault"):
        sel = np.random.default_rng(seed + 1).random(n) < spec["sar_fault"]
        X[np.ix_(sel, cols["sar"])] = SAR_FAULT_VALUE
        flags["sar_fault"] = sel
    if spec.get("silent_optical"):
        sel = np.random.default_rng(seed + 2).random(n) < spec["silent_optical"]
        if "cloud" in flags:
            sel &= ~flags["cloud"]
        X[np.ix_(sel, cols["optical"])] = np.asarray(train_min)[cols["optical"]]
        flags["silent_optical"] = sel
    return X, flags
