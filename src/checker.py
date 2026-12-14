"""Deterministic checker: evaluates the verification obligations on raw (unstandardised) queries.

A query is one station on one date. The checker never looks at labels and never calls a model.
Optical degradation d = 1 when any optical input is missing / non-finite (e.g. cloud-masked), or when the
optical group is inconsistent with SAR / terrain / day-of-season predictors (see fit_optical_consistency).
SAR is valid when every SAR input is finite and inside limits fitted on training data.
"""
from dataclasses import asdict, dataclass, field

import numpy as np

OBLIGATIONS = {
    "O1": "optical group available, or the claim is marked as repaired",
    "O2": "confidence-interval width <= v_max",
    "O3": "SAR inputs valid (finite and within limits)",
    "O4": "provenance complete",
    "O5": "estimate and interval lower bound clipped at 0",
    "O6": "optical values consistent with SAR/terrain/season predictors, or the claim is marked as repaired",
    "O7": "repaired optical embedding is non-collapsed (effective rank and dim-std above thresholds)",
}

# Preferred predictor groups for the optical-consistency model (Alps layout).
# If none of these exist (e.g. synthetic NetCDF groups), all non-optical groups are used.
CONSISTENCY_PRED_GROUPS = ("sar", "terrain", "season")

# Target false-flag / false-block rates on CLEAN validation (fold 4). Never tuned on fold 5.
DEFAULT_CONSISTENCY_FPR = 0.01
DEFAULT_EMBED_COLLAPSE_FPR = 0.01
DEFAULT_RIDGE_LAMBDA = 1.0


@dataclass
class Thresholds:
    v_max: float
    sar_lo: list
    sar_hi: list
    tolerance: float = 0.2          # |error| above this makes an issued claim a false admission
    # Optical consistency (ridge residual check). Fitted on train; residual max chosen on val.
    # Docs: detector is calibrated from CLEAN-data residuals only — never trained on the
    # silent_optical injection used at test time (avoids leakage / optimistic detection).
    # Score = standardized one-sided residual L2: optical lower than SAR/terrain/season predict.
    # (Targets plausible "no snow" corruption when other evidence still implies snow cover.)
    opt_consist_pred_cols: list = field(default_factory=list)
    opt_consist_opt_cols: list = field(default_factory=list)
    opt_consist_coef: list = field(default_factory=list)       # [n_pred, n_opt]
    opt_consist_intercept: list = field(default_factory=list)  # [n_opt]
    opt_consist_resid_scale: list = field(default_factory=list)  # per-optical-dim residual std on train
    opt_consist_resid_max: float = float("inf")
    opt_consist_fpr_target: float = DEFAULT_CONSISTENCY_FPR
    opt_consist_pred_groups: list = field(default_factory=list)
    opt_consist_score: str = "standardized_one_sided_l2"
    # A1 embedding-collapse thresholds (chosen on fold-4 repair-path embeddings).
    embed_min_dim_std: float = 0.0
    embed_min_eff_rank: float = 0.0
    embed_collapse_fpr_target: float = DEFAULT_EMBED_COLLAPSE_FPR

    def to_dict(self):
        out = {}
        for k, v in asdict(self).items():
            if isinstance(v, list):
                out[k] = _tolist(v)
            else:
                out[k] = None if (isinstance(v, float) and not np.isfinite(v)) else (
                    float(v) if isinstance(v, (float, np.floating)) else v)
        return out


def _tolist(v):
    if isinstance(v, list):
        return [_tolist(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    return v


def group_columns(groups):
    cols, i = {}, 0
    for g, c in groups.items():
        cols[g] = list(range(i, i + len(c)))
        i += len(c)
    return cols


def optical_degradation(X, opt_cols):
    """d_missing = 1 if the optical group is missing (any non-finite input), else 0."""
    return (~np.isfinite(X[:, opt_cols]).all(axis=1)).astype(np.uint8)


def sar_valid(X, sar_cols, thr):
    S = X[:, sar_cols]
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(S) & (S >= np.asarray(thr.sar_lo)) & (S <= np.asarray(thr.sar_hi))
    return ok.all(axis=1)


def fit_sar_limits(Xtr, sar_cols, lo_q=0.1, hi_q=99.9):
    S = Xtr[:, sar_cols]
    return np.percentile(S, lo_q, axis=0).tolist(), np.percentile(S, hi_q, axis=0).tolist()


def select_vmax(width, err, tol, quantiles=None, defer_weight=0.5):
    """Pick v_max on a validation set (clean predictions): minimise
    #(issued and wrong) + defer_weight * #(deferred but would have been within tolerance)."""
    qs = np.linspace(0.5, 1.0, 11) if quantiles is None else quantiles
    best = None
    for q in qs:
        v = float(np.quantile(width, q))
        issued = width <= v
        cost = (issued & (np.abs(err) > tol)).sum() + float(defer_weight) * ((~issued) & (np.abs(err) <= tol)).sum()
        if best is None or cost < best[0] - 1e-12:
            best = (float(cost), v, float(q))
    return best[1], best[2]


def consistency_predictor_cols(groups):
    """Column indices used to predict optical snow cover. Prefers SAR+terrain+season."""
    cols = group_columns(groups)
    preferred = [g for g in CONSISTENCY_PRED_GROUPS if g in cols]
    if not preferred:
        preferred = [g for g in groups if g != "optical"]
    pred = [i for g in preferred for i in cols[g]]
    return pred, preferred, cols["optical"]


def fit_ridge_multi(Xp, Yo, lam=DEFAULT_RIDGE_LAMBDA):
    """Deterministic multi-output ridge: Yo ~= Xp @ W + b. Bias is not ridge-penalised."""
    n, p = Xp.shape
    k = Yo.shape[1]
    Xb = np.concatenate([Xp, np.ones((n, 1), dtype=np.float64)], axis=1)
    A = Xb.T @ Xb
    A[:p, :p] = A[:p, :p] + lam * n * np.eye(p)
    coef = np.linalg.solve(A, Xb.T @ Yo.astype(np.float64))
    return coef[:p], coef[p]


def optical_residual(X, thr):
    """Consistency score: standardized one-sided residual L2 (optical lower than predicted).

    score_i = || relu( (pred - obs) / scale ) ||_2. NaN where optical or predictors missing.
    """
    if not thr.opt_consist_pred_cols or not thr.opt_consist_opt_cols:
        return np.zeros(len(X), dtype=np.float64)
    Xp = X[:, thr.opt_consist_pred_cols].astype(np.float64)
    Yo = X[:, thr.opt_consist_opt_cols].astype(np.float64)
    W = np.asarray(thr.opt_consist_coef, dtype=np.float64)
    b = np.asarray(thr.opt_consist_intercept, dtype=np.float64)
    scale = np.asarray(thr.opt_consist_resid_scale, dtype=np.float64)
    if scale.size == 0:
        scale = np.ones(Yo.shape[1], dtype=np.float64)
    pred = Xp @ W + b
    z = np.clip(pred - Yo, 0.0, None) / scale.reshape(1, -1)
    resid = np.sqrt((z ** 2).sum(axis=1))
    missing = ~np.isfinite(Xp).all(axis=1) | ~np.isfinite(Yo).all(axis=1)
    resid[missing] = np.nan
    return resid


def optical_inconsistent(X, thr):
    """True where optical is finite but disagrees with SAR/terrain/season beyond resid_max."""
    resid = optical_residual(X, thr)
    with np.errstate(invalid="ignore"):
        return np.isfinite(resid) & (resid > thr.opt_consist_resid_max)


def fit_optical_consistency(Xtr, Xva, groups, fpr_target=DEFAULT_CONSISTENCY_FPR, lam=DEFAULT_RIDGE_LAMBDA):
    """Fit optical-consistency ridge on TRAIN folds; set residual threshold on CLEAN val (fold 4).

    Calibration uses clean-data one-sided standardized residuals only — not the silent_optical
    injection function — so detection rates on injected corruption are not optimistically leaked.
    Returns dict fields to merge into Thresholds.
    """
    pred_cols, pred_groups, opt_cols = consistency_predictor_cols(groups)
    tr_ok = np.isfinite(Xtr[:, pred_cols + opt_cols]).all(axis=1)
    Xp, Yo = Xtr[tr_ok][:, pred_cols], Xtr[tr_ok][:, opt_cols]
    n_opt = len(opt_cols)
    if len(Xp) < max(10, len(pred_cols) + 2):
        return dict(opt_consist_pred_cols=pred_cols, opt_consist_opt_cols=opt_cols,
                    opt_consist_coef=np.zeros((len(pred_cols), n_opt)).tolist(),
                    opt_consist_intercept=np.zeros(n_opt).tolist(),
                    opt_consist_resid_scale=np.ones(n_opt).tolist(),
                    opt_consist_resid_max=float("inf"), opt_consist_fpr_target=float(fpr_target),
                    opt_consist_pred_groups=list(pred_groups),
                    opt_consist_score="standardized_one_sided_l2")
    W, b = fit_ridge_multi(Xp, Yo, lam=lam)
    raw = Yo.astype(np.float64) - (Xp.astype(np.float64) @ W + b)
    scale = np.std(raw, axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    va_ok = np.isfinite(Xva[:, pred_cols + opt_cols]).all(axis=1)
    if va_ok.sum() == 0:
        resid_max = float("inf")
    else:
        pred = Xva[va_ok][:, pred_cols].astype(np.float64) @ W + b
        Yo_va = Xva[va_ok][:, opt_cols].astype(np.float64)
        z = np.clip(pred - Yo_va, 0.0, None) / scale.reshape(1, -1)
        resid = np.sqrt((z ** 2).sum(axis=1))
        q = float(np.clip(1.0 - fpr_target, 0.0, 1.0))
        resid_max = float(np.quantile(resid, q))
    return dict(
        opt_consist_pred_cols=list(pred_cols),
        opt_consist_opt_cols=list(opt_cols),
        opt_consist_coef=W.tolist(),
        opt_consist_intercept=b.tolist(),
        opt_consist_resid_scale=scale.tolist(),
        opt_consist_resid_max=resid_max,
        opt_consist_fpr_target=float(fpr_target),
        opt_consist_pred_groups=list(pred_groups),
        opt_consist_score="standardized_one_sided_l2",
    )


def participation_ratio(E):
    """Per-row effective-rank proxy: (sum e^2)^2 / sum e^4. Constant vectors -> 1."""
    E = np.asarray(E, dtype=np.float64)
    if E.ndim == 1:
        E = E[None, :]
    s2 = (E ** 2).sum(axis=1)
    s4 = (E ** 4).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pr = np.where(s4 > 0, (s2 ** 2) / s4, 0.0)
    return pr


def embedding_dim_std(E):
    """Per-row standard deviation across embedding dimensions."""
    E = np.asarray(E, dtype=np.float64)
    if E.ndim == 1:
        E = E[None, :]
    return E.std(axis=1)


def batch_effective_rank(E, eps=1e-12):
    """Effective rank of a [n, d] embedding matrix via singular values: (sum s)^2 / sum s^2."""
    E = np.asarray(E, dtype=np.float64)
    if len(E) < 2:
        return float(participation_ratio(E).mean()) if len(E) else 0.0
    Ec = E - E.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Ec, compute_uv=False)
    s = s[s > eps]
    if len(s) == 0:
        return 0.0
    return float((s.sum() ** 2) / (s ** 2).sum())


def embedding_collapsed(E, thr):
    """Per-row True when imputed optical embedding falls below fold-4 collapse thresholds."""
    if E is None or len(E) == 0:
        return np.zeros(0, dtype=bool)
    dim_std = embedding_dim_std(E)
    eff = participation_ratio(E)
    return (dim_std < thr.embed_min_dim_std) | (eff < thr.embed_min_eff_rank)


def select_embed_collapse_thresholds(E, fpr_target=DEFAULT_EMBED_COLLAPSE_FPR):
    """Choose min dim-std and min participation-ratio on CLEAN validation repair-path embeddings.

    Target: at most `fpr_target` fraction of clean repair embeddings are blocked.
    """
    if E is None or len(E) == 0:
        return 0.0, 0.0
    dim_std = embedding_dim_std(E)
    eff = participation_ratio(E)
    q = float(np.clip(fpr_target, 0.0, 1.0))
    # Lower-tail quantile: values below this are treated as collapsed
    return float(np.quantile(dim_std, q)), float(np.quantile(eff, q))


def embedding_metrics(embeddings):
    """Summary metrics per evidence group for the receipt (batch-level)."""
    out = {}
    for g, E in embeddings.items():
        E = np.asarray(E, dtype=np.float64)
        if len(E) == 0:
            out[g] = {"n": 0, "effective_rank": None, "mean_dim_std": None, "min_dim_std": None}
            continue
        out[g] = {
            "n": int(len(E)),
            "effective_rank": batch_effective_rank(E),
            "mean_dim_std": float(embedding_dim_std(E).mean()),
            "min_dim_std": float(embedding_dim_std(E).min()),
            "mean_participation_ratio": float(participation_ratio(E).mean()),
        }
    return out


def oracle_checker_flags(n, flags):
    """NON-DEPLOYABLE ORACLE CHECKER BASELINE (evaluation upper bound only).

    Reads ground-truth injected-failure flags (`cloud`, `silent_optical`, `sar_fault`)
    directly instead of inferring failures from inputs. NEVER use this to fit thresholds
    or in any deployable path — it exists solely to bound what a perfect consistency /
    failure detector could buy while keeping all validation-fitted gate thresholds fixed.

    Returns (d_missing, inconsistent, d, sar_ok).
    """
    flags = flags or {}
    d_missing = np.asarray(flags.get("cloud", np.zeros(n, dtype=bool)), dtype=bool).astype(np.uint8)
    inconsistent = np.asarray(flags.get("silent_optical", np.zeros(n, dtype=bool)), dtype=bool).astype(np.uint8)
    d = np.maximum(d_missing, inconsistent).astype(np.uint8)
    sar_ok = ~np.asarray(flags.get("sar_fault", np.zeros(n, dtype=bool)), dtype=bool)
    return d_missing, inconsistent, d, sar_ok
