"""End-to-end evidence-bounded system: checker -> gate -> (model) -> interval check -> typed claim.

`predict_fn(Z, mask)` takes standardised features Z [n, F] and a presence mask [n, G] (1 = group present)
and returns (mean, sd) as numpy arrays. Keeping the model behind a callable keeps this module torch-free.

Optional `embed_fn(Z, mask) -> {group: array [n, H]}` supplies per-group embeddings for the A1
embedding-collapse check on the repair path.
"""
import numpy as np

from .checker import (
    OBLIGATIONS, Thresholds, embedding_collapsed, embedding_metrics, group_columns,
    optical_degradation, optical_inconsistent, oracle_checker_flags, sar_valid,
)
from .gate import (
    ACTIONS, DEFER, PREDICT, REASONS, REPAIR, R_EMBED_COLLAPSE,
    apply_embed_collapse_check, apply_interval_check, initial_action,
)

Z95 = 1.96


def standardize(X, mean, std):
    """Standardise; non-finite entries become 0 (= training mean). Missing groups are masked separately."""
    return np.nan_to_num((X - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def run_ungated(X, predict_fn, mean, std, groups):
    """No checker: whatever arrives is fed to the model with every group marked present."""
    Z = standardize(X, mean, std)
    m, sd = predict_fn(Z, np.ones((len(X), len(groups)), dtype=np.float32))
    return np.clip(m, 0, None), sd


def run_system(X, predict_fn, mean, std, groups, thr, embed_fn=None):
    n = len(X)
    names = list(groups)
    cols = group_columns(groups)
    d_missing = optical_degradation(X, cols["optical"])
    inconsistent = optical_inconsistent(X, thr).astype(np.uint8)
    # Optical fails if missing OR inconsistent with other evidence
    d = np.maximum(d_missing, inconsistent).astype(np.uint8)
    sar_ok = sar_valid(X, cols["sar"], thr)
    act, reason = initial_action(d, sar_ok)
    Z = standardize(X, mean, std)
    mask = np.ones((n, len(names)), dtype=np.float32)
    mask[act == REPAIR, names.index("optical")] = 0.0
    run = act != DEFER
    est = np.full(n, np.nan)
    sd = np.full(n, np.nan)
    if run.any():
        m, s = predict_fn(Z[run], mask[run])
        est[run], sd[run] = np.clip(m, 0, None), s
    lower = np.clip(est - Z95 * sd, 0, None)
    upper = est + Z95 * sd
    width = upper - lower
    width_ok = np.where(run, width <= thr.v_max, True)
    act, reason = apply_interval_check(act, reason, width_ok)

    # A1 embedding-collapse check on remaining repair candidates
    collapsed = np.zeros(n, dtype=bool)
    embed_summary = {}
    repair_idx = np.flatnonzero(act == REPAIR)
    if embed_fn is not None and len(repair_idx):
        emb = embed_fn(Z[repair_idx], mask[repair_idx])
        embed_summary = embedding_metrics(emb)
        if "optical" in emb:
            collapsed[repair_idx] = embedding_collapsed(emb["optical"], thr)
            act, reason = apply_embed_collapse_check(act, reason, collapsed)

    return {
        "action": act, "reason": reason, "estimate": est, "lower": lower, "upper": upper,
        "width": width, "d": d, "d_missing": d_missing, "optical_inconsistent": inconsistent.astype(bool),
        "sar_ok": sar_ok, "embed_collapsed": collapsed, "embedding_metrics": embed_summary,
        "checker": {
            "optical_missing": int(d_missing.sum()),
            "optical_inconsistent": int(inconsistent.sum()),
            "sar_invalid": int((~sar_ok).sum()),
            "embed_collapse_blocked": int((reason == R_EMBED_COLLAPSE).sum()),
        },
    }


def run_system_oracle(X, flags, predict_fn, mean, std, groups, thr, embed_fn=None):
    """NON-DEPLOYABLE ORACLE CHECKER BASELINE (evaluation upper bound only).

    Identical to `run_system` and uses the exact same validation-fitted `thr`
    (v_max, SAR limits, embed collapse floors), EXCEPT `d` and `sar_ok` are read
    directly from the ground-truth injection `flags` instead of inferred.
    NEVER use for threshold fitting or deployment.
    """
    n = len(X)
    names = list(groups)
    d_missing, inconsistent, d, sar_ok = oracle_checker_flags(n, flags)
    act, reason = initial_action(d, sar_ok)
    Z = standardize(X, mean, std)
    mask = np.ones((n, len(names)), dtype=np.float32)
    mask[act == REPAIR, names.index("optical")] = 0.0
    run = act != DEFER
    est = np.full(n, np.nan)
    sd = np.full(n, np.nan)
    if run.any():
        m, s = predict_fn(Z[run], mask[run])
        est[run], sd[run] = np.clip(m, 0, None), s
    lower = np.clip(est - Z95 * sd, 0, None)
    upper = est + Z95 * sd
    width = upper - lower
    width_ok = np.where(run, width <= thr.v_max, True)
    act, reason = apply_interval_check(act, reason, width_ok)

    collapsed = np.zeros(n, dtype=bool)
    embed_summary = {}
    repair_idx = np.flatnonzero(act == REPAIR)
    if embed_fn is not None and len(repair_idx):
        emb = embed_fn(Z[repair_idx], mask[repair_idx])
        embed_summary = embedding_metrics(emb)
        if "optical" in emb:
            collapsed[repair_idx] = embedding_collapsed(emb["optical"], thr)
            act, reason = apply_embed_collapse_check(act, reason, collapsed)

    return {
        "checker_mode": "ORACLE_NON_DEPLOYABLE",
        "action": act, "reason": reason, "estimate": est, "lower": lower, "upper": upper,
        "width": width, "d": d, "d_missing": d_missing, "optical_inconsistent": inconsistent.astype(bool),
        "sar_ok": sar_ok, "embed_collapsed": collapsed, "embedding_metrics": embed_summary,
        "checker": {
            "mode": "ORACLE_NON_DEPLOYABLE",
            "optical_missing": int(d_missing.sum()),
            "optical_inconsistent": int(inconsistent.sum()),
            "sar_invalid": int((~sar_ok).sum()),
            "embed_collapse_blocked": int((reason == R_EMBED_COLLAPSE).sum()),
        },
    }


def _acc(est, y, sd_ci=None):
    if len(y) == 0:
        return {"n": 0, "rmse": None, "mae": None}
    err = est - y
    out = {"n": int(len(y)), "rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean())}
    if sd_ci is not None:
        out["ci95_coverage"] = float((np.abs(err) <= sd_ci).mean())
    return out


def scenario_metrics(res, y, clean_est, ungated_est, flags, thr):
    """Task performance and policy behaviour are reported separately (RFP section 8)."""
    tol = thr.tolerance
    act, n = res["action"], len(y)
    issued = act != DEFER
    deferred = ~issued
    err = res["estimate"] - y
    wrong = issued & (np.abs(err) > tol)
    counts = {a: int((act == i).sum()) for i, a in enumerate(ACTIONS)}
    d_missing = res.get("d_missing", res["d"])
    inconsistent = res.get("optical_inconsistent", np.zeros(n, dtype=bool))
    collapsed = res.get("embed_collapsed", np.zeros(n, dtype=bool))
    # obligation audit on ISSUED claims, recomputed from the claim arrays
    viol = {
        "O1": int((issued & (d_missing == 1) & (act != REPAIR)).sum()),
        "O2": int((issued & (res["width"] > thr.v_max)).sum()),
        "O3": int((issued & ~res["sar_ok"]).sum()),
        "O4": 0,
        "O5": int((issued & ((res["estimate"] < 0) | (res["lower"] < 0))).sum()),
        "O6": int((issued & inconsistent & (act != REPAIR)).sum()),
        "O7": int((issued & collapsed).sum()),
    }
    det = {}
    if "cloud" in flags:
        det["cloud"] = float((d_missing[flags["cloud"]] == 1).mean()) if flags["cloud"].any() else None
    if "sar_fault" in flags:
        det["sar_fault"] = float((~res["sar_ok"][flags["sar_fault"]]).mean()) if flags["sar_fault"].any() else None
    if "silent_optical" in flags:
        s = flags["silent_optical"]
        # Consistency check is the informative detector for silent corruption
        flagged = (d_missing[s] == 1) | inconsistent[s] | ~res["sar_ok"][s]
        det["silent_optical"] = float(flagged.mean()) if s.any() else None
    rep = act == REPAIR
    repair = None
    if rep.any():
        repair = {"n": int(rep.sum()),
                  "rmse_repaired": float(np.sqrt(((res["estimate"][rep] - y[rep]) ** 2).mean())),
                  "rmse_ungated_same_rows": float(np.sqrt(((ungated_est[rep] - y[rep]) ** 2).mean())),
                  "rmse_clean_same_rows": float(np.sqrt(((clean_est[rep] - y[rep]) ** 2).mean())),
                  "share_within_tolerance": float((np.abs(res["estimate"][rep] - y[rep]) <= tol).mean())}
    silent = flags.get("silent_optical", np.zeros(n, bool))
    unwarranted = {
        "issued_wrong_total": int(wrong.sum()),
        "issued_wrong_with_undetected_silent_optical_corruption": int((wrong & silent & ~inconsistent & (d_missing == 0)).sum()),
        "issued_with_injected_failure_not_flagged": int((issued & silent & ~inconsistent & (d_missing == 0)).sum()),
    }
    unnecessary = deferred & (np.abs(clean_est - y) <= tol)
    sd_issued = (res["upper"] - res["estimate"])[issued] if issued.any() else None
    return {
        "counts": counts,
        "checker": res.get("checker", {}),
        "embedding_metrics": res.get("embedding_metrics", {}),
        "task_performance_issued_claims": _acc(res["estimate"][issued], y[issued], sd_issued),
        "policy": {
            "issued_fraction": float(issued.mean()),
            "deferral_rate": float(deferred.mean()),
            "false_admission_rate_gated": float(wrong.sum() / max(issued.sum(), 1)),
            "false_admission_rate_ungated": float((np.abs(ungated_est - y) > tol).mean()),
            "unnecessary_deferral_share_of_deferrals": float(unnecessary.sum() / max(deferred.sum(), 1)),
            "unnecessary_deferrals": int(unnecessary.sum()),
            "false_flag_optical_inconsistent_on_clean_rows": (
                float(inconsistent.mean()) if not flags else None
            ),
            "failure_detection_rate": det,
            "repair": repair,
            "obligation_violations_among_issued": viol,
            "embed_collapse_blocked": int(collapsed.sum()),
        },
        "unwarranted_claims": unwarranted,
    }


def build_claims(res, meta, rows, ctx):
    """Typed SnowDepthClaim dicts (with provenance) for the given row indices; skips deferred rows."""
    claims = []
    for i in rows:
        if res["action"][i] == DEFER:
            continue
        d_missing = res.get("d_missing", res["d"])
        claims.append({
            "type": "SnowDepthClaim",
            "location": {"station_id": int(meta["site"][i]), "lat": float(meta["lat"][i]), "lon": float(meta["lon"][i])},
            "estimate_meters": round(float(res["estimate"][i]), 4),
            "confidence_interval": [round(float(res["lower"][i]), 4), round(float(res["upper"][i]), 4)],
            "risk_tier": "medium",
            "provenance": {"dataset_doi": ctx["doi"], "dataset_sha256": ctx["dataset_sha256"],
                           "row_index": int(i), "date": str(meta["date"][i]), "orbit": int(meta["orbit"][i]),
                           "optical_available": bool(d_missing[i] == 0),
                           "optical_consistent": bool(not res.get("optical_inconsistent", np.zeros(1, bool))[i]),
                           "repaired": bool(res["action"][i] == REPAIR),
                           "config_sha256": ctx["config_sha256"], "action": ACTIONS[int(res["action"][i])]},
        })
    return claims
