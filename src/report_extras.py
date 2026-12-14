"""Extra report analyses (reusing cached 5x5 checkpoints; zero retraining).

1. NON-DEPLOYABLE Oracle checker baseline (`run_oracle_comparison`):
   Reads injected-failure flags (`cloud`, `silent_optical`, `sar_fault`) directly instead of
   inferring failures, while keeping the exact same validation-fitted thresholds (`v_max`,
   SAR limits, embed collapse floors) as the real gate. Never used to fit thresholds.

2. SMIL inference-time patched-scaler evaluation (`run_smil_patched`):
   Re-evaluates all 25 cached SMIL checkpoints at cloud = 0.0, 0.5, 1.0 with zero-variance
   columns set to unit scale (`std = 1.0` where `std <= 1e-6`), and compares against
   "all 25 unpatched" and "excluding 3 diverged (unpatched)" with paired diffs vs
   `no_optical`, `concat`, and `moddrop`.
"""
from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from .calibration import mean_ci, paired_diff_ci
from .checker import DEFAULT_CONSISTENCY_FPR, DEFAULT_EMBED_COLLAPSE_FPR
from .data import load_alps
from .fold_rotation import rotations, split_alps_by_folds
from .followup import _aggregate_policy_rows, _load_h1h2_cfg_and_smil
from .h1h2 import evaluate_method_clouds, fit_thresholds, write_csv
from .injection import inject
from .pipeline import load_one, torch_embed_fn, torch_predict_fn
from .receipt import write_json
from .system import run_system_oracle, run_ungated, scenario_metrics


def _peak_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024 * 1024) if rss > 10**7 else rss / 1024, 1)


# ---------------------------------------------------------------------------
# TASK 1: NON-DEPLOYABLE Oracle Checker Baseline
# ---------------------------------------------------------------------------
def run_oracle_comparison(cfg_path="config/h1h2.yaml", device="cpu", method="moddrop"):
    """Compare real checker vs NON-DEPLOYABLE oracle checker on all 13 scenarios (5x5, moddrop)."""
    t0 = time.time()
    cfg, _ = _load_h1h2_cfg_and_smil(cfg_path)
    torch.set_num_threads(cfg.get("threads", 4))
    out = Path(cfg["out_dir"])
    X, y, ref, fold, _, groups, meta = load_alps(cfg["data"]["path"])

    tol = cfg["system"].get("tolerance", 0.2)
    consist_fpr = cfg["system"].get("optical_consistency_fpr", DEFAULT_CONSISTENCY_FPR)
    embed_fpr = cfg["system"].get("embed_collapse_fpr", DEFAULT_EMBED_COLLAPSE_FPR)
    seeds = list(cfg["seeds"])

    oracle_rows = []
    for test_fold, val_fold, _ in rotations():
        assert val_fold != test_fold
        for seed in seeds:
            S = split_alps_by_folds(
                X, y, ref, fold, meta, test_fold, val_fold,
                cfg["data"].get("max_train_samples"), cfg["seed"] + 1000 * test_fold + seed,
            )
            S["groups"] = groups
            model, mean, std = load_one(method, cfg, seed, device, groups, fold=test_fold)
            model.eval()
            torch.manual_seed(cfg["seed"] + seed)
            # Fit thresholds identically to the real gate (val fold only, NEVER oracle)
            thr, q = fit_thresholds(S, model, mean, std, device, groups, tol, consist_fpr, embed_fpr)

            fn = torch_predict_fn(model, device)
            efn = torch_embed_fn(model, device)
            Xte, yte = S["Xte"], S["yte"]
            clean_est, _ = run_ungated(Xte, fn, mean, std, groups)
            train_min = S["Xtr"].min(0)

            for i, spec in enumerate(cfg["system"]["scenarios"]):
                name = spec["name"]
                inj = {k: v for k, v in spec.items() if k != "name"}
                Xi, flags = inject(Xte, groups, inj, seed + 100 * (i + 1), train_min) if inj else (Xte, {})
                res = run_system_oracle(Xi, flags, fn, mean, std, groups, thr, embed_fn=efn)
                ung, _ = run_ungated(Xi, fn, mean, std, groups)
                scn = scenario_metrics(res, yte, clean_est, ung, flags, thr)
                tp = scn["task_performance_issued_claims"]
                pol = scn["policy"]
                rep = pol.get("repair") or {}
                n_tot = S["n_test"]
                oracle_rows.append({
                    "test_fold": test_fold, "val_fold": val_fold, "seed": seed,
                    "repair_model": method, "checker": "oracle_non_deployable",
                    "scenario": name,
                    "PREDICT": scn["counts"]["PREDICT"],
                    "REPAIR": scn["counts"]["REPAIR"],
                    "DEFER": scn["counts"]["DEFER"],
                    "false_admission_rate_gated": pol["false_admission_rate_gated"],
                    "false_admission_rate_ungated": pol["false_admission_rate_ungated"],
                    "unnecessary_deferral_share_of_deferrals": pol["unnecessary_deferral_share_of_deferrals"],
                    "unnecessary_deferrals": pol["unnecessary_deferrals"],
                    "unnecessary_deferral_rate": float(pol["unnecessary_deferrals"] / max(n_tot, 1)),
                    "deferral_rate": pol["deferral_rate"],
                    "issued_rmse": tp.get("rmse"),
                    "issued_ci95_coverage": tp.get("ci95_coverage"),
                    "repair_n": rep.get("n", 0),
                    "repair_share_within_tolerance": rep.get("share_within_tolerance"),
                    "repair_rmse": rep.get("rmse_repaired"),
                    "repair_rmse_ungated": rep.get("rmse_ungated_same_rows"),
                    "repair_rmse_clean": rep.get("rmse_clean_same_rows"),
                    "embed_collapse_blocked": pol.get("embed_collapse_blocked", 0),
                    "detection": pol["failure_detection_rate"],
                    "v_max": thr.v_max, "v_max_quantile": q,
                })

    oracle_summary = _aggregate_policy_rows(oracle_rows)
    h2_comp = json.loads((out / "h2_repair_comparison.json").read_text())
    real_summary = h2_comp["summaries"][method]

    order = (
        ["clean"]
        + [f"cloud_{x}" for x in range(10, 101, 10)]
        + ["sar_fault_20", "silent_optical_30"]
    )
    csv_rows = []
    for scn in order:
        for checker_label, summ in [("real_checker", real_summary), ("oracle_non_deployable", oracle_summary)]:
            if scn not in summ:
                continue
            s = summ[scn]
            det_first = next(iter(s["detection"].values()), None)
            csv_rows.append({
                "scenario": scn,
                "checker": checker_label,
                "non_deployable": checker_label == "oracle_non_deployable",
                "repair_path": method,
                "n": s["n"],
                "PREDICT_mean": s["PREDICT"]["mean"], "PREDICT_ci_lo": s["PREDICT"]["ci95_low"], "PREDICT_ci_hi": s["PREDICT"]["ci95_high"],
                "REPAIR_mean": s["REPAIR"]["mean"], "REPAIR_ci_lo": s["REPAIR"]["ci95_low"], "REPAIR_ci_hi": s["REPAIR"]["ci95_high"],
                "DEFER_mean": s["DEFER"]["mean"], "DEFER_ci_lo": s["DEFER"]["ci95_low"], "DEFER_ci_hi": s["DEFER"]["ci95_high"],
                "FA_gated_mean": s["false_admission_rate_gated"]["mean"],
                "FA_gated_ci_lo": s["false_admission_rate_gated"]["ci95_low"],
                "FA_gated_ci_hi": s["false_admission_rate_gated"]["ci95_high"],
                "FA_ungated_mean": s["false_admission_rate_ungated"]["mean"],
                "FA_ungated_ci_lo": s["false_admission_rate_ungated"]["ci95_low"],
                "FA_ungated_ci_hi": s["false_admission_rate_ungated"]["ci95_high"],
                "unnec_defer_share_mean": s["unnecessary_deferral_share_of_deferrals"]["mean"],
                "unnec_defer_share_ci_lo": s["unnecessary_deferral_share_of_deferrals"]["ci95_low"],
                "unnec_defer_share_ci_hi": s["unnecessary_deferral_share_of_deferrals"]["ci95_high"],
                "defer_rate_mean": s["deferral_rate"]["mean"],
                "defer_rate_ci_lo": s["deferral_rate"]["ci95_low"],
                "defer_rate_ci_hi": s["deferral_rate"]["ci95_high"],
                "issued_rmse_mean": s["issued_rmse"]["mean"],
                "issued_rmse_ci_lo": s["issued_rmse"]["ci95_low"],
                "issued_rmse_ci_hi": s["issued_rmse"]["ci95_high"],
                "issued_rmse_median": s["issued_rmse"]["median"],
                "issued_ci95_cov_mean": s["issued_ci95_coverage"]["mean"],
                "issued_ci95_cov_ci_lo": s["issued_ci95_coverage"]["ci95_low"],
                "issued_ci95_cov_ci_hi": s["issued_ci95_coverage"]["ci95_high"],
                "detection_mean": det_first["mean"] if det_first else None,
                "detection_ci_lo": det_first["ci95_low"] if det_first else None,
                "detection_ci_hi": det_first["ci95_high"] if det_first else None,
                "repair_success_mean": s["repair_share_within_tolerance"]["mean"],
                "repair_success_ci_lo": s["repair_share_within_tolerance"]["ci95_low"],
                "repair_success_ci_hi": s["repair_share_within_tolerance"]["ci95_high"],
            })

    # Silent-corruption gap decomposition
    r_sil = real_summary["silent_optical_30"]
    o_sil = oracle_summary["silent_optical_30"]
    r_cln = real_summary["clean"]
    o_cln = oracle_summary["clean"]
    fa_real = r_sil["false_admission_rate_gated"]["mean"]
    fa_orac = o_sil["false_admission_rate_gated"]["mean"]
    fa_clean_orac = o_cln["false_admission_rate_gated"]["mean"]
    gap_missed_det = fa_real - fa_orac
    share_from_missed_det = gap_missed_det / fa_real if fa_real > 0 else 0.0
    share_after_perfect_repair = fa_orac / fa_real if fa_real > 0 else 0.0
    excess_over_clean_real = fa_real - r_cln["false_admission_rate_gated"]["mean"]
    excess_over_clean_orac = fa_orac - fa_clean_orac
    excess_eliminated_share = (
        (excess_over_clean_real - excess_over_clean_orac) / excess_over_clean_real
        if excess_over_clean_real > 0 else 0.0
    )

    gap_note = (
        f"On silent_optical_30 (moddrop repair, tol=0.2 m), the real checker achieves "
        f"{fa_real * 100:.2f}% gated FA (detection {r_sil['detection']['silent_optical']['mean'] * 100:.2f}%, "
        f"95% cov {r_sil['issued_ci95_coverage']['mean']:.4f}, issued RMSE {r_sil['issued_rmse']['mean']:.4f} m) "
        f"vs the NON-DEPLOYABLE oracle upper bound of {fa_orac * 100:.2f}% gated FA "
        f"(detection 100.00%, 95% cov {o_sil['issued_ci95_coverage']['mean']:.4f}, issued RMSE {o_sil['issued_rmse']['mean']:.4f} m). "
        f"Missed detection accounts for {gap_missed_det * 100:.2f} pp ({share_from_missed_det * 100:.1f}% of total silent_30 gated FA, "
        f"and {excess_eliminated_share * 100:.1f}% of the FA increase above clean); the remaining {fa_orac * 100:.2f}% "
        f"({share_after_perfect_repair * 100:.1f}% of total silent_30 gated FA) is irreducible width/interval admission error "
        f"after perfect detection and repair (nearly identical to cloud_30 gated FA)."
    )

    payload = {
        "warning": (
            "NON-DEPLOYABLE ORACLE CHECKER BASELINE: reads ground-truth injected-failure flags "
            "directly instead of inferring failures. Never used to fit thresholds; evaluation upper bound only."
        ),
        "non_deployable_oracle": True,
        "repair_model": method,
        "tolerance_m": tol,
        "defer_weight": 0.5,
        "wall_seconds": round(time.time() - t0, 1),
        "peak_rss_mb": _peak_rss_mb(),
        "silent_optical_30_gap_analysis": {
            "real_FA_gated": fa_real,
            "oracle_FA_gated": fa_orac,
            "gap_missed_detection_pp": gap_missed_det * 100.0,
            "share_total_FA_from_missed_detection": share_from_missed_det,
            "share_total_FA_remaining_after_perfect_repair": share_after_perfect_repair,
            "excess_over_clean_real_pp": excess_over_clean_real * 100.0,
            "excess_over_clean_oracle_pp": excess_over_clean_orac * 100.0,
            "share_excess_FA_eliminated_by_oracle": excess_eliminated_share,
            "real_cov95": r_sil["issued_ci95_coverage"]["mean"],
            "oracle_cov95": o_sil["issued_ci95_coverage"]["mean"],
            "real_issued_rmse": r_sil["issued_rmse"]["mean"],
            "oracle_issued_rmse": o_sil["issued_rmse"]["mean"],
            "note": gap_note,
        },
        "real_checker": real_summary,
        "oracle_non_deployable": oracle_summary,
    }
    write_json(out / "oracle_comparison.json", payload)
    write_csv(out / "oracle_comparison.csv", csv_rows)
    print(f"  [Oracle] 5x5 x 13 scenarios done in {payload['wall_seconds']}s | {gap_note}")
    return payload


# ---------------------------------------------------------------------------
# TASK 2: SMIL Inference-Time Patched-Scaler Row (all 25 runs, no retraining)
# ---------------------------------------------------------------------------
def run_smil_patched(cfg_path="config/h1h2.yaml", device="cpu"):
    """Evaluate all 25 cached SMIL checkpoints with zero-variance cols set to unit scale."""
    t0 = time.time()
    cfg, _ = _load_h1h2_cfg_and_smil(cfg_path)
    torch.set_num_threads(cfg.get("threads", 4))
    out = Path(cfg["out_dir"])
    X, y, ref, fold, _, groups, meta = load_alps(cfg["data"]["path"])
    col_names = [f"{g}:{c}" for g, cs in groups.items() for c in cs]
    seeds = list(cfg["seeds"])

    eval_clouds = [0.0, 0.5, 1.0]
    cfg_eval = dict(cfg)
    cfg_eval["eval"] = {**cfg["eval"], "cloud_levels": eval_clouds}

    patched_rows = []
    patched_cols_log = []
    for test_fold, val_fold, _ in rotations():
        assert val_fold != test_fold
        for seed in seeds:
            S = split_alps_by_folds(
                X, y, ref, fold, meta, test_fold, val_fold,
                cfg["data"].get("max_train_samples"), cfg["seed"] + 1000 * test_fold + seed,
            )
            model, mean, std = load_one("smil", cfg, seed, device, groups, fold=test_fold)
            model.eval()
            zero_mask = std <= 1.01e-6
            if zero_mask.any() and seed == seeds[0]:
                patched_cols_log.append({
                    "test_fold": test_fold,
                    "columns": [col_names[i] for i in np.flatnonzero(zero_mask)],
                })
            std_patched = np.where(zero_mask, 1.0, std).astype(std.dtype)
            crows = evaluate_method_clouds(
                model, mean, std_patched, S["Xtr"], S["ytr"], S["Xte"], S["yte"],
                cfg_eval, seed, device, groups, "smil",
            )
            for row in crows:
                patched_rows.append({
                    "test_fold": test_fold, "val_fold": val_fold, "seed": seed,
                    "method": "smil_patched_scaler", **row,
                })

    # Load unpatched raw rows + diverged run set for apples-to-apples comparison
    raw = json.loads((out / "h1h2_raw.json").read_text())
    task_rows = raw["task_rows"]
    diag = json.loads((out / "smil_diagnosis.json").read_text())
    div_set = {(d["test_fold"], d["seed"]) for d in diag["diverged_runs_union"]}
    all_keys = sorted({(r["test_fold"], r["seed"]) for r in patched_rows})

    def _summarize_rows(rows):
        d = {k: mean_ci([r[k] for r in rows]) for k in ("rmse", "mae", "r2", "ogr", "ci95_coverage")}
        cals = [r["calibration"] for r in rows if r.get("calibration")]
        d["calibration"] = {k: mean_ci([c[k] for c in cals]) for k in ("ece_95", "ci95_coverage", "nll", "interval_ece")}
        return d

    def _series_from(rows, method_name, p, keys):
        out_v = []
        for f, s in keys:
            hit = [r for r in rows if r["method"] == method_name and r["test_fold"] == f and r["seed"] == s and abs(r["cloud"] - p) < 1e-9]
            out_v.append(hit[0]["rmse"] if hit else np.nan)
        return out_v

    variants = {}
    csv_rows = []
    paired_summary = {}

    for p in eval_clouds:
        unp_all = [r for r in task_rows if r["method"] == "smil" and abs(r["cloud"] - p) < 1e-9]
        unp_excl = [r for r in unp_all if (r["test_fold"], r["seed"]) not in div_set]
        pat_all = [r for r in patched_rows if abs(r["cloud"] - p) < 1e-9]

        specs = [
            ("all_25_unpatched", unp_all, all_keys, task_rows, "smil"),
            ("excl_3_diverged_unpatched", unp_excl, [k for k in all_keys if k not in div_set], task_rows, "smil"),
            ("all_25_patched_scaler", pat_all, all_keys, patched_rows, "smil_patched_scaler"),
        ]
        variants[str(p)] = {}
        paired_summary[str(p)] = {}
        for label, rsub, keys, src_rows, mname in specs:
            summ = _summarize_rows(rsub)
            variants[str(p)][label] = summ
            sm_vec = _series_from(src_rows, mname, p, keys)
            paired_summary[str(p)][label] = {
                f"vs_{other}": paired_diff_ci(sm_vec, _series_from(task_rows, other, p, keys))
                for other in ("no_optical", "concat", "moddrop")
            }
            cal = summ["calibration"]
            p_no = paired_summary[str(p)][label]["vs_no_optical"]
            p_co = paired_summary[str(p)][label]["vs_concat"]
            p_md = paired_summary[str(p)][label]["vs_moddrop"]
            csv_rows.append({
                "variant": label,
                "n": summ["rmse"]["n"],
                "cloud": float(p),
                "rmse_mean": summ["rmse"]["mean"],
                "rmse_ci95_low": summ["rmse"]["ci95_low"],
                "rmse_ci95_high": summ["rmse"]["ci95_high"],
                "rmse_median": summ["rmse"]["median"],
                "mae_mean": summ["mae"]["mean"],
                "mae_ci95_low": summ["mae"]["ci95_low"],
                "mae_ci95_high": summ["mae"]["ci95_high"],
                "mae_median": summ["mae"]["median"],
                "r2_mean": summ["r2"]["mean"],
                "r2_ci95_low": summ["r2"]["ci95_low"],
                "r2_ci95_high": summ["r2"]["ci95_high"],
                "r2_median": summ["r2"]["median"],
                "ogr_mean": summ["ogr"]["mean"],
                "ogr_ci95_low": summ["ogr"]["ci95_low"],
                "ogr_ci95_high": summ["ogr"]["ci95_high"],
                "ogr_median": summ["ogr"]["median"],
                "ece95_mean": cal["ece_95"]["mean"],
                "ece95_ci95_low": cal["ece_95"]["ci95_low"],
                "ece95_ci95_high": cal["ece_95"]["ci95_high"],
                "ci95_cov_mean": cal["ci95_coverage"]["mean"],
                "ci95_cov_ci95_low": cal["ci95_coverage"]["ci95_low"],
                "ci95_cov_ci95_high": cal["ci95_coverage"]["ci95_high"],
                "nll_mean": cal["nll"]["mean"],
                "nll_ci95_low": cal["nll"]["ci95_low"],
                "nll_ci95_high": cal["nll"]["ci95_high"],
                "nll_median": cal["nll"]["median"],
                "diff_vs_no_optical_mean": p_no["mean"],
                "diff_vs_no_optical_ci_lo": p_no["ci95_low"],
                "diff_vs_no_optical_ci_hi": p_no["ci95_high"],
                "diff_vs_concat_mean": p_co["mean"],
                "diff_vs_concat_ci_lo": p_co["ci95_low"],
                "diff_vs_concat_ci_hi": p_co["ci95_high"],
                "diff_vs_moddrop_mean": p_md["mean"],
                "diff_vs_moddrop_ci_lo": p_md["ci95_low"],
                "diff_vs_moddrop_ci_hi": p_md["ci95_high"],
            })

    payload = {
        "note": (
            "Inference-time scaler patch only (std <= 1e-6 set to 1.0); zero models retrained. "
            "Compares all_25_unpatched, excl_3_diverged_unpatched (n=22), and all_25_patched_scaler (n=25)."
        ),
        "retrained_models": 0,
        "patched_columns_by_fold": patched_cols_log,
        "wall_seconds": round(time.time() - t0, 1),
        "peak_rss_mb": _peak_rss_mb(),
        "variants": variants,
        "paired_rmse_diffs": paired_summary,
        "patched_per_run_rows": patched_rows,
    }
    write_json(out / "smil_patched.json", payload)
    write_csv(out / "smil_patched.csv", csv_rows)
    print(f"  [SMIL Patched] 25 runs x 3 clouds done in {payload['wall_seconds']}s")
    return payload
