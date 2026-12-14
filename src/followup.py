"""Follow-up diagnostics and evaluations using cached 5x5 H1/H2 checkpoints (no retraining).

TASK 1: SMIL divergence diagnosis (diverged runs, station errors, root cause, two-way tables).
TASK 2: Re-run H2 gate scenarios with moddrop and gradblend repair paths (+ SMIL side-by-side),
        with full CIs including repair success, and regenerate experiments/receipt.json.
TASK 3: Exact calibration table (ECE95, 95% cov, NLL) & paired RMSE differences with 95% CIs.
TASK 4: Sensitivity sweeps over deferral cost weight and tolerance (0.1, 0.2, 0.3 m),
        refitting v_max on the validation fold only per rotation.
"""
from __future__ import annotations

import copy
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from .calibration import mean_ci, paired_diff_ci
from .checker import (
    DEFAULT_CONSISTENCY_FPR, DEFAULT_EMBED_COLLAPSE_FPR, OBLIGATIONS, Thresholds,
    fit_optical_consistency, fit_sar_limits, group_columns, optical_degradation,
    optical_inconsistent, sar_valid, select_vmax,
)
from .data import load_alps
from .fold_rotation import rotations, split_alps_by_folds, val_fold_for_test
from .gate import (
    DEFER, PREDICT, REPAIR, apply_embed_collapse_check, apply_interval_check, initial_action,
)
from .h1h2 import fit_thresholds, run_gate_scenarios, write_csv
from .injection import inject
from .pipeline import (
    fit_embed_thresholds_on_val, load_config, load_one, predict, torch_embed_fn, torch_predict_fn,
)
from .receipt import SCHEMA, sha256_file, trace_hash, write_json, write_trace
from .system import Z95, build_claims, run_system, run_ungated, scenario_metrics, standardize


def _peak_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024 * 1024) if rss > 10**7 else rss / 1024, 1)


def _load_h1h2_cfg_and_smil(cfg_path="config/h1h2.yaml"):
    cfg = load_config(cfg_path)
    tune_p = Path(cfg["out_dir"]) / "h1h2_smil_tune.json"
    if tune_p.exists():
        tune = json.loads(tune_p.read_text())
        cfg.setdefault("smil", {}).update(tune.get("chosen") or {})
    else:
        tune = {}
    return cfg, tune


# ---------------------------------------------------------------------------
# TASK 1: SMIL Diagnosis
# ---------------------------------------------------------------------------
def diagnose_smil(cfg, X, y, ref, fold, site, groups, meta, device="cpu"):
    out = Path(cfg["out_dir"])
    raw = json.loads((out / "h1h2_raw.json").read_text())
    task_rows = raw["task_rows"]
    smil_rows = [r for r in task_rows if r["method"] == "smil"]
    col_names = [f"{g}:{c}" for g, cs in groups.items() for c in cs]

    # 1. Identify diverged runs (RMSE > 3x median) per cloud level
    diverged_by_cloud = {}
    diverged_keys_union = set()
    for p in cfg["eval"]["cloud_levels"]:
        rs = [r for r in smil_rows if abs(r["cloud"] - p) < 1e-9]
        med = float(np.median([r["rmse"] for r in rs]))
        divs = [
            {
                "test_fold": r["test_fold"], "val_fold": r["val_fold"], "seed": r["seed"],
                "rmse": r["rmse"], "ratio_to_median": float(r["rmse"] / med),
                "mae": r["mae"], "r2": r["r2"], "ogr": r["ogr"],
                "nll": (r.get("calibration") or {}).get("nll"),
            }
            for r in rs if r["rmse"] > 3.0 * med
        ]
        divs.sort(key=lambda d: -d["rmse"])
        diverged_by_cloud[str(p)] = {
            "median_rmse": med, "threshold_3x_median": 3.0 * med,
            "n_diverged": len(divs), "runs": divs,
        }
        for d in divs:
            diverged_keys_union.add((d["test_fold"], d["seed"]))

    diverged_keys = sorted(diverged_keys_union)

    # 2. Station-level error breakdown & internal activations for diverged runs + all fold-3 seeds
    station_diagnostics = []
    S3 = split_alps_by_folds(
        X, y, ref, fold, meta, 3, val_fold_for_test(3),
        cfg["data"].get("max_train_samples"), cfg["seed"] + 3000,
    )
    sc7_col = col_names.index("land:snowclass_7")
    snowclass7_by_fold = {}
    for f in (1, 2, 3, 4, 5):
        m = (fold == f) & (X[:, sc7_col] > 0.5)
        snowclass7_by_fold[str(f)] = {"n_rows": int(m.sum()), "stations": [int(s) for s in np.unique(site[m])]}

    for s in cfg["seeds"]:
        S = split_alps_by_folds(
            X, y, ref, fold, meta, 3, val_fold_for_test(3),
            cfg["data"].get("max_train_samples"), cfg["seed"] + 3000 + s,
        )
        model, mean, std = load_one("smil", cfg, s, device, groups, fold=3)
        model.eval()
        Z = ((S["Xte"] - mean) / std).astype(np.float32)
        mask_full = np.ones((len(Z), len(groups)), dtype=np.float32)
        mask_miss = mask_full.copy()
        mask_miss[:, list(groups).index("optical")] = 0.0
        with torch.no_grad():
            zt = torch.tensor(Z, device=device)
            m_full, lv_full = predict(model, zt, torch.tensor(mask_full, device=device))
            m_miss, lv_miss = predict(model, zt, torch.tensor(mask_miss, device=device))
            h_obs, h_opt, _ = model._h_obs_and_opt(zt, torch.tensor(mask_full, device=device), sample_w=False)
            zcat = torch.cat([h_obs, h_opt], dim=-1)
            mu_r, _ = model.reg(zcat).chunk(2, dim=-1)
            h1_pre = torch.relu(model.fuse(zcat))
            r_mult = torch.nn.functional.softplus(mu_r)
            h1 = h1_pre * r_mult
            # Also evaluate with std[std<=1e-6] patched to 1.0 (diagnostic verification only)
            std_fix = np.where(std <= 1.01e-6, 1.0, std)
            Z_fix = ((S["Xte"] - mean) / std_fix).astype(np.float32)
            m_fix0, _ = predict(model, torch.tensor(Z_fix, device=device), torch.tensor(mask_full, device=device))
            m_fix1, _ = predict(model, torch.tensor(Z_fix, device=device), torch.tensor(mask_miss, device=device))

        m_np = m_full.cpu().numpy()
        sd_np = np.exp(0.5 * lv_full.cpu().numpy())
        err = np.abs(m_np - S["yte"])
        # Largest absolute errors by station (aggregate max & mean err per station)
        st_arr = S["meta_te"]["site"]
        top_stations = []
        for st_id in np.unique(st_arr):
            idx = st_arr == st_id
            top_stations.append({
                "station_id": int(st_id),
                "n_rows": int(idx.sum()),
                "max_abs_err": float(err[idx].max()),
                "mean_abs_err": float(err[idx].mean()),
                "rmse_station": float(np.sqrt(((m_np[idx] - S["yte"][idx]) ** 2).mean())),
                "max_pred": float(m_np[idx].max()),
                "min_sd": float(sd_np[idx].min()),
                "max_abs_z": float(np.abs(Z[idx]).max()),
                "has_snowclass_7": bool((S["Xte"][idx, sc7_col] > 0.5).any()),
            })
        top_stations.sort(key=lambda d: -d["max_abs_err"])
        pos = int((model.obs_idx == sc7_col).nonzero(as_tuple=False).item())
        station_diagnostics.append({
            "test_fold": 3, "seed": s,
            "diverged_gt_3x_med": (3, s) in diverged_keys_union,
            "rmse_full_orig": float(np.sqrt(((m_np - S["yte"]) ** 2).mean())),
            "rmse_miss_orig": float(np.sqrt(((m_miss.cpu().numpy() - S["yte"]) ** 2).mean())),
            "rmse_full_std_fixed": float(np.sqrt(((m_fix0.cpu().numpy() - S["yte"]) ** 2).mean())),
            "rmse_miss_std_fixed": float(np.sqrt(((m_fix1.cpu().numpy() - S["yte"]) ** 2).mean())),
            "w_snowclass7_norm": float(model.enc_obs[0].weight[:, pos].norm().item()),
            "max_abs_z": float(np.abs(Z).max()),
            "max_h_obs": float(h_obs.abs().max().item()),
            "max_softplus_mu_r": float(r_mult.max().item()),
            "max_h1": float(h1.max().item()),
            "max_pred": float(m_np.max()),
            "n_err_gt_5m": int((err > 5.0).sum()),
            "top_5_stations": top_stations[:5],
        })

    # 3. Two-way SMIL reporting: all 25 runs vs excluding diverged runs (n=22)
    two_way = {}
    two_way_csv = []
    for p in cfg["eval"]["cloud_levels"]:
        rs_all = [r for r in smil_rows if abs(r["cloud"] - p) < 1e-9]
        rs_clean = [r for r in rs_all if (r["test_fold"], r["seed"]) not in diverged_keys_union]

        def _summ(rows):
            d = {k: mean_ci([r[k] for r in rows]) for k in ("rmse", "mae", "r2", "ogr", "ci95_coverage")}
            cals = [r.get("calibration") for r in rows if r.get("calibration")]
            if cals:
                d["calibration"] = {k: mean_ci([c[k] for c in cals]) for k in ("nll", "ece_95", "interval_ece", "ci95_coverage")}
            return d

        def _paired_subset(rows_subset):
            keys = sorted({(r["test_fold"], r["seed"]) for r in rows_subset})
            def series(method):
                vals = []
                for f, s in keys:
                    hit = [r for r in task_rows if r["method"] == method and r["test_fold"] == f and r["seed"] == s and abs(r["cloud"] - p) < 1e-9]
                    vals.append(hit[0]["rmse"] if hit else np.nan)
                return vals
            sm, zf, no = series("smil"), series("concat"), series("no_optical")
            return {
                "smil_minus_concat": paired_diff_ci(sm, zf),
                "smil_minus_no_optical": paired_diff_ci(sm, no),
            }

        s_all, s_clean = _summ(rs_all), _summ(rs_clean)
        two_way[str(p)] = {
            "all_25": s_all,
            "excl_diverged_22": s_clean,
            "paired_all_25": _paired_subset(rs_all),
            "paired_excl_diverged_22": _paired_subset(rs_clean),
        }
        for label, s_obj in [("all_25", s_all), ("excl_diverged_22", s_clean)]:
            cal = s_obj.get("calibration") or {}
            two_way_csv.append({
                "subset": label, "n": s_obj["rmse"]["n"], "cloud": float(p),
                "rmse_mean": s_obj["rmse"]["mean"], "rmse_ci95_low": s_obj["rmse"]["ci95_low"],
                "rmse_ci95_high": s_obj["rmse"]["ci95_high"], "rmse_median": s_obj["rmse"]["median"],
                "mae_mean": s_obj["mae"]["mean"], "mae_median": s_obj["mae"]["median"],
                "r2_mean": s_obj["r2"]["mean"], "r2_median": s_obj["r2"]["median"],
                "ogr_mean": s_obj["ogr"]["mean"], "ogr_median": s_obj["ogr"]["median"],
                "ci95_coverage_mean": s_obj["ci95_coverage"]["mean"],
                "ece95_mean": (cal.get("ece_95") or {}).get("mean"),
                "nll_mean": (cal.get("nll") or {}).get("mean"),
                "nll_median": (cal.get("nll") or {}).get("median"),
            })

    diag = {
        "rule": "RMSE > 3 * median across 25 fold x seed runs",
        "diverged_runs_union": [{"test_fold": f, "seed": s} for f, s in diverged_keys],
        "n_diverged": len(diverged_keys),
        "n_total": 25,
        "diverged_by_cloud": diverged_by_cloud,
        "snowclass_7_distribution_by_fold": snowclass7_by_fold,
        "fold3_seed_diagnostics": station_diagnostics,
        "root_cause": {
            "primary_bug": (
                "Standardization bug in src/pipeline.py: std = Xtr.std(0).clip(min=1e-6) on rotation "
                "test=3/val=2 where training folds {1,4,5} have zero snowclass_7 rows (std=0 -> 1e-6). "
                "On fold 3 station 915 (361 rows with snowclass_7=1), Z_20 = (1-0)/1e-6 = 1,000,000."
            ),
            "why_smil_exploded_others_did_not": (
                "SMIL updates theta on half as many outer batches (50% complete split), so Adam weight_decay "
                "only shrinks unused col-20 weights to ~2e-4 (vs ~0.0 for concat/moddrop/no_optical). "
                "Then 2e-4 * 1e6 ~ 200 enters enc_obs, SMIL's multiplicative h1 = relu(fuse(z)) * softplus(r) "
                "amplifies it quadratically into an unbounded F.softplus mean head (predictions 69.8-247.4 m). "
                "On f3/s1, logvar clamped to -6.0 (sd=0.05 m), letting all 361 bad claims pass v_max."
            ),
            "imputation_path_not_trigger": (
                "Explosion occurs identically at cloud=0.0 (full evidence) and cloud=1.0; "
                "not caused by SMIL's prior-reconstruction imputation path."
            ),
            "fix_applied": (
                "One-line fix in src/pipeline.py via fit_scaler(Xtr): std = np.where(s < 1e-6, 1.0, s). "
                "Cached checkpoints were NOT retrained; diagnostic verification confirms patching std[20]=1.0 "
                "reduces all 5 fold-3 SMIL seeds to 0.399-0.411 RMSE at cloud=0.0."
            ),
        },
        "two_way_smil": two_way,
    }
    write_json(out / "smil_diagnosis.json", diag)
    write_csv(out / "smil_two_way.csv", two_way_csv)
    return diag


# ---------------------------------------------------------------------------
# TASK 2: Re-run H2 with moddrop and gradblend (+ SMIL side-by-side)
# ---------------------------------------------------------------------------
def _aggregate_policy_rows(policy_rows):
    h2 = {}
    scenarios = sorted({r["scenario"] for r in policy_rows})
    for scn in scenarios:
        sub = [r for r in policy_rows if r["scenario"] == scn]
        det_keys = sorted({k for r in sub for k in (r.get("detection") or {}).keys()})
        rep_sub = [r for r in sub if r.get("repair_n") and r["repair_n"] > 0]
        h2[scn] = {
            "n": len(sub),
            "PREDICT": mean_ci([r["PREDICT"] for r in sub]),
            "REPAIR": mean_ci([r["REPAIR"] for r in sub]),
            "DEFER": mean_ci([r["DEFER"] for r in sub]),
            "false_admission_rate_gated": mean_ci([r["false_admission_rate_gated"] for r in sub]),
            "false_admission_rate_ungated": mean_ci([r["false_admission_rate_ungated"] for r in sub]),
            "unnecessary_deferral_share_of_deferrals": mean_ci(
                [r["unnecessary_deferral_share_of_deferrals"] for r in sub]),
            "unnecessary_deferral_rate": mean_ci([r["unnecessary_deferral_rate"] for r in sub]),
            "deferral_rate": mean_ci([r["deferral_rate"] for r in sub]),
            "issued_rmse": mean_ci([r["issued_rmse"] for r in sub if r["issued_rmse"] is not None]),
            "issued_ci95_coverage": mean_ci(
                [r["issued_ci95_coverage"] for r in sub if r["issued_ci95_coverage"] is not None]),
            "repair_share_within_tolerance": mean_ci(
                [r["repair_share_within_tolerance"] for r in rep_sub if r.get("repair_share_within_tolerance") is not None]),
            "repair_rmse": mean_ci([r["repair_rmse"] for r in rep_sub if r.get("repair_rmse") is not None]),
            "repair_rmse_ungated": mean_ci([r["repair_rmse_ungated"] for r in rep_sub if r.get("repair_rmse_ungated") is not None]),
            "repair_rmse_clean": mean_ci([r["repair_rmse_clean"] for r in rep_sub if r.get("repair_rmse_clean") is not None]),
            "embed_collapse_blocked": mean_ci([r["embed_collapse_blocked"] for r in sub]),
            "detection": {
                k: mean_ci([r["detection"].get(k) for r in sub if r.get("detection") and r["detection"].get(k) is not None])
                for k in det_keys
            },
        }
    return h2


def eval_h2_for_method(method, cfg, cfg_path, X, y, ref, fold, groups, meta, device="cpu", write_receipts=True):
    out = Path(cfg["out_dir"])
    tol = cfg["system"].get("tolerance", 0.2)
    consist_fpr = cfg["system"].get("optical_consistency_fpr", DEFAULT_CONSISTENCY_FPR)
    embed_fpr = cfg["system"].get("embed_collapse_fpr", DEFAULT_EMBED_COLLAPSE_FPR)
    seeds = list(cfg["seeds"])
    policy_rows = []
    receipts = []
    t0 = time.time()

    for test_fold, val_fold, train_folds in rotations():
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
            thr, q = fit_thresholds(S, model, mean, std, device, groups, tol, consist_fpr, embed_fpr)
            scenarios, actions, reasons = run_gate_scenarios(S, model, mean, std, thr, cfg, seed, device, groups)

            for name, scn in scenarios.items():
                tp = scn["task_performance_issued_claims"]
                pol = scn["policy"]
                rep = pol.get("repair") or {}
                n_tot = S["n_test"]
                policy_rows.append({
                    "test_fold": test_fold, "val_fold": val_fold, "seed": seed,
                    "repair_model": method, "scenario": name,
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
                    "checker": scn.get("checker"),
                    "v_max": thr.v_max, "v_max_quantile": q,
                    "opt_consist_resid_max": thr.opt_consist_resid_max,
                })

            if write_receipts and seed == seeds[0]:
                trace_name = f"h2_{method}_f{test_fold}_s{seed}_trace.npz"
                trace_path = out / trace_name
                receipt_path = out / f"h2_{method}_f{test_fold}_s{seed}_receipt.json"
                write_trace(trace_path, actions, reasons)
                ctx = {
                    "doi": "10.5281/zenodo.13342108",
                    "dataset_sha256": sha256_file(cfg["data"]["path"]),
                    "config_sha256": sha256_file(cfg_path),
                }
                fn = torch_predict_fn(model, device)
                efn = torch_embed_fn(model, device)
                res_clean = run_system(S["Xte"], fn, mean, std, groups, thr, embed_fn=efn)
                claims = build_claims(res_clean, S["meta_te"], range(min(3, S["n_test"])), ctx)
                # Also sample repaired claims from cloud_50
                Xi_c50, _ = inject(S["Xte"], groups, {"cloud": 0.5}, seed + 100 * 6, S["Xtr"].min(0))
                res_c50 = run_system(Xi_c50, fn, mean, std, groups, thr, embed_fn=efn)
                rep_rows = np.flatnonzero(res_c50["action"] == REPAIR)[:2]
                if len(rep_rows):
                    claims += build_claims(res_c50, S["meta_te"], rep_rows, ctx)
                receipt = {
                    "schema": SCHEMA,
                    "config": {"name": cfg["name"], "path": str(cfg_path),
                               "sha256": ctx["config_sha256"], "seed": seed},
                    "dataset": {"source": "alps", "doi": ctx["doi"], "sha256": ctx["dataset_sha256"],
                                "test_fold": test_fold, "val_fold": val_fold, "train_folds": train_folds,
                                "n_train": S["n_train"], "n_val": S["n_val"], "n_test": S["n_test"]},
                    "model": {"method": method, "hidden": cfg["model"]["hidden"], "seed": seed,
                              "repair": f"optical group masked; optical embedding imputed by cached {method} missing-modality path"},
                    "thresholds": {**thr.to_dict(), "v_max_selected_at_quantile": q,
                                   "selected_on": f"validation fold {val_fold}, clean inputs"},
                    "obligations": {"definitions": OBLIGATIONS,
                                    "audited_in": "scenarios.*.policy.obligation_violations_among_issued"},
                    "scenarios": scenarios,
                    "claims_sample": claims,
                    "trace": {"file": trace_name, "n_queries": int(S["n_test"]),
                              "sha256": trace_hash(actions, reasons),
                              "note": "hash covers action and reason arrays only (platform-independent)"},
                    "fold_rotation_rule": "val = ((test - 2) mod 5) + 1",
                }
                write_json(receipt_path, receipt)
                receipts.append({
                    "test_fold": test_fold, "val_fold": val_fold, "seed": seed,
                    "receipt": str(receipt_path), "trace": str(trace_path),
                    "trace_sha256": receipt["trace"]["sha256"],
                })

    print(f"  [H2 {method}] 25 fold x seed runs done in {time.time() - t0:.1f}s")
    return policy_rows, receipts


def run_task2_h2_comparison(cfg, cfg_path, X, y, ref, fold, groups, meta, diverged_keys, device="cpu"):
    out = Path(cfg["out_dir"])
    all_rows = {}
    all_summaries = {}
    all_receipts = {}

    for method in ("moddrop", "gradblend", "smil"):
        rows, receipts = eval_h2_for_method(
            method, cfg, cfg_path, X, y, ref, fold, groups, meta, device=device,
            write_receipts=(method in ("moddrop", "gradblend")),
        )
        all_rows[method] = rows
        all_summaries[method] = _aggregate_policy_rows(rows)
        all_receipts[method] = receipts
        # Per-method policy rows CSV
        flat = []
        for r in rows:
            row = {k: v for k, v in r.items() if k not in ("detection", "checker")}
            for dk, dv in (r.get("detection") or {}).items():
                row[f"det_{dk}"] = dv
            flat.append(row)
        write_csv(out / f"h2_{method}_policy_rows.csv", flat)

    # Also summarize SMIL excluding the diverged fold-3 runs
    div_set = {(d["test_fold"], d["seed"]) for d in diverged_keys}
    smil_clean_rows = [r for r in all_rows["smil"] if (r["test_fold"], r["seed"]) not in div_set]
    all_summaries["smil_excl_diverged"] = _aggregate_policy_rows(smil_clean_rows)

    # Side-by-side CSV across all scenarios & repair paths
    order = (
        ["clean"]
        + [f"cloud_{x}" for x in range(10, 101, 10)]
        + ["sar_fault_20", "silent_optical_30"]
    )
    comp_csv = []
    for method in ("moddrop", "gradblend", "smil", "smil_excl_diverged"):
        summ = all_summaries[method]
        for scn in order:
            if scn not in summ:
                continue
            s = summ[scn]
            det_first = next(iter(s["detection"].values()), None)
            comp_csv.append({
                "repair_path": method, "scenario": scn, "n": s["n"],
                "PREDICT_mean": s["PREDICT"]["mean"], "PREDICT_ci_lo": s["PREDICT"]["ci95_low"], "PREDICT_ci_hi": s["PREDICT"]["ci95_high"],
                "REPAIR_mean": s["REPAIR"]["mean"], "REPAIR_ci_lo": s["REPAIR"]["ci95_low"], "REPAIR_ci_hi": s["REPAIR"]["ci95_high"],
                "DEFER_mean": s["DEFER"]["mean"], "DEFER_ci_lo": s["DEFER"]["ci95_low"], "DEFER_ci_hi": s["DEFER"]["ci95_high"],
                "FA_gated_mean": s["false_admission_rate_gated"]["mean"],
                "FA_gated_ci_lo": s["false_admission_rate_gated"]["ci95_low"],
                "FA_gated_ci_hi": s["false_admission_rate_gated"]["ci95_high"],
                "FA_ungated_mean": s["false_admission_rate_ungated"]["mean"],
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
                "repair_rmse_mean": s["repair_rmse"]["mean"],
                "repair_rmse_median": s["repair_rmse"]["median"],
            })

    write_json(out / "h2_repair_comparison.json", {
        "note": "Re-evaluated from cached 5x5 checkpoints (no retraining). Issued-claim RMSE is on the gated subset only.",
        "summaries": all_summaries,
        "receipts": all_receipts,
    })
    write_csv(out / "h2_repair_comparison.csv", comp_csv)

    # Regenerate master experiments/receipt.json + experiments/trace.npz using moddrop (fold 5, seed 0)
    master_rec = next(r for r in all_receipts["moddrop"] if r["test_fold"] == 5)
    rec_obj = json.loads(Path(master_rec["receipt"]).read_text())
    src_trace = Path(master_rec["trace"])
    dst_trace = Path(cfg["system"]["trace"])
    dst_trace.write_bytes(src_trace.read_bytes())
    rec_obj["trace"]["file"] = dst_trace.name
    write_json(cfg["system"]["receipt"], rec_obj)
    return all_summaries, all_receipts


# ---------------------------------------------------------------------------
# TASK 3: Exact Calibration Table & Paired RMSE Diffs
# ---------------------------------------------------------------------------
def run_task3_calibration_and_paired(cfg, diverged_keys):
    out = Path(cfg["out_dir"])
    raw = json.loads((out / "h1h2_raw.json").read_text())
    task_rows = raw["task_rows"]
    div_set = {(d["test_fold"], d["seed"]) for d in diverged_keys}
    methods = list(cfg["eval"]["methods"])

    # Exact calibration table at cloud = 0.0, 0.5, 1.0
    cal_levels = [0.0, 0.5, 1.0]
    cal_table = {}
    cal_csv = []
    method_specs = [(m, False) for m in methods] + [("smil", True)]
    for m, excl in method_specs:
        label = f"{m}_excl_diverged" if excl else m
        cal_table[label] = {}
        for p in cal_levels:
            sub = [
                r for r in task_rows
                if r["method"] == m and abs(r["cloud"] - p) < 1e-9
                and (not excl or (r["test_fold"], r["seed"]) not in div_set)
            ]
            cals = [r["calibration"] for r in sub if r.get("calibration")]
            entry = {
                "n": len(cals),
                "ece_95": mean_ci([c["ece_95"] for c in cals]),
                "ci95_coverage": mean_ci([c["ci95_coverage"] for c in cals]),
                "nll": mean_ci([c["nll"] for c in cals]),
                "interval_ece": mean_ci([c["interval_ece"] for c in cals]),
                "rmse": mean_ci([r["rmse"] for r in sub]),
                "ogr": mean_ci([r["ogr"] for r in sub]),
            }
            cal_table[label][str(p)] = entry
            cal_csv.append({
                "method": label, "cloud": p, "n": len(cals),
                "ece95_mean": entry["ece_95"]["mean"],
                "ece95_ci_lo": entry["ece_95"]["ci95_low"],
                "ece95_ci_hi": entry["ece_95"]["ci95_high"],
                "ece95_median": entry["ece_95"]["median"],
                "ci95_cov_mean": entry["ci95_coverage"]["mean"],
                "ci95_cov_ci_lo": entry["ci95_coverage"]["ci95_low"],
                "ci95_cov_ci_hi": entry["ci95_coverage"]["ci95_high"],
                "nll_mean": entry["nll"]["mean"],
                "nll_ci_lo": entry["nll"]["ci95_low"],
                "nll_ci_hi": entry["nll"]["ci95_high"],
                "nll_median": entry["nll"]["median"],
                "interval_ece_mean": entry["interval_ece"]["mean"],
                "rmse_mean": entry["rmse"]["mean"],
                "rmse_median": entry["rmse"]["median"],
                "ogr_mean": entry["ogr"]["mean"],
            })

    # Paired RMSE differences with 95% CIs at 0.0, 0.5, 1.0
    pairs = [
        ("moddrop", "no_optical", False),
        ("gradblend", "no_optical", False),
        ("moddrop", "concat", False),
        ("gradblend", "concat", False),
        ("gradblend", "moddrop", False),
        ("smil", "concat", False),
        ("smil", "no_optical", False),
        ("smil", "concat", True),
        ("smil", "no_optical", True),
    ]
    all_keys = sorted({(r["test_fold"], r["seed"]) for r in task_rows})
    paired_out = {}
    paired_csv = []
    for p in cal_levels:
        paired_out[str(p)] = {}
        for a, b, excl in pairs:
            keys = [k for k in all_keys if not excl or k not in div_set]
            def _vec(m):
                out_v = []
                for f, s in keys:
                    hit = [r for r in task_rows if r["method"] == m and r["test_fold"] == f and r["seed"] == s and abs(r["cloud"] - p) < 1e-9]
                    out_v.append(hit[0]["rmse"] if hit else np.nan)
                return out_v
            name = f"{a}_minus_{b}" + ("_excl_diverged" if excl else "")
            d = paired_diff_ci(_vec(a), _vec(b))
            paired_out[str(p)][name] = d
            paired_csv.append({
                "cloud": p, "comparison": name, "n": d["n"],
                "mean_diff": d["mean"], "median_diff": d["median"],
                "ci95_low": d["ci95_low"], "ci95_high": d["ci95_high"],
                "std": d["std"], "excludes_zero": d["excludes_zero"],
                "direction": d["direction"],
            })

    bundle = {"calibration": cal_table, "paired_rmse_diffs": paired_out}
    write_json(out / "h1h2_calibration_and_paired.json", bundle)
    write_csv(out / "h1h2_calibration_table.csv", cal_csv)
    write_csv(out / "h1h2_paired_diffs.csv", paired_csv)
    return bundle


# ---------------------------------------------------------------------------
# TASK 4: Sensitivity Sweeps (deferral cost weight & tolerance on val fold)
# ---------------------------------------------------------------------------
def run_task4_sensitivity(cfg, X, y, ref, fold, groups, meta, method="moddrop", device="cpu"):
    """Sweep defer_weight and tolerance (0.1, 0.2, 0.3 m); v_max refit on val fold only."""
    out = Path(cfg["out_dir"])
    t0 = time.time()
    defer_weights = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    tolerances = [0.1, 0.2, 0.3]
    # Allow quantiles down to 0.10 so conservative weights aren't artificially clipped at 0.50
    qs_sweep = np.linspace(0.10, 1.0, 19)
    consist_fpr = cfg["system"].get("optical_consistency_fpr", DEFAULT_CONSISTENCY_FPR)
    embed_fpr = cfg["system"].get("embed_collapse_fpr", DEFAULT_EMBED_COLLAPSE_FPR)
    cols = group_columns(groups)
    names = list(groups)
    opt_i = names.index("optical")
    seeds = list(cfg["seeds"])

    # Scenarios to report trade-off on (use exact same injection seeds as config/h1h2.yaml)
    scn_specs = [s for s in cfg["system"]["scenarios"]
                 if s["name"] in ("clean", "cloud_50", "cloud_100", "silent_optical_30")]
    scn_index = {s["name"]: i for i, s in enumerate(cfg["system"]["scenarios"])}

    # Accumulate raw sweep records
    sweep_rows = []
    for test_fold, val_fold, _ in rotations():
        assert val_fold != test_fold
        for seed in seeds:
            S = split_alps_by_folds(
                X, y, ref, fold, meta, test_fold, val_fold,
                cfg["data"].get("max_train_samples"), cfg["seed"] + 1000 * test_fold + seed,
            )
            model, mean, std = load_one(method, cfg, seed, device, groups, fold=test_fold)
            model.eval()
            fn = torch_predict_fn(model, device)
            efn = torch_embed_fn(model, device)

            # Fixed val-fitted checks independent of (defer_weight, tolerance)
            sar_lo, sar_hi = fit_sar_limits(S["Xtr"], cols["sar"])
            consist = fit_optical_consistency(S["Xtr"], S["Xva"], groups, fpr_target=consist_fpr)
            emb_std, emb_er = fit_embed_thresholds_on_val(model, mean, std, S["Xva"], groups, device, embed_fpr)
            thr_base = Thresholds(
                v_max=1.0, sar_lo=sar_lo, sar_hi=sar_hi, tolerance=0.2,
                embed_min_dim_std=emb_std, embed_min_eff_rank=emb_er,
                embed_collapse_fpr_target=embed_fpr, **consist,
            )

            # Validation predictions (clean) — computed ONCE per fold-seed
            ev, sv = run_ungated(S["Xva"], fn, mean, std, groups)
            lo_v = np.clip(ev - Z95 * sv, 0, None)
            w_va = (ev + Z95 * sv) - lo_v
            err_va = ev - S["yva"]

            # Test predictions per scenario — computed ONCE per fold-seed
            Xte, yte = S["Xte"], S["yte"]
            clean_est, _ = run_ungated(Xte, fn, mean, std, groups)
            train_min = S["Xtr"].min(0)
            pre = {}
            for spec in scn_specs:
                sname = spec["name"]
                inj = {k: v for k, v in spec.items() if k != "name"}
                idx_s = scn_index[sname]
                Xi, flags = inject(Xte, groups, inj, seed + 100 * (idx_s + 1), train_min) if inj else (Xte, {})
                ung, _ = run_ungated(Xi, fn, mean, std, groups)
                d_missing = optical_degradation(Xi, cols["optical"])
                inconsistent = optical_inconsistent(Xi, thr_base).astype(np.uint8)
                d = np.maximum(d_missing, inconsistent).astype(np.uint8)
                sar_ok = sar_valid(Xi, cols["sar"], thr_base)
                act0, reason0 = initial_action(d, sar_ok)
                Z = standardize(Xi, mean, std)
                mask = np.ones((len(Xi), len(names)), dtype=np.float32)
                mask[act0 == REPAIR, opt_i] = 0.0
                run = act0 != DEFER
                est = np.full(len(Xi), np.nan)
                sd = np.full(len(Xi), np.nan)
                if run.any():
                    m_out, s_out = fn(Z[run], mask[run])
                    est[run], sd[run] = np.clip(m_out, 0, None), s_out
                lower = np.clip(est - Z95 * sd, 0, None)
                upper = est + Z95 * sd
                width = upper - lower
                # A1 embed collapse on repair candidates (independent of v_max)
                collapsed = np.zeros(len(Xi), dtype=bool)
                rep_idx = np.flatnonzero(act0 == REPAIR)
                if len(rep_idx):
                    emb = efn(Z[rep_idx], mask[rep_idx])
                    if "optical" in emb:
                        from .checker import embedding_collapsed
                        collapsed[rep_idx] = embedding_collapsed(emb["optical"], thr_base)
                pre[sname] = dict(
                    act0=act0, reason0=reason0, run=run, est=est, lower=lower, upper=upper,
                    width=width, collapsed=collapsed, ung=ung,
                    abs_err=np.abs(est - yte), abs_clean_err=np.abs(clean_est - yte),
                    abs_ung_err=np.abs(ung - yte),
                )

            # Evaluate all (tol, defer_weight) pairs cheaply!
            for tol in tolerances:
                for dw in defer_weights:
                    v_max, q = select_vmax(w_va, err_va, tol, quantiles=qs_sweep, defer_weight=dw)
                    for sname, pr in pre.items():
                        width_ok = np.where(pr["run"], pr["width"] <= v_max, True)
                        act, reason = apply_interval_check(pr["act0"], pr["reason0"], width_ok)
                        act, reason = apply_embed_collapse_check(act, reason, pr["collapsed"])
                        issued = act != DEFER
                        deferred = ~issued
                        wrong = issued & (pr["abs_err"] > tol)
                        unnec = deferred & (pr["abs_clean_err"] <= tol)
                        n_iss = int(issued.sum())
                        n_def = int(deferred.sum())
                        if n_iss > 0:
                            iss_err = pr["est"][issued] - yte[issued]
                            iss_rmse = float(np.sqrt((iss_err ** 2).mean()))
                            iss_cov = float((np.abs(iss_err) <= (pr["upper"][issued] - pr["est"][issued])).mean())
                        else:
                            iss_rmse, iss_cov = None, None
                        sweep_rows.append({
                            "test_fold": test_fold, "val_fold": val_fold, "seed": seed,
                            "repair_model": method, "scenario": sname,
                            "tolerance": float(tol), "defer_weight": float(dw),
                            "v_max": float(v_max), "v_max_q": float(q),
                            "deferral_rate": float(deferred.mean()),
                            "false_admission_rate_gated": float(wrong.sum() / max(n_iss, 1)),
                            "false_admission_rate_ungated": float((pr["abs_ung_err"] > tol).mean()),
                            "unnecessary_deferral_share_of_deferrals": float(unnec.sum() / max(n_def, 1)),
                            "unnecessary_deferral_rate": float(unnec.mean()),
                            "issued_rmse": iss_rmse,
                            "issued_ci95_coverage": iss_cov,
                        })

    # Aggregate over 25 fold x seed runs per (scenario, tolerance, defer_weight)
    grid_summary = []
    for sname in [s["name"] for s in scn_specs]:
        for tol in tolerances:
            for dw in defer_weights:
                sub = [r for r in sweep_rows
                       if r["scenario"] == sname and r["tolerance"] == tol and r["defer_weight"] == dw]
                entry = {
                    "scenario": sname, "tolerance": tol, "defer_weight": dw, "n": len(sub),
                    "v_max_mean": mean_ci([r["v_max"] for r in sub])["mean"],
                    "v_max_q_mean": mean_ci([r["v_max_q"] for r in sub])["mean"],
                    "FA_gated_mean": mean_ci([r["false_admission_rate_gated"] for r in sub])["mean"],
                    "FA_gated_ci_lo": mean_ci([r["false_admission_rate_gated"] for r in sub])["ci95_low"],
                    "FA_gated_ci_hi": mean_ci([r["false_admission_rate_gated"] for r in sub])["ci95_high"],
                    "FA_ungated_mean": mean_ci([r["false_admission_rate_ungated"] for r in sub])["mean"],
                    "unnec_defer_share_mean": mean_ci([r["unnecessary_deferral_share_of_deferrals"] for r in sub])["mean"],
                    "unnec_defer_share_ci_lo": mean_ci([r["unnecessary_deferral_share_of_deferrals"] for r in sub])["ci95_low"],
                    "unnec_defer_share_ci_hi": mean_ci([r["unnecessary_deferral_share_of_deferrals"] for r in sub])["ci95_high"],
                    "unnec_defer_rate_mean": mean_ci([r["unnecessary_deferral_rate"] for r in sub])["mean"],
                    "defer_rate_mean": mean_ci([r["deferral_rate"] for r in sub])["mean"],
                    "defer_rate_ci_lo": mean_ci([r["deferral_rate"] for r in sub])["ci95_low"],
                    "defer_rate_ci_hi": mean_ci([r["deferral_rate"] for r in sub])["ci95_high"],
                    "issued_rmse_mean": mean_ci([r["issued_rmse"] for r in sub if r["issued_rmse"] is not None])["mean"],
                    "issued_ci95_cov_mean": mean_ci([r["issued_ci95_coverage"] for r in sub if r["issued_ci95_coverage"] is not None])["mean"],
                }
                grid_summary.append(entry)

    dw_slice = [r for r in grid_summary if r["tolerance"] == 0.2]
    tol_slice = [r for r in grid_summary if r["defer_weight"] == 0.5]

    write_json(out / "sensitivity_sweeps.json", {
        "repair_model": method,
        "quantiles_grid": qs_sweep.tolist(),
        "defer_weights": defer_weights,
        "tolerances_m": tolerances,
        "val_only_note": "v_max refit on each rotation's validation fold only; never tuned on test fold",
        "defer_weight_sweep_tol_0p2": dw_slice,
        "tolerance_sweep_dw_0p5": tol_slice,
        "full_grid": grid_summary,
    })
    write_csv(out / "sensitivity_defer_weight.csv", dw_slice)
    write_csv(out / "sensitivity_tolerance.csv", tol_slice)
    write_csv(out / "sensitivity_grid.csv", grid_summary)
    print(f"  [Sensitivity] 5x5 x {len(tolerances)}x{len(defer_weights)} done in {time.time() - t0:.1f}s")
    return {"defer_weight_sweep": dw_slice, "tolerance_sweep": tol_slice, "full_grid": grid_summary}


def run_all_followup(cfg_path="config/h1h2.yaml", device="cpu"):
    t0 = time.time()
    cfg, _ = _load_h1h2_cfg_and_smil(cfg_path)
    torch.set_num_threads(cfg.get("threads", 4))
    X, y, ref, fold, site, groups, meta = load_alps(cfg["data"]["path"])

    print("=== TASK 1: SMIL Diagnosis ===")
    diag = diagnose_smil(cfg, X, y, ref, fold, site, groups, meta, device=device)

    print("\n=== TASK 2: H2 Re-run with moddrop, gradblend, and smil (cached checkpoints) ===")
    h2_summ, h2_rec = run_task2_h2_comparison(
        cfg, cfg_path, X, y, ref, fold, groups, meta, diag["diverged_runs_union"], device=device,
    )

    print("\n=== TASK 3: Exact Calibration Table & Paired RMSE Diffs ===")
    cal_paired = run_task3_calibration_and_paired(cfg, diag["diverged_runs_union"])

    print("\n=== TASK 4: Sensitivity Sweeps (defer_weight & tolerance) ===")
    sens = run_task4_sensitivity(cfg, X, y, ref, fold, groups, meta, method="moddrop", device=device)

    compute = {
        "wall_seconds": round(time.time() - t0, 1),
        "peak_rss_mb": _peak_rss_mb(),
        "threads": cfg.get("threads", 4),
        "device": device,
        "retrained_models": 0,
    }
    write_json(Path(cfg["out_dir"]) / "followup_compute.json", compute)
    print("\n=== Follow-up complete ===", compute)
    return {"diagnosis": diag, "h2": h2_summ, "cal_paired": cal_paired, "sensitivity": sens, "compute": compute}
