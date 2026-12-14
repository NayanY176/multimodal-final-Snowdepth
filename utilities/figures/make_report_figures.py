#!/usr/bin/env python3
"""Generate final report tables (`experiments/report_tables.md`) and poster-legible
figures (`experiments/figures/*.{png,pdf}`) directly from saved 5x5 JSON artifacts.

Usage:
  MPLCONFIGDIR=.mplconfig python utilities/figures/make_report_figures.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.calibration import mean_ci

# Consistent Okabe-Ito colorblind-safe palette
C = {
    "concat": "#0072B2",
    "moddrop": "#009E73",
    "gradblend": "#56B4E9",
    "no_optical": "#4D4D4D",
    "smil": "#D55E00",
    "smil_patched": "#E69F00",
    "gated": "#009E73",
    "ungated": "#CC79A7",
    "real": "#D55E00",
    "oracle": "#0072B2",
    "clean": "#009E73",
    "cloud_50": "#0072B2",
    "silent_optical_30": "#D55E00",
}

METHOD_LABEL = {
    "concat": "Concatenation (zero-fill)",
    "moddrop": "Modality dropout (moddrop)",
    "gradblend": "Gradient blending (gradblend)",
    "no_optical": "No optical (SAR + terrain + season)",
    "smil_excl": "SMIL (excl. 3 diverged, n=22)",
    "smil_patched": "SMIL (patched scaler, n=25)",
}


def set_poster_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 13,
        "legend.fontsize": 10.5,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "-",
        "grid.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    })


def save_fig(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print(f"wrote {p}")
    plt.close(fig)


def fmt_ci(d: dict, digits: int = 4, pct: bool = False) -> str:
    if d is None or d.get("mean") is None:
        return "—"
    s = 100.0 if pct else 1.0
    m, lo, hi = d["mean"] * s, d["ci95_low"] * s, d["ci95_high"] * s
    u = "%" if pct else ""
    return f"{m:.{digits}f}{u} [{lo:.{digits}f}, {hi:.{digits}f}]"


def build_h1_stats(raw_rows: list, div_set: set):
    methods = ["concat", "moddrop", "gradblend", "no_optical", "smil", "smil_excl_diverged"]
    clouds = sorted({float(r["cloud"]) for r in raw_rows})
    out = {m: {} for m in methods}
    for m in methods:
        src_m = "smil" if m == "smil_excl_diverged" else m
        excl = m == "smil_excl_diverged"
        for p in clouds:
            sub = [
                r for r in raw_rows
                if r["method"] == src_m and abs(float(r["cloud"]) - p) < 1e-9
                and (not excl or (r["test_fold"], r["seed"]) not in div_set)
            ]
            out[m][p] = {
                k: mean_ci([r[k] for r in sub])
                for k in ("rmse", "mae", "r2", "ogr", "ci95_coverage")
            }
    return out, clouds


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig1_rmse_vs_optical_loss(h1: dict, clouds: list, smil_patched: dict, out_dir: Path):
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    xs = [c * 100 for c in clouds]

    order = [
        ("concat", "concat", "o", "-"),
        ("moddrop", "moddrop", "s", "-"),
        ("gradblend", "gradblend", "^", "-"),
        ("no_optical", "no_optical", "D", "--"),
        ("smil_excl_diverged", "smil", "v", "-."),
    ]
    for key, ckey, marker, ls in order:
        means = [h1[key][p]["rmse"]["mean"] for p in clouds]
        los = [h1[key][p]["rmse"]["ci95_low"] for p in clouds]
        his = [h1[key][p]["rmse"]["ci95_high"] for p in clouds]
        lbl = METHOD_LABEL["smil_excl" if key == "smil_excl_diverged" else key]
        ax.plot(xs, means, marker=marker, markersize=5.5, lw=2.3, ls=ls, color=C[ckey], label=lbl)
        ax.fill_between(xs, los, his, color=C[ckey], alpha=0.14)

    # Overlay SMIL patched-scaler (n=25) at 0, 50, 100%
    px = [0, 50, 100]
    pm = [smil_patched["variants"][str(p / 100.0)]["all_25_patched_scaler"]["rmse"]["mean"] for p in px]
    plo = [smil_patched["variants"][str(p / 100.0)]["all_25_patched_scaler"]["rmse"]["ci95_low"] for p in px]
    phi = [smil_patched["variants"][str(p / 100.0)]["all_25_patched_scaler"]["rmse"]["ci95_high"] for p in px]
    ax.errorbar(
        px, pm,
        yerr=[np.array(pm) - np.array(plo), np.array(phi) - np.array(pm)],
        fmt="P", markersize=8, capsize=4, lw=1.8, color=C["smil_patched"],
        label=METHOD_LABEL["smil_patched"], zorder=6,
    )

    ax.set_xlabel("Optical group missing fraction (%)")
    ax.set_ylabel("Full-population RMSE (m)")
    ax.set_title("H1: Full-population RMSE vs. optical loss (5 folds × 5 seeds, 95% CI)")
    ax.set_xlim(-3, 103)
    ax.set_xticks(range(0, 101, 10))
    ax.set_ylim(0.365, 0.525)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", loc="upper left")
    ax.text(
        0.99, 0.03,
        "Note: Unpatched SMIL all-25 mean RMSE is 1.30–1.34 m (3 fold-3 runs diverged;\n"
        "zero-variance snowclass_7 scaling bug). Patched scaler fixes all 25 runs.",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, color="#444444",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F8F8", edgecolor="#CCCCCC"),
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_rmse_vs_optical_loss")


def fig2_coverage_and_fa_vs_cloud(h2_comp: dict, h1: dict, clouds: list, out_dir: Path):
    md = h2_comp["summaries"]["moddrop"]
    scn_keys = ["clean"] + [f"cloud_{x}" for x in range(10, 101, 10)]
    xs = [0] + list(range(10, 101, 10))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))

    # Left: 95% interval coverage (gated issued vs ungated full-pop moddrop)
    g_cov = [100 * md[k]["issued_ci95_coverage"]["mean"] for k in scn_keys]
    g_lo = [100 * md[k]["issued_ci95_coverage"]["ci95_low"] for k in scn_keys]
    g_hi = [100 * md[k]["issued_ci95_coverage"]["ci95_high"] for k in scn_keys]
    u_cov = [100 * h1["moddrop"][p]["ci95_coverage"]["mean"] for p in clouds]
    u_lo = [100 * h1["moddrop"][p]["ci95_coverage"]["ci95_low"] for p in clouds]
    u_hi = [100 * h1["moddrop"][p]["ci95_coverage"]["ci95_high"] for p in clouds]

    ax1.plot(xs, g_cov, "o-", lw=2.3, ms=5.5, color=C["gated"], label="Gated (issued claims)")
    ax1.fill_between(xs, g_lo, g_hi, color=C["gated"], alpha=0.16)
    ax1.plot(xs, u_cov, "s--", lw=2.3, ms=5.5, color=C["ungated"], label="Ungated (all queries)")
    ax1.fill_between(xs, u_lo, u_hi, color=C["ungated"], alpha=0.16)
    ax1.axhline(95.0, color="#333333", ls=":", lw=1.5, label="Nominal 95% target")
    ax1.set_xlabel("Optical group missing fraction (%)")
    ax1.set_ylabel("95% prediction interval coverage (%)")
    ax1.set_title("(a) 95% Interval coverage vs. optical loss")
    ax1.set_xlim(-3, 103)
    ax1.set_xticks(range(0, 101, 20))
    ax1.set_ylim(93.5, 98.0)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower left")

    # Right: False admission rate (gated vs ungated)
    fa_g = [100 * md[k]["false_admission_rate_gated"]["mean"] for k in scn_keys]
    fa_g_lo = [100 * md[k]["false_admission_rate_gated"]["ci95_low"] for k in scn_keys]
    fa_g_hi = [100 * md[k]["false_admission_rate_gated"]["ci95_high"] for k in scn_keys]
    fa_u = [100 * md[k]["false_admission_rate_ungated"]["mean"] for k in scn_keys]
    fa_u_lo = [100 * md[k]["false_admission_rate_ungated"]["ci95_low"] for k in scn_keys]
    fa_u_hi = [100 * md[k]["false_admission_rate_ungated"]["ci95_high"] for k in scn_keys]

    ax2.plot(xs, fa_g, "o-", lw=2.3, ms=5.5, color=C["gated"], label="Gated (moddrop repair)")
    ax2.fill_between(xs, fa_g_lo, fa_g_hi, color=C["gated"], alpha=0.16)
    ax2.plot(xs, fa_u, "s--", lw=2.3, ms=5.5, color=C["ungated"], label="Ungated (no checker/gate)")
    ax2.fill_between(xs, fa_u_lo, fa_u_hi, color=C["ungated"], alpha=0.16)
    ax2.set_xlabel("Optical group missing fraction (%)")
    ax2.set_ylabel("False admission rate, |err| > 0.2 m (%)")
    ax2.set_title("(b) False admission vs. optical loss")
    ax2.set_xlim(-3, 103)
    ax2.set_xticks(range(0, 101, 20))
    ax2.set_ylim(0, 35)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="center right")

    fig.suptitle("H2: Gated vs. ungated performance across optical loss (moddrop, 5×5, 95% CI)", y=1.02, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_coverage_and_fa_vs_cloud")


def fig3_fa_vs_defer_tradeoff(sens: dict, out_dir: Path):
    rows = sens["defer_weight_sweep_tol_0p2"]
    fig, ax = plt.subplots(figsize=(7.8, 5.0))

    scn_meta = [
        ("clean", "Clean inputs", "o", C["clean"]),
        ("cloud_50", "50% cloud", "s", C["cloud_50"]),
        ("silent_optical_30", "30% silent optical", "^", C["silent_optical_30"]),
    ]
    for scn, label, marker, color in scn_meta:
        sub = sorted([r for r in rows if r["scenario"] == scn], key=lambda r: r["defer_rate_mean"])
        xs = np.array([100 * r["defer_rate_mean"] for r in sub])
        xerr = np.array([
            [100 * (r["defer_rate_mean"] - r["defer_rate_ci_lo"]) for r in sub],
            [100 * (r["defer_rate_ci_hi"] - r["defer_rate_mean"]) for r in sub],
        ])
        ys = np.array([100 * r["FA_gated_mean"] for r in sub])
        yerr = np.array([
            [100 * (r["FA_gated_mean"] - r["FA_gated_ci_lo"]) for r in sub],
            [100 * (r["FA_gated_ci_hi"] - r["FA_gated_mean"]) for r in sub],
        ])
        ax.errorbar(xs, ys, xerr=xerr, yerr=yerr, fmt=f"{marker}-", lw=2.2, ms=6.5, capsize=3.5, color=color, label=label)

        # Highlight operating point defer_weight = 0.5
        op = next(r for r in sub if abs(r["defer_weight"] - 0.5) < 1e-9)
        ox, oy = 100 * op["defer_rate_mean"], 100 * op["FA_gated_mean"]
        ax.scatter([ox], [oy], s=170, marker="*", color="black", zorder=10)
        if scn == "clean":
            ax.annotate(
                f"dw = 0.5 (main)\n({ox:.1f}% defer, {oy:.2f}% FA)",
                xy=(ox, oy), xytext=(ox - 12.5, oy - 2.3),
                fontsize=9.5, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFDE7", edgecolor="#BBBBBB"),
            )
        elif scn == "silent_optical_30":
            ax.annotate(
                f"dw = 0.5\n({ox:.1f}%, {oy:.2f}%)",
                xy=(ox, oy), xytext=(ox + 2.8, oy + 2.0),
                fontsize=9.5, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFDE7", edgecolor="#BBBBBB"),
            )

    # Annotate sweep direction on clean curve
    clean_sub = sorted([r for r in rows if r["scenario"] == "clean"], key=lambda r: r["defer_weight"])
    ax.annotate("dw = 0.10\n(conservative)", xy=(100 * clean_sub[0]["defer_rate_mean"], 100 * clean_sub[0]["FA_gated_mean"]),
                xytext=(49.5, 4.2), fontsize=9, color="#333333",
                arrowprops=dict(arrowstyle="->", color="#666666", lw=1.0))
    ax.annotate("dw = 2.00\n(permissive)", xy=(100 * clean_sub[-1]["defer_rate_mean"], 100 * clean_sub[-1]["FA_gated_mean"]),
                xytext=(18.5, 11.2), fontsize=9.5, color="#333333",
                arrowprops=dict(arrowstyle="->", color="#666666", lw=1.0))

    ax.set_xlabel("Deferral rate (%)")
    ax.set_ylabel("Gated false admission rate, |err| > 0.2 m (%)")
    ax.set_title("Deferral-weight sensitivity trade-off (moddrop, tol = 0.2 m, val-only v_max)")
    ax.set_xlim(17, 56)
    ax.set_ylim(0, 21.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper right")
    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_fa_vs_defer_tradeoff")


def fig4_silent_optical_real_vs_oracle(oracle_data: dict, out_dir: Path):
    r = oracle_data["real_checker"]["silent_optical_30"]
    o = oracle_data["oracle_non_deployable"]["silent_optical_30"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.7), gridspec_kw={"width_ratios": [2.2, 1.0]})

    # Left: Percentage metrics
    metrics = [
        ("Gated FA\n(%)", "false_admission_rate_gated"),
        ("95% CI cov\n(%)", "issued_ci95_coverage"),
        ("Detection\n(%)", "detection"),
        ("Defer rate\n(%)", "deferral_rate"),
        ("Repair ok\n(%)", "repair_share_within_tolerance"),
    ]
    r_vals, r_lo, r_hi = [], [], []
    o_vals, o_lo, o_hi = [], [], []
    for _, key in metrics:
        rd = r["detection"]["silent_optical"] if key == "detection" else r[key]
        od = o["detection"]["silent_optical"] if key == "detection" else o[key]
        r_vals.append(100 * rd["mean"])
        r_lo.append(100 * (rd["mean"] - rd["ci95_low"]))
        r_hi.append(100 * (rd["ci95_high"] - rd["mean"]))
        o_vals.append(100 * od["mean"])
        o_lo.append(100 * (od["mean"] - od["ci95_low"]))
        o_hi.append(100 * (od["ci95_high"] - od["mean"]))

    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax1.bar(x - w / 2, r_vals, w, yerr=[r_lo, r_hi], capsize=3.5,
                 color=C["real"], label="Real checker (deployable)")
    b2 = ax1.bar(x + w / 2, o_vals, w, yerr=[o_lo, o_hi], capsize=3.5,
                 color=C["oracle"], label="Oracle checker (NON-DEPLOYABLE upper bound)")

    for bar, v in zip(b1, r_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    for bar, v in zip(b2, o_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics])
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 115)
    ax1.set_title("(a) Policy & detection metrics", pad=26)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper center",
               bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=9.5)

    # Right: Issued-claim RMSE (gated subset only)
    rmse_vals = [r["issued_rmse"]["mean"], o["issued_rmse"]["mean"]]
    rmse_err = [
        [r["issued_rmse"]["mean"] - r["issued_rmse"]["ci95_low"], o["issued_rmse"]["mean"] - o["issued_rmse"]["ci95_low"]],
        [r["issued_rmse"]["ci95_high"] - r["issued_rmse"]["mean"], o["issued_rmse"]["ci95_high"] - o["issued_rmse"]["mean"]],
    ]
    xr = np.arange(2)
    bars = ax2.bar(xr, rmse_vals, width=0.52, yerr=rmse_err, capsize=4, color=[C["real"], C["oracle"]])
    for bar, v in zip(bars, rmse_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f} m", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(["Real checker\n(deployable)", "Oracle\n(NON-DEPLOYABLE)"])
    ax2.set_ylabel("Issued-claim RMSE (m)\n(gated subset only)")
    ax2.set_ylim(0, 0.27)
    ax2.set_title("(b) Issued-claim RMSE")

    gap = oracle_data["silent_optical_30_gap_analysis"]
    fig.suptitle(
        f"silent_optical_30: Real checker vs. NON-DEPLOYABLE oracle (moddrop, 5×5, 95% CI)\n"
        f"Missed detection = {gap['gap_missed_detection_pp']:.2f} pp ({gap['share_total_FA_from_missed_detection']*100:.1f}% of silent FA); "
        f"post-repair residual = {gap['oracle_FA_gated']*100:.2f}% ({gap['share_total_FA_remaining_after_perfect_repair']*100:.1f}%)",
        y=1.04, fontsize=12.5, fontweight="bold",
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_silent_optical_real_vs_oracle")


# ---------------------------------------------------------------------------
# Consolidated Report Tables Markdown
# ---------------------------------------------------------------------------
def write_report_tables(
    h1: dict, clouds: list, cal_paired: dict, smil_patched: dict,
    h2_comp: dict, sens: dict, oracle_data: dict, out_path: Path,
):
    L = []
    L.append("# Consolidated Report Tables (5 Folds × 5 Seeds, Alps)")
    L.append("")
    L.append("All results use the 125 cached 5×5 checkpoints (`config/h1h2.yaml`, tolerance = `0.2 m`, `defer_weight = 0.5`, fold rotation `val = ((test - 2) mod 5) + 1`, all thresholds refit on the validation fold only). Final deployable repair path is **`moddrop`** (`gradblend` is statistically tied).")
    L.append("")

    # 1. H1 RMSE across all cloud levels 0% and 10-100%
    L.append("## 1. H1 Full-Population RMSE vs. Optical Loss (0% and 10%–100%)")
    L.append("")
    L.append("Mean [95% CI] / median RMSE (m) over 25 fold×seed runs (`smil_excl_diverged` has `n=22`; `smil_patched` applies inference-time `std[col 20] = 1.0` on all `n=25` runs at 0/50/100%).")
    L.append("")
    L.append("| Cloud | concat | moddrop | gradblend | no_optical | smil (all 25, unpatched) | smil (excl. 3 div., n=22) | smil (patched scaler, n=25) |")
    L.append("|---:|---|---|---|---|---|---|---|")
    for p in clouds:
        def cell(m):
            d = h1[m][p]["rmse"]
            return f"{d['mean']:.4f} [{d['ci95_low']:.4f}, {d['ci95_high']:.4f}] / {d['median']:.4f}"
        if str(p) in smil_patched["variants"]:
            sp = smil_patched["variants"][str(p)]["all_25_patched_scaler"]["rmse"]
            sp_s = f"{sp['mean']:.4f} [{sp['ci95_low']:.4f}, {sp['ci95_high']:.4f}] / {sp['median']:.4f}"
        else:
            sp_s = "—"
        L.append(f"| {int(round(p*100))}% | {cell('concat')} | {cell('moddrop')} | {cell('gradblend')} | {cell('no_optical')} | {cell('smil')} | {cell('smil_excl_diverged')} | {sp_s} |")
    L.append("")

    # 2. H1 MAE, R2, and OGR at 0%, 50%, 100% (plus all clouds MAE/R2 summary)
    L.append("## 2. H1 MAE, R², and OGR per Method (0%, 50%, 100% Optical Loss)")
    L.append("")
    L.append("| Method | n | Cloud | MAE mean [95% CI] / med | R² mean [95% CI] / med | OGR mean [95% CI] / med |")
    L.append("|---|---:|---:|---|---|---|")
    for m_label, src, is_pat in [
        ("concat", "concat", False),
        ("moddrop", "moddrop", False),
        ("gradblend", "gradblend", False),
        ("no_optical", "no_optical", False),
        ("smil (all 25, unpatched)", "smil", False),
        ("smil (excl. 3 div.)", "smil_excl_diverged", False),
        ("smil (patched scaler)", "all_25_patched_scaler", True),
    ]:
        for p in (0.0, 0.5, 1.0):
            d = smil_patched["variants"][str(p)][src] if is_pat else h1[src][p]
            n = d["rmse"]["n"]
            mae_s = f"{d['mae']['mean']:.4f} [{d['mae']['ci95_low']:.4f}, {d['mae']['ci95_high']:.4f}] / {d['mae']['median']:.4f}"
            r2_s = f"{d['r2']['mean']:.4f} [{d['r2']['ci95_low']:.4f}, {d['r2']['ci95_high']:.4f}] / {d['r2']['median']:.4f}"
            ogr_s = f"{d['ogr']['mean']:.3f} [{d['ogr']['ci95_low']:.3f}, {d['ogr']['ci95_high']:.3f}] / {d['ogr']['median']:.3f}"
            L.append(f"| {m_label} | {n} | {int(p*100)}% | {mae_s} | {r2_s} | {ogr_s} |")
    L.append("")

    # 3. Exact Calibration Table
    L.append("## 3. Exact Calibration Table (0%, 50%, 100% Optical Loss)")
    L.append("")
    L.append("| Method | n | Cloud | ECE₉₅ mean [95% CI] | 95% Coverage mean [95% CI] | NLL mean (median) |")
    L.append("|---|---:|---:|---|---|---|")
    cal = cal_paired["calibration"]
    for label, key, is_pat in [
        ("concat", "concat", False),
        ("moddrop", "moddrop", False),
        ("gradblend", "gradblend", False),
        ("no_optical", "no_optical", False),
        ("smil (all 25, unpatched)", "smil", False),
        ("smil (excl. 3 div.)", "smil_excl_diverged", False),
        ("smil (patched scaler)", "all_25_patched_scaler", True),
    ]:
        for p in (0.0, 0.5, 1.0):
            if is_pat:
                c = smil_patched["variants"][str(p)][key]["calibration"]
                n = smil_patched["variants"][str(p)][key]["rmse"]["n"]
            else:
                c = cal[key][str(p)]
                n = c["n"]
            ece_s = fmt_ci(c["ece_95"], 4)
            cov_s = fmt_ci(c["ci95_coverage"], 4)
            nll_s = f"{c['nll']['mean']:.4f} ({c['nll']['median']:.4f})"
            L.append(f"| {label} | {n} | {int(p*100)}% | {ece_s} | {cov_s} | {nll_s} |")
    L.append("")

    # 4. Paired RMSE Differences at 50% Optical Loss
    L.append("## 4. Paired RMSE Differences at 50% Optical Loss (Negative = First Method Better)")
    L.append("")
    L.append("| Comparison | n | Mean diff (m) | 95% CI | Median diff (m) | Excludes 0? |")
    L.append("|---|---:|---:|---|---:|:---:|")
    p50 = cal_paired["paired_rmse_diffs"]["0.5"]
    for name in (
        "moddrop_minus_no_optical", "gradblend_minus_no_optical",
        "moddrop_minus_concat", "gradblend_minus_concat", "gradblend_minus_moddrop",
        "smil_minus_concat", "smil_minus_no_optical",
        "smil_minus_concat_excl_diverged", "smil_minus_no_optical_excl_diverged",
    ):
        d = p50[name]
        L.append(f"| `{name}` | {d['n']} | {d['mean']:+.4f} | [{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}] | {d['median']:+.4f} | {'Yes' if d['excludes_zero'] else 'No'} |")
    # Add SMIL patched-scaler paired diffs at 50% loss
    sp50 = smil_patched["paired_rmse_diffs"]["0.5"]["all_25_patched_scaler"]
    for other in ("no_optical", "concat", "moddrop"):
        d = sp50[f"vs_{other}"]
        L.append(f"| `smil_patched_minus_{other}` | {d['n']} | {d['mean']:+.4f} | [{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}] | {d['median']:+.4f} | {'Yes' if d['excludes_zero'] else 'No'} |")
    L.append("")

    # 5. H2 Main Table (moddrop, gradblend, smil)
    L.append("## 5. H2 Gate Performance by Repair Path (`moddrop` Final, `gradblend`, `smil` Comparison)")
    L.append("")
    L.append("Tolerance = `0.2 m`, `defer_weight = 0.5`. **Issued-claim RMSE is over the gated subset only** (not comparable to full-population RMSE).")
    L.append("")
    L.append("| Scenario | Repair path | n | P / R / D | FA gated [95% CI] | FA ungated | Unnec. defer share | Defer % [95% CI] | Issued RMSE mean / med | Cov₉₅ | Det | Repair ok |")
    L.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    key_scns = ["clean", "cloud_20", "cloud_50", "cloud_80", "cloud_100", "sar_fault_20", "silent_optical_30"]
    for scn in key_scns:
        for m in ("moddrop", "gradblend", "smil", "smil_excl_diverged"):
            s = h2_comp["summaries"][m][scn]
            prd = f"{s['PREDICT']['mean']:.0f} / {s['REPAIR']['mean']:.0f} / {s['DEFER']['mean']:.0f}"
            det_d = next(iter(s["detection"].values()), None)
            det_s = f"{det_d['mean']*100:.2f}%" if det_d else "—"
            rep_s = f"{s['repair_share_within_tolerance']['mean']*100:.2f}%" if s["repair_share_within_tolerance"]["mean"] is not None else "—"
            L.append(
                f"| {scn} | {m} | {s['n']} | {prd} | {fmt_ci(s['false_admission_rate_gated'], 2, pct=True)} | "
                f"{s['false_admission_rate_ungated']['mean']*100:.2f}% | {s['unnecessary_deferral_share_of_deferrals']['mean']*100:.2f}% | "
                f"{fmt_ci(s['deferral_rate'], 2, pct=True)} | {s['issued_rmse']['mean']:.4f} / {s['issued_rmse']['median']:.4f} | "
                f"{s['issued_ci95_coverage']['mean']:.4f} | {det_s} | {rep_s} |"
            )
    L.append("")

    # 6. Sensitivity Sweeps
    L.append("## 6. Sensitivity Sweeps (`moddrop`, 5×5, `v_max` Refit on Val Fold Only)")
    L.append("")
    L.append("### 6a. Deferral Cost Weight Sweep (`tolerance = 0.2 m`)")
    L.append("")
    L.append("| Scenario | `defer_weight` | `v_max` (q) | FA gated [95% CI] | Unnec. defer share (rate) | Defer % [95% CI] | Issued RMSE | Cov₉₅ |")
    L.append("|---|---:|---:|---|---|---|---|---|")
    for scn in ("clean", "cloud_50", "silent_optical_30"):
        sub = [r for r in sens["defer_weight_sweep_tol_0p2"] if r["scenario"] == scn]
        for r in sub:
            L.append(
                f"| {scn} | {r['defer_weight']:.2f} | {r['v_max_mean']:.3f} ({r['v_max_q_mean']:.2f}) | "
                f"{r['FA_gated_mean']*100:.2f}% [{r['FA_gated_ci_lo']*100:.2f}, {r['FA_gated_ci_hi']*100:.2f}] | "
                f"{r['unnec_defer_share_mean']*100:.2f}% ({r['unnec_defer_rate_mean']*100:.2f}%) | "
                f"{r['defer_rate_mean']*100:.2f}% [{r['defer_rate_ci_lo']*100:.2f}, {r['defer_rate_ci_hi']*100:.2f}] | "
                f"{r['issued_rmse_mean']:.4f} | {r['issued_ci95_cov_mean']:.4f} |"
            )
    L.append("")

    L.append("### 6b. Tolerance Sweep (`defer_weight = 0.5`)")
    L.append("")
    L.append("| Scenario | Tol (m) | `v_max` (q) | FA gated [95% CI] | FA ungated | Unnec. defer share (rate) | Defer % [95% CI] | Issued RMSE |")
    L.append("|---|---:|---:|---|---|---|---|---|")
    for scn in ("clean", "cloud_50", "silent_optical_30"):
        sub = [r for r in sens["tolerance_sweep_dw_0p5"] if r["scenario"] == scn]
        for r in sub:
            L.append(
                f"| {scn} | {r['tolerance']:.2f} | {r['v_max_mean']:.3f} ({r['v_max_q_mean']:.2f}) | "
                f"{r['FA_gated_mean']*100:.2f}% [{r['FA_gated_ci_lo']*100:.2f}, {r['FA_gated_ci_hi']*100:.2f}] | "
                f"{r['FA_ungated_mean']*100:.2f}% | "
                f"{r['unnec_defer_share_mean']*100:.2f}% ({r['unnec_defer_rate_mean']*100:.2f}%) | "
                f"{r['defer_rate_mean']*100:.2f}% [{r['defer_rate_ci_lo']*100:.2f}, {r['defer_rate_ci_hi']*100:.2f}] | "
                f"{r['issued_rmse_mean']:.4f} |"
            )
    L.append("")

    # 7. Oracle Checker Comparison (NON-DEPLOYABLE)
    L.append("## 7. Real Checker vs. NON-DEPLOYABLE Oracle Baseline (`moddrop`, 5×5)")
    L.append("")
    L.append("> **Warning:** The oracle checker reads ground-truth injected-failure flags directly and is **NON-DEPLOYABLE**. It uses the exact same validation-fitted thresholds (`v_max`, SAR limits, embed thresholds) as the real gate and serves solely as an upper bound on what perfect detection could buy.")
    L.append("")
    L.append("| Scenario | Checker | P / R / D | FA gated [95% CI] | FA ungated | Unnec. defer share | Defer % [95% CI] | Issued RMSE mean / med | Cov₉₅ | Det | Repair ok |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for scn in ("clean", "cloud_30", "cloud_50", "cloud_100", "sar_fault_20", "silent_optical_30"):
        for lbl, key in [("Real (deployable)", "real_checker"), ("Oracle (NON-DEPLOYABLE)", "oracle_non_deployable")]:
            s = oracle_data[key][scn]
            prd = f"{s['PREDICT']['mean']:.0f} / {s['REPAIR']['mean']:.0f} / {s['DEFER']['mean']:.0f}"
            det_d = next(iter(s["detection"].values()), None)
            det_s = f"{det_d['mean']*100:.2f}%" if det_d else "—"
            rep_s = f"{s['repair_share_within_tolerance']['mean']*100:.2f}%" if s["repair_share_within_tolerance"]["mean"] is not None else "—"
            L.append(
                f"| {scn} | {lbl} | {prd} | {fmt_ci(s['false_admission_rate_gated'], 2, pct=True)} | "
                f"{s['false_admission_rate_ungated']['mean']*100:.2f}% | {s['unnecessary_deferral_share_of_deferrals']['mean']*100:.2f}% | "
                f"{fmt_ci(s['deferral_rate'], 2, pct=True)} | {s['issued_rmse']['mean']:.4f} / {s['issued_rmse']['median']:.4f} | "
                f"{s['issued_ci95_coverage']['mean']:.4f} | {det_s} | {rep_s} |"
            )
    L.append("")
    L.append(f"**Silent-corruption gap analysis:** {oracle_data['silent_optical_30_gap_analysis']['note']}")
    L.append("")

    out_path.write_text("\n".join(L))
    print(f"wrote {out_path}")


def main():
    set_poster_style()
    exp = Path("experiments")
    fig_dir = exp / "figures"

    raw = json.loads((exp / "h1h2_raw.json").read_text())
    diag = json.loads((exp / "smil_diagnosis.json").read_text())
    div_set = {(d["test_fold"], d["seed"]) for d in diag["diverged_runs_union"]}
    cal_paired = json.loads((exp / "h1h2_calibration_and_paired.json").read_text())
    smil_patched = json.loads((exp / "smil_patched.json").read_text())
    h2_comp = json.loads((exp / "h2_repair_comparison.json").read_text())
    sens = json.loads((exp / "sensitivity_sweeps.json").read_text())
    oracle_data = json.loads((exp / "oracle_comparison.json").read_text())

    h1, clouds = build_h1_stats(raw["task_rows"], div_set)

    fig1_rmse_vs_optical_loss(h1, clouds, smil_patched, fig_dir)
    fig2_coverage_and_fa_vs_cloud(h2_comp, h1, clouds, fig_dir)
    fig3_fa_vs_defer_tradeoff(sens, fig_dir)
    fig4_silent_optical_real_vs_oracle(oracle_data, fig_dir)
    write_report_tables(h1, clouds, cal_paired, smil_patched, h2_comp, sens, oracle_data, exp / "report_tables.md")


if __name__ == "__main__":
    main()
