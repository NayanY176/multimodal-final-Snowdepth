#!/usr/bin/env python3
"""Build Progress Gate report figures from receipt / results JSON.

Usage:
  python utilities/figures/make_progress_gate_figures.py \\
      --results experiments/cpu_results.json \\
      --receipt experiments/receipt.json \\
      --receipt-moddrop experiments/receipt_moddrop.json \\
      --out-dir evidence/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch


# Colorblind-friendly, print-safe palette (Okabe–Ito-ish).
C = {
    "concat": "#0072B2",
    "moddrop": "#009E73",
    "smil": "#D55E00",
    "no_optical": "#666666",
    "predict": "#0072B2",
    "repair": "#E69F00",
    "defer": "#999999",
    "gated": "#0072B2",
    "ungated": "#CC79A7",
    "ref": "#000000",
}

METHOD_LABEL = {
    "concat": "Concatenation (zero-fill)",
    "moddrop": "Random dropout",
    "smil": "SMIL (untuned)",
    "no_optical": "No optical group",
}


def style():
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    })


def save(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        print(f"wrote {path}")
    plt.close(fig)


def fig_rmse_vs_optical_loss(results: dict, out_dir: Path):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    models = results["models"]
    rates = [float(k) for k in sorted(models["concat"], key=float)]

    for method in ("concat", "moddrop", "smil", "no_optical"):
        ys = [models[method][str(r)]["rmse"] for r in rates]
        ax.plot(
            rates, ys, marker="o", markersize=4.5, linewidth=2.0,
            color=C[method], label=METHOD_LABEL[method],
        )

    ref = results.get("reference", {})
    if "train_mean_predictor" in ref:
        ax.axhline(ref["train_mean_predictor"]["rmse"], color=C["ref"], ls=":", lw=1.4,
                   label=f"Train-mean ({ref['train_mean_predictor']['rmse']:.3f} m)")
    if "file_snow_depth_retrieval" in ref:
        ax.axhline(ref["file_snow_depth_retrieval"]["rmse"], color="#56B4E9", ls="--", lw=1.4,
                   label=f"File retrieval ({ref['file_snow_depth_retrieval']['rmse']:.3f} m)")

    ax.set_xlabel("Optical group missing fraction")
    ax.set_ylabel("RMSE (m)")
    ax.set_title("Task performance vs optical loss (mean of 3 seeds)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, out_dir, "fig1_rmse_vs_optical_loss")


def fig_gate_actions(receipt: dict, out_dir: Path):
    keys = ["clean", "cloud_50", "cloud_100", "sar_fault_20", "silent_optical_30"]
    labels = ["Clean", "50% cloud", "100% cloud", "20% SAR fault", "30% silent optical"]
    predict = np.array([receipt["scenarios"][k]["counts"]["PREDICT"] for k in keys], float)
    repair = np.array([receipt["scenarios"][k]["counts"]["REPAIR"] for k in keys], float)
    defer = np.array([receipt["scenarios"][k]["counts"]["DEFER"] for k in keys], float)
    total = predict + repair + defer
    p, r, d = 100 * predict / total, 100 * repair / total, 100 * defer / total

    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    x = np.arange(len(keys))
    w = 0.62
    ax.bar(x, p, w, label="Predict", color=C["predict"])
    ax.bar(x, r, w, bottom=p, label="Repair", color=C["repair"])
    ax.bar(x, d, w, bottom=p + r, label="Defer", color=C["defer"])

    for i in range(len(keys)):
        for y0, val, n in ((0, p[i], predict[i]), (p[i], r[i], repair[i]), (p[i] + r[i], d[i], defer[i])):
            if val >= 8:
                ax.text(i, y0 + val / 2, f"{int(n):,}", ha="center", va="center", fontsize=8, color="white")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Share of test queries (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Gate actions by failure-injection scenario (n = 78,940)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    save(fig, out_dir, "fig2_gate_actions")


def fig_false_admission(receipt: dict, out_dir: Path):
    keys = ["clean", "cloud_50", "cloud_100", "sar_fault_20", "silent_optical_30"]
    labels = ["Clean", "50% cloud", "100% cloud", "20% SAR fault", "30% silent optical"]
    gated = [100 * receipt["scenarios"][k]["policy"]["false_admission_rate_gated"] for k in keys]
    ungated = [100 * receipt["scenarios"][k]["policy"]["false_admission_rate_ungated"] for k in keys]

    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    x = np.arange(len(keys))
    w = 0.36
    b1 = ax.bar(x - w / 2, gated, w, label="Gated", color=C["gated"])
    b2 = ax.bar(x + w / 2, ungated, w, label="Ungated", color=C["ungated"])
    ax.bar_label(b1, fmt="%.1f", padding=2, fontsize=8)
    ax.bar_label(b2, fmt="%.1f", padding=2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("False admission rate (%)")
    ax.set_title("False admissions with and without the gate (tol = 0.2 m)")
    ax.set_ylim(0, max(ungated) * 1.18)
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, out_dir, "fig3_false_admission")


def fig_silent_optical(receipt: dict, out_dir: Path):
    clean = receipt["scenarios"]["clean"]
    silent = receipt["scenarios"]["silent_optical_30"]
    uw = silent["unwarranted_claims"]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))

    # Left: FA + coverage
    ax = axes[0]
    metrics = ["False admission\n(gated)", "95% CI coverage\n(issued)"]
    clean_vals = [
        100 * clean["policy"]["false_admission_rate_gated"],
        100 * clean["task_performance_issued_claims"]["ci95_coverage"],
    ]
    silent_vals = [
        100 * silent["policy"]["false_admission_rate_gated"],
        100 * silent["task_performance_issued_claims"]["ci95_coverage"],
    ]
    x = np.arange(len(metrics))
    w = 0.35
    ax.bar(x - w / 2, clean_vals, w, label="Clean", color=C["predict"])
    ax.bar(x + w / 2, silent_vals, w, label="30% silent optical", color=C["smil"])
    for i, (a, b) in enumerate(zip(clean_vals, silent_vals)):
        ax.text(i - w / 2, a + 1.2, f"{a:.1f}%", ha="center", fontsize=8)
        ax.text(i + w / 2, b + 1.2, f"{b:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("%")
    ax.set_ylim(0, 110)
    ax.set_title("Clean vs silent corruption")
    ax.legend(frameon=False, loc="upper right")

    # Right: unwarranted claim accounting
    ax = axes[1]
    labels = [
        "Issued with\nundetected injection",
        "Wrong issued\n(from silent)",
        "Wrong issued\n(total)",
    ]
    vals = [
        uw["issued_with_injected_failure_not_flagged"],
        uw["issued_wrong_with_undetected_silent_optical_corruption"],
        uw["issued_wrong_total"],
    ]
    colors = ["#E69F00", "#D55E00", "#999999"]
    bars = ax.bar(labels, vals, color=colors, width=0.65)
    ax.bar_label(bars, labels=[f"{v:,}" for v in vals], padding=3, fontsize=9)
    ax.set_ylabel("Number of issued claims")
    ax.set_title("Unwarranted-claim audit (silent 30%)")
    ax.set_ylim(0, max(vals) * 1.2)

    fig.suptitle("Silent optical corruption is mostly invisible to the checker", y=1.02, fontsize=12)
    fig.tight_layout()
    save(fig, out_dir, "fig4_silent_optical")


def fig_repair_comparison(receipt: dict, moddrop: dict, out_dir: Path):
    smil = receipt["scenarios"]["cloud_100"]["policy"]["repair"]
    md = moddrop["scenarios"]["cloud_100"]["policy"]["repair"]

    labels = ["Optical intact\n(same rows)", "Repaired\n(missing optical)", "Zero-fill / ungated\n(same rows)"]
    smil_vals = [smil["rmse_clean_same_rows"], smil["rmse_repaired"], smil["rmse_ungated_same_rows"]]
    # moddrop receipt uses same structure; "ungated" is the no-gate baseline on repaired rows
    md_vals = [md["rmse_clean_same_rows"], md["rmse_repaired"], md["rmse_ungated_same_rows"]]

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, smil_vals, w, label="SMIL gate model", color=C["smil"])
    b2 = ax.bar(x + w / 2, md_vals, w, label="Random-dropout gate model", color=C["moddrop"])
    ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=8)
    ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("RMSE on issued / same-row set (m)")
    ax.set_title("100% cloud: repair quality (SMIL vs random dropout)")
    ax.legend(frameon=False)
    ax.set_ylim(0, max(smil_vals + md_vals) * 1.25)

    # annotate FA rates
    fa_s = 100 * receipt["scenarios"]["cloud_100"]["policy"]["false_admission_rate_gated"]
    fa_m = 100 * moddrop["scenarios"]["cloud_100"]["policy"]["false_admission_rate_gated"]
    ax.text(
        0.98, 0.98,
        f"False admission @ 100% cloud\nSMIL {fa_s:.1f}% · dropout {fa_m:.1f}%",
        transform=ax.transAxes, ha="right", va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F7F7F7", edgecolor="#CCCCCC"),
    )
    fig.tight_layout()
    save(fig, out_dir, "fig5_repair_comparison")


def fig_clean_policy_summary(receipt: dict, out_dir: Path):
    """One-glance clean-policy card for the report body."""
    clean = receipt["scenarios"]["clean"]
    n = sum(clean["counts"].values())
    defer = clean["counts"]["DEFER"]
    issued = clean["counts"]["PREDICT"] + clean["counts"]["REPAIR"]
    cards = [
        ("Issued fraction", f"{100 * issued / n:.1f}%", f"{issued:,} / {n:,}"),
        ("Deferral rate", f"{100 * defer / n:.1f}%", f"{defer:,} deferred"),
        ("Unnecessary deferrals", f"{100 * clean['policy']['unnecessary_deferral_share_of_deferrals']:.1f}%",
         f"of deferrals ({clean['policy']['unnecessary_deferrals']:,})"),
        ("False admission", f"{100 * clean['policy']['false_admission_rate_gated']:.1f}%",
         f"ungated {100 * clean['policy']['false_admission_rate_ungated']:.1f}%"),
        ("Issued RMSE", f"{clean['task_performance_issued_claims']['rmse']:.3f} m",
         f"MAE {clean['task_performance_issued_claims']['mae']:.3f} m"),
        ("v_max / tolerance", f"{receipt['thresholds']['v_max']:.3f} m",
         f"tol = {receipt['thresholds']['tolerance']:.1f} m"),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.set_axis_off()
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2)
    for i, (title, big, small) in enumerate(cards):
        r, c = divmod(i, 3)
        x0, y0 = c, 1 - r
        ax.add_patch(FancyBboxPatch(
            (x0 + 0.06, y0 + 0.08), 0.88, 0.84,
            boxstyle="round,pad=0.02,rounding_size=0.04",
            linewidth=1.0, edgecolor="#CFCFCF", facecolor="#FAFAFA",
        ))
        ax.text(x0 + 0.5, y0 + 0.72, title, ha="center", va="center", fontsize=9, color="#555555")
        ax.text(x0 + 0.5, y0 + 0.45, big, ha="center", va="center", fontsize=16, fontweight="bold")
        ax.text(x0 + 0.5, y0 + 0.22, small, ha="center", va="center", fontsize=8, color="#666666")
    ax.set_title("Clean policy snapshot (SMIL gate, fold 5)", pad=8)
    fig.tight_layout()
    save(fig, out_dir, "fig6_clean_policy_snapshot")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("experiments/cpu_results.json"))
    ap.add_argument("--receipt", type=Path, default=Path("experiments/receipt.json"))
    ap.add_argument("--receipt-moddrop", type=Path, default=Path("experiments/receipt_moddrop.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("evidence/figures"))
    args = ap.parse_args()

    style()
    results = json.loads(args.results.read_text())
    receipt = json.loads(args.receipt.read_text())
    moddrop = json.loads(args.receipt_moddrop.read_text())

    fig_rmse_vs_optical_loss(results, args.out_dir)
    fig_gate_actions(receipt, args.out_dir)
    fig_false_admission(receipt, args.out_dir)
    fig_silent_optical(receipt, args.out_dir)
    fig_repair_comparison(receipt, moddrop, args.out_dir)
    fig_clean_policy_summary(receipt, args.out_dir)
    print(f"done -> {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
