#!/usr/bin/env python3
"""System + model architecture diagram for the report (`experiments/figures/fig0_architecture.{png,pdf}`).

Usage:
  MPLCONFIGDIR=.mplconfig python utilities/figures/make_architecture_figure.py
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.transforms import Bbox

OUT = Path("experiments/figures")

# Okabe-Ito, matching make_report_figures.py
GROUP_COLOR = {"SAR": "#0072B2", "Optical": "#E69F00", "Terrain": "#009E73", "Land": "#56B4E9", "Season": "#CC79A7"}
GATE = "#D55E00"
NEUTRAL = "#F2F2F2"
EDGE = "#333333"


def box(ax, x, y, w, h, text, fc=NEUTRAL, ec=EDGE, fs=8.5, bold=False, alpha=1.0, ls="-"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=fc, ec=ec, lw=1.0, alpha=alpha, ls=ls))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, color=EDGE, ls="-", lw=1.0, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=color,
                                 lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}"))


def main():
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # (a) System pipeline
    ax.text(0.005, 0.975, "(a) Evidence-bounded system", fontsize=10, fontweight="bold", va="top")
    y = 0.85
    steps = [
        (0.075, "Query\n(station, date)\n22 raw features"),
        (0.235, "Checker (label-free)\noptical missing or\ninconsistent? SAR valid?"),
        (0.405, "Gate\nPREDICT / REPAIR"),
        (0.555, "moddrop network\n(panel b)"),
        (0.715, "Interval check\nwidth ≤ v_max\nembedding not collapsed"),
        (0.895, "SnowDepthClaim\nestimate, 95% interval,\nprovenance, risk tier"),
    ]
    w, h = 0.135, 0.13
    for x, t in steps:
        fc = "#FBE3D6" if x in (0.405, 0.715) else ("#E1F2EC" if x == 0.895 else NEUTRAL)
        box(ax, x, y, w if x != 0.405 else 0.11, h, t, fc=fc, fs=8)
    xs = [s[0] for s in steps]
    half = [w / 2, w / 2, 0.055, w / 2, w / 2, w / 2]
    for i in range(len(xs) - 1):
        arrow(ax, xs[i] + half[i], y, xs[i + 1] - half[i + 1], y)
    ax.text(0.405, y + 0.085, "REPAIR = mask optical", fontsize=7.5, ha="center", color=GATE)

    box(ax, 0.56, 0.675, 0.16, 0.06, "DEFER  (fail closed)", fc="#FBE3D6", ec=GATE, fs=8.5, bold=True)
    arrow(ax, 0.235, y - h / 2, 0.48, 0.675, color=GATE, ls="--", rad=0.15)
    arrow(ax, 0.715, y - h / 2, 0.64, 0.675, color=GATE, ls="--", rad=-0.15)
    ax.text(0.215, 0.70, "SAR invalid", fontsize=7, color=GATE, ha="center")
    ax.text(0.80, 0.715, "too wide /\ncollapsed", fontsize=7, color=GATE, ha="center")
    ax.text(0.995, 0.66, "receipt.json + trace.npz\n(thresholds, O1–O7 audit, action/reason per query)",
            fontsize=7.5, ha="right", va="center", style="italic", color="#555555")

    ax.plot([0.0, 1.0], [0.615, 0.615], color="#BBBBBB", lw=0.8)

    # (b) Network
    ax.text(0.005, 0.595, "(b) moddrop network (late fusion, 16,738 parameters)", fontsize=10,
            fontweight="bold", va="top")
    groups = [("SAR", 4), ("Optical", 4), ("Terrain", 5), ("Land", 8), ("Season", 1)]
    ys = [0.50, 0.40, 0.30, 0.20, 0.10]
    for (g, d), yy in zip(groups, ys):
        box(ax, 0.075, yy, 0.12, 0.07, f"{g}  ({d})", fc=GROUP_COLOR[g], alpha=0.35, fs=8.5)
        label = f"MLP  {d}→32→32, ReLU"
        if g == "Optical":
            label += "\nif masked: learned token"
        box(ax, 0.265, yy, 0.18, 0.075, label, fc=GROUP_COLOR[g], alpha=0.18, fs=8,
            ls="--" if g == "Optical" else "-")
        arrow(ax, 0.135, yy, 0.175, yy)
        arrow(ax, 0.355, yy, 0.455, 0.30 + (yy - 0.30) * 0.35)

    box(ax, 0.50, 0.30, 0.09, 0.30, "concat\n\n5 × 32\n= 160", fs=8.5)
    box(ax, 0.655, 0.30, 0.15, 0.13, "Head\nLinear 160→64, ReLU\nDropout 0.1\nLinear 64→2", fs=8)
    arrow(ax, 0.545, 0.30, 0.58, 0.30)
    box(ax, 0.835, 0.37, 0.15, 0.065, "μ = softplus(·) ≥ 0", fc="#E1F2EC", fs=8)
    box(ax, 0.835, 0.23, 0.15, 0.065, "log σ² clamped to [−6, 4]", fc="#E1F2EC", fs=8)
    arrow(ax, 0.73, 0.32, 0.76, 0.365)
    arrow(ax, 0.73, 0.28, 0.76, 0.235)
    ax.text(0.835, 0.125, "95% interval: μ ± 1.96σ\n(lower bound clipped at 0)", fontsize=8, ha="center")
    ax.text(0.655, 0.035,
            "Training: Gaussian NLL, Adam (lr 1e-3, wd 1e-4), 10 epochs, batch 1024;\n"
            "optical group dropped with p = 0.5 so the learned token is trained.",
            fontsize=7.5, ha="center", color="#444444")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig0_architecture.{ext}", dpi=300, bbox_inches="tight")
    # Panel (b) alone, for the poster
    fig.canvas.draw()
    to_in = fig.dpi_scale_trans.inverted()
    (x0, y0), (x1, y1) = to_in.transform(ax.transData.transform([(0.0, 0.0), (1.0, 0.565)]))
    fig.savefig(OUT / "fig0b_network.png", dpi=300, bbox_inches=Bbox([[x0, y0], [x1, y1]]))
    print("wrote", OUT / "fig0_architecture.{png,pdf}", OUT / "fig0b_network.png")


if __name__ == "__main__":
    main()
