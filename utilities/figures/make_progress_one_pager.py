#!/usr/bin/env python3
"""One-page progress PDF for the course check-in (not the full Progress Gate RFP report)."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


OUT = Path("evidence/Progress_One_Pager.pdf")
NAVY = HexColor("#1F3A5F")
TEAL = HexColor("#0F6E56")
INK = HexColor("#1A1A1A")
MUTED = HexColor("#555555")
RULE = HexColor("#D0D5DD")
SOFT = HexColor("#F4F6F8")
ACCENT = HexColor("#B54708")


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=14, textColor=NAVY, leading=17, spaceAfter=2,
        ),
        "sub": ParagraphStyle(
            "sub", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.5, textColor=MUTED, leading=11, spaceAfter=6,
        ),
        "h": ParagraphStyle(
            "h", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=10, textColor=NAVY, leading=12, spaceBefore=7, spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "body", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.3, textColor=INK, leading=11, spaceAfter=2,
        ),
        "bullet": ParagraphStyle(
            "bullet", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.3, textColor=INK, leading=10.8, leftIndent=10,
            bulletIndent=0, spaceAfter=1.2,
        ),
        "small": ParagraphStyle(
            "small", parent=base["Normal"], fontName="Helvetica",
            fontSize=7.5, textColor=MUTED, leading=9.5,
        ),
        "metric": ParagraphStyle(
            "metric", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=9, textColor=NAVY, leading=11, alignment=1,
        ),
        "metric_sub": ParagraphStyle(
            "metric_sub", parent=base["Normal"], fontName="Helvetica",
            fontSize=7, textColor=MUTED, leading=9, alignment=1,
        ),
    }


def bullet(text: str, s) -> Paragraph:
    return Paragraph(f"• {text}", s["bullet"])


def section(title: str, s) -> Paragraph:
    return Paragraph(title, s["h"])


def metric_card(value: str, label: str, s) -> Table:
    t = Table(
        [[Paragraph(value, s["metric"])], [Paragraph(label, s["metric_sub"])]],
        colWidths=[1.45 * inch],
    )
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SOFT),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return t


def build():
    s = styles()
    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.4 * inch,
        title="Progress One-Pager — Multimodal Snow Depth",
        author="Nayan Yadav",
    )

    story = []
    story.append(Paragraph(
        "Multimodal Snow Depth under Missing Optical Evidence — Progress Update",
        s["title"],
    ))
    story.append(Paragraph(
        "Nayan Yadav (ny172) · ECE 532 / ECE 432 · Rutgers · 1 Dec 2026<br/>"
        "Repo: https://github.com/NayanY176/multimodal-final-Snowdepth",
        s["sub"],
    ))
    story.append(HRFlowable(width="100%", thickness=1, color=NAVY, spaceAfter=4))

    # Snapshot metrics
    cards = Table(
        [[
            metric_card("Environment ready", "venv + pinned deps; pytest -q (12)", s),
            metric_card("CPU baseline done", "238.6 s · ~1.0 GB peak RSS", s),
            metric_card("False adm. 3.7%", "clean gated vs 29.5% ungated", s),
            metric_card("Receipt + figures", "experiments/receipt.json + 6 plots", s),
            metric_card("Next: consistency", "catch silent optical corruption", s),
        ]],
        colWidths=[1.45 * inch] * 5,
        hAlign="LEFT",
    )
    cards.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(cards)
    story.append(Spacer(1, 4))

    story.append(section("1. What is done so far", s))
    for t in [
        "<b>Environment set up:</b> local Python venv, <font face='Courier'>pip install -r requirements.txt</font> "
        "(pinned in <font face='Courier'>requirements.lock</font>), dataset placed at "
        "<font face='Courier'>data/raw/training_data.p</font> (Zenodo DOI 10.5281/zenodo.13342108; not in git).",
        "<b>Smoke + tests:</b> synthetic 50-sample pipeline via <font face='Courier'>config/smoke.yaml</font>; "
        "<font face='Courier'>pytest -q</font> passes (12 tests).",
        "<b>End-to-end CPU system:</b> Alps fold-5 evaluation with checker → fail-closed gate "
        "(Predict / Repair / Defer) → typed <font face='Courier'>SnowDepthClaim</font> + machine-readable receipt "
        "(<font face='Courier'>experiments/receipt.json</font>, trace hash validated).",
        "<b>Failure injection:</b> cloud loss, SAR out-of-range, and silent optical corruption "
        "(14 seeded scenarios). Cloud/SAR detection = 1.0 by construction; silent corruption is the hard case.",
        "<b>Preliminary numbers (SMIL gate, tol 0.2 m, v_max 0.698 m, n_test = 78,940):</b> "
        "clean false admission 3.7% gated vs 29.5% ungated; ~42% deferred (34.6% of deferrals unnecessary); "
        "issued RMSE 0.100 m. At 100% cloud, SMIL repair ≈ 0.154 m (no gain over zero-fill); "
        "random-dropout repair is better (0.117 m, 5.4% FA). Silent 30%: FA rises to 13.4%, coverage to 85.7%.",
        "<b>Repo + figures:</b> code, checkpoints, logs, and report figures under "
        "<font face='Courier'>evidence/figures/</font> pushed to GitHub (dataset excluded).",
    ]:
        story.append(bullet(t, s))

    story.append(section("2. What we are working on now", s))
    for t in [
        "Optical <b>consistency check</b> (optical vs SAR / terrain / day-of-season) to flag silent corruption that the current checker misses.",
        "Confirming fallback already suggested by results: keep <b>random dropout for Repair</b>, treat untuned SMIL as a finding while tuning.",
        "Packaging this progress check-in (one-pager + receipt/figures) for course submission.",
    ]:
        story.append(bullet(t, s))

    story.append(section("3. What remains", s))
    for t in [
        "<b>Near term:</b> embedding-collapse check for repair; re-run injection scenarios; start five-fold / multi-seed evaluation.",
        "<b>Mid term:</b> tune SMIL; add gradient blending, OGR, ECE/NLL calibration; sweep deferral cost (false admission vs unnecessary deferral).",
        "<b>Final:</b> poster, six-page report, clean-checkout reproduction gate, final receipt (target ~Dec 15).",
    ]:
        story.append(bullet(t, s))

    story.append(section("4. Environment / how to reproduce", s))
    story.append(Paragraph(
        "<font face='Courier' size='7.5'>"
        "pip install -r requirements.txt<br/>"
        "# put training_data.p from Zenodo into data/raw/<br/>"
        "pytest -q<br/>"
        "python -m src run --config config/smoke.yaml --device cpu<br/>"
        "python -m src evaluate --config config/cpu.yaml --device cpu<br/>"
        "python -m utilities.verification.validate --strict experiments/receipt.json"
        "</font>",
        s["body"],
    ))
    story.append(Paragraph(
        "CPU-only after data download. Cached checkpoints in <font face='Courier'>experiments/cpu_*.pt</font> "
        "make evaluate fast; delete them to retrain. Evidence logs live under <font face='Courier'>evidence/</font>.",
        s["small"],
    ))

    story.append(section("5. Main risk right now", s))
    story.append(Paragraph(
        "<b>Silent optical corruption</b> is mostly invisible to the checker (≈20k corrupted claims issued; "
        "FA 3.7% → 13.4%). That is the motivation for the consistency check. Secondary risk: high deferral "
        "rate (~42%) — will be traded off explicitly in a cost sweep. SMIL currently does not beat random "
        "dropout for repair, so the fallback (dropout for Repair) is already in effect.",
        s["body"],
    ))

    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=0.6, color=RULE, spaceAfter=3))
    story.append(Paragraph(
        "One-page progress check-in for the course (environment, completed baseline, current work, remaining plan). "
        "Full Progress Gate materials: receipt, compute log (238.6 s / ~1 GB), and figures in the repository.",
        s["small"],
    ))

    doc.build(story)
    print(f"wrote {OUT.resolve()}")


if __name__ == "__main__":
    build()
