"""Strict receipt validator.  Usage: python -m utilities.verification.validate --strict experiments/receipt.json

Checks schema, that action counts sum to the query count, that rates lie in [0, 1], that issued claims
have zero obligation violations, that every sample claim is a well-formed typed claim with complete
provenance, and recomputes the trace hash from the stored trace file. It does not recompute rates from the trace.
NOTE: this is the project's own validator; it should be replaced by / compared with the course's validator.
"""
import argparse
import json
import sys
from pathlib import Path

from src.receipt import SCHEMA, read_trace, trace_hash

TOP = ["schema", "config", "dataset", "model", "thresholds", "scenarios", "claims_sample", "trace", "obligations"]
PROV = ["dataset_doi", "dataset_sha256", "row_index", "date", "orbit", "optical_available", "repaired",
        "config_sha256", "action"]
# optical_consistent is optional for backward-compatible receipts; present in new claims.


def validate(path, strict=True):
    errs = []
    r = json.loads(Path(path).read_text())
    for k in TOP:
        if k not in r:
            errs.append(f"missing top-level key: {k}")
    if errs:
        return errs
    if r["schema"] != SCHEMA:
        errs.append(f"unexpected schema {r['schema']}")
    thr = r["thresholds"]
    if not (thr["v_max"] > 0 and thr["tolerance"] > 0):
        errs.append("thresholds must be positive")
    n = r["trace"]["n_queries"]
    kinds = set()
    for name, s in r["scenarios"].items():
        c = s["counts"]
        if sum(c.values()) != n:
            errs.append(f"{name}: action counts {sum(c.values())} != n_queries {n}")
        p = s["policy"]
        for k in ("issued_fraction", "false_admission_rate_gated", "false_admission_rate_ungated",
                  "unnecessary_deferral_share_of_deferrals"):
            if not (0.0 <= p[k] <= 1.0):
                errs.append(f"{name}: {k} out of [0,1]")
        for ob, v in p["obligation_violations_among_issued"].items():
            if v != 0:
                errs.append(f"{name}: {v} issued claims violate {ob}")
        for k, v in p["failure_detection_rate"].items():
            kinds.add(k)
            if v is not None and not (0.0 <= v <= 1.0):
                errs.append(f"{name}: detection rate {k} out of [0,1]")
        if "unwarranted_claims" not in s:
            errs.append(f"{name}: missing unwarranted_claims")
    if strict:
        if "clean" not in r["scenarios"]:
            errs.append("strict: no 'clean' scenario")
        if not kinds:
            errs.append("strict: no injected failure scenario with a detection rate")
        if not r["claims_sample"]:
            errs.append("strict: no sample claims")
    for cl in r["claims_sample"]:
        lo, hi = cl["confidence_interval"]
        if not (0 <= lo <= cl["estimate_meters"] <= hi):
            errs.append("claim violates 0 <= lower <= estimate <= upper")
        for k in ("type", "location", "estimate_meters", "confidence_interval", "provenance", "risk_tier"):
            if k not in cl:
                errs.append(f"claim missing field {k}")
        for k in PROV:
            if k not in cl.get("provenance", {}):
                errs.append(f"claim provenance missing {k}")
    tpath = Path(path).parent / r["trace"]["file"]
    if not tpath.exists():
        errs.append(f"trace file not found: {tpath}")
    else:
        actions, reasons = read_trace(tpath)
        if trace_hash(actions, reasons) != r["trace"]["sha256"]:
            errs.append("trace hash mismatch (replay does not reproduce the receipt)")
        if any(len(a) != n for a in actions.values()):
            errs.append("trace length != n_queries")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("path")
    a = ap.parse_args()
    errs = validate(a.path, a.strict)
    if errs:
        print("INVALID:\n  " + "\n  ".join(errs))
        sys.exit(1)
    print(f"VALID: {a.path}")


if __name__ == "__main__":
    main()
