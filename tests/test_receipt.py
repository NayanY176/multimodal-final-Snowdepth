import json
import numpy as np
import pytest

from src.checker import (
    OBLIGATIONS, Thresholds, fit_optical_consistency, select_embed_collapse_thresholds,
)
from src.gate import DEFER
from src.receipt import SCHEMA, clean, read_trace, trace_hash, write_json, write_trace
from src.system import build_claims, run_system, scenario_metrics
from tests.helpers import GROUPS, DummyModel, dummy_embed_fn, make_X
from utilities.verification.validate import validate


def make_receipt(tmp_path):
    X = make_X(120)
    y = np.abs(X[:, 0]) * 0.1 + 0.5
    fields = fit_optical_consistency(X[:80], X[80:], GROUPS, fpr_target=0.05)
    healthy = np.linspace(-1, 1, 8)
    emb_std, emb_er = select_embed_collapse_thresholds(np.tile(healthy, (40, 1)), fpr_target=0.01)
    thr = Thresholds(v_max=1.0, sar_lo=[-9, -9], sar_hi=[9, 9], tolerance=0.2,
                     embed_min_dim_std=emb_std, embed_min_eff_rank=emb_er, **fields)
    mean, std = np.zeros(6), np.ones(6)
    efn = dummy_embed_fn(healthy)
    X2 = X.copy(); X2[:60, 2:4] = np.nan
    res = run_system(X2, DummyModel(), mean, std, GROUPS, thr, embed_fn=efn)
    clean_est = np.abs(X[:, 0]) * 0.1 + 0.5
    flags = {"cloud": np.arange(120) < 60}
    sc = {"clean": scenario_metrics(run_system(X, DummyModel(), mean, std, GROUPS, thr, embed_fn=efn),
                                    y, clean_est, clean_est, {}, thr),
          "cloud_50": scenario_metrics(res, y, clean_est, clean_est, flags, thr)}
    meta = {"site": np.arange(120), "lat": np.zeros(120), "lon": np.zeros(120), "date": ["2020-01-01"] * 120,
            "orbit": np.ones(120, int)}
    ctx = {"doi": "10.0/x", "dataset_sha256": "0" * 64, "config_sha256": "1" * 64}
    actions = {k: run_system(X if k == "clean" else X2, DummyModel(), mean, std, GROUPS, thr, embed_fn=efn)["action"]
               for k in sc}
    reasons = {k: np.zeros(120, np.uint8) for k in sc}
    write_trace(tmp_path / "trace.npz", actions, reasons)
    r = {"schema": SCHEMA, "config": {}, "dataset": {}, "model": {}, "thresholds": thr.to_dict(), "scenarios": sc,
         "claims_sample": build_claims(res, meta, range(5), ctx),
         "trace": {"file": "trace.npz", "n_queries": 120, "sha256": trace_hash(actions, reasons)},
         "obligations": {"definitions": OBLIGATIONS}}
    write_json(tmp_path / "receipt.json", r)
    return tmp_path / "receipt.json", thr, actions, reasons


def test_valid_receipt_passes_strict(tmp_path):
    p, _, _, _ = make_receipt(tmp_path)
    assert validate(p, strict=True) == []


def test_receipt_contains_new_checker_and_obligation_fields(tmp_path):
    p, thr, _, _ = make_receipt(tmp_path)
    r = json.loads(p.read_text())
    assert "O6" in r["obligations"]["definitions"] and "O7" in r["obligations"]["definitions"]
    assert "opt_consist_resid_max" in r["thresholds"]
    assert "embed_min_dim_std" in r["thresholds"] and "embed_min_eff_rank" in r["thresholds"]
    for name, s in r["scenarios"].items():
        assert "checker" in s
        assert set(s["checker"]) >= {"optical_missing", "optical_inconsistent", "sar_invalid", "embed_collapse_blocked"}
        assert "O6" in s["policy"]["obligation_violations_among_issued"]
        assert "O7" in s["policy"]["obligation_violations_among_issued"]
        assert "deferral_rate" in s["policy"]
    # Sample claims expose consistency provenance
    assert "optical_consistent" in r["claims_sample"][0]["provenance"]


def test_replay_reproduces_trace_hash_thresholds_and_metrics(tmp_path):
    p, thr, actions, reasons = make_receipt(tmp_path)
    r = json.loads(p.read_text())
    # Trace hash replay
    a2, r2 = read_trace(tmp_path / "trace.npz")
    assert trace_hash(a2, r2) == r["trace"]["sha256"]
    # Threshold replay: re-fitting on the same data yields the same resid_max / embed floors
    X = make_X(120)
    fields = fit_optical_consistency(X[:80], X[80:], GROUPS, fpr_target=0.05)
    healthy = np.linspace(-1, 1, 8)
    emb_std, emb_er = select_embed_collapse_thresholds(np.tile(healthy, (40, 1)), fpr_target=0.01)
    assert fields["opt_consist_resid_max"] == pytest.approx(thr.opt_consist_resid_max)
    assert emb_std == pytest.approx(thr.embed_min_dim_std)
    assert emb_er == pytest.approx(thr.embed_min_eff_rank)
    # Metric replay: re-run clean scenario with stored thresholds
    mean, std = np.zeros(6), np.ones(6)
    y = np.abs(X[:, 0]) * 0.1 + 0.5
    efn = dummy_embed_fn(healthy)
    res = run_system(X, DummyModel(), mean, std, GROUPS, thr, embed_fn=efn)
    m = scenario_metrics(res, y, y, y, {}, thr)
    assert m["counts"] == r["scenarios"]["clean"]["counts"]
    assert m["policy"]["false_admission_rate_gated"] == pytest.approx(
        r["scenarios"]["clean"]["policy"]["false_admission_rate_gated"])


def test_tampered_trace_is_rejected(tmp_path):
    p, _, _, _ = make_receipt(tmp_path)
    r = json.loads(p.read_text())
    r["trace"]["sha256"] = "f" * 64
    p.write_text(json.dumps(r))
    assert any("trace hash mismatch" in e for e in validate(p))


def test_obligation_violation_is_rejected(tmp_path):
    p, _, _, _ = make_receipt(tmp_path)
    r = json.loads(p.read_text())
    r["scenarios"]["clean"]["policy"]["obligation_violations_among_issued"]["O3"] = 2
    p.write_text(json.dumps(r))
    assert any("violate O3" in e for e in validate(p))


def test_clean_handles_nan_and_numpy():
    assert clean({"a": np.float32(np.nan), "b": np.int64(3), "c": [np.bool_(True)]}) == {"a": None, "b": 3, "c": [True]}
