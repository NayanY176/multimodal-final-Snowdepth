import json
import numpy as np
import pytest

from src.checker import Thresholds
from src.gate import DEFER
from src.receipt import SCHEMA, clean, trace_hash, write_json, write_trace
from src.system import build_claims, run_system, scenario_metrics
from tests.helpers import GROUPS, DummyModel, make_X
from utilities.verification.validate import validate


def make_receipt(tmp_path):
    X = make_X(120)
    y = np.abs(X[:, 0]) * 0.1 + 0.5
    thr = Thresholds(v_max=1.0, sar_lo=[-9, -9], sar_hi=[9, 9], tolerance=0.2)
    mean, std = np.zeros(5), np.ones(5)
    X2 = X.copy(); X2[:60, 2:4] = np.nan
    res = run_system(X2, DummyModel(), mean, std, GROUPS, thr)
    clean_est = np.abs(X[:, 0]) * 0.1 + 0.5
    flags = {"cloud": np.arange(120) < 60}
    sc = {"clean": scenario_metrics(run_system(X, DummyModel(), mean, std, GROUPS, thr), y, clean_est, clean_est, {}, thr),
          "cloud_50": scenario_metrics(res, y, clean_est, clean_est, flags, thr)}
    meta = {"site": np.arange(120), "lat": np.zeros(120), "lon": np.zeros(120), "date": ["2020-01-01"] * 120,
            "orbit": np.ones(120, int)}
    ctx = {"doi": "10.0/x", "dataset_sha256": "0" * 64, "config_sha256": "1" * 64}
    actions = {k: run_system(X if k == "clean" else X2, DummyModel(), mean, std, GROUPS, thr)["action"] for k in sc}
    reasons = {k: np.zeros(120, np.uint8) for k in sc}
    write_trace(tmp_path / "trace.npz", actions, reasons)
    r = {"schema": SCHEMA, "config": {}, "dataset": {}, "model": {}, "thresholds": thr.to_dict(), "scenarios": sc,
         "claims_sample": build_claims(res, meta, range(5), ctx),
         "trace": {"file": "trace.npz", "n_queries": 120, "sha256": trace_hash(actions, reasons)},
         "obligations": {}}
    write_json(tmp_path / "receipt.json", r)
    return tmp_path / "receipt.json"


def test_valid_receipt_passes_strict(tmp_path):
    assert validate(make_receipt(tmp_path), strict=True) == []


def test_tampered_trace_is_rejected(tmp_path):
    p = make_receipt(tmp_path)
    r = json.loads(p.read_text())
    r["trace"]["sha256"] = "f" * 64
    p.write_text(json.dumps(r))
    assert any("trace hash mismatch" in e for e in validate(p))


def test_obligation_violation_is_rejected(tmp_path):
    p = make_receipt(tmp_path)
    r = json.loads(p.read_text())
    r["scenarios"]["clean"]["policy"]["obligation_violations_among_issued"]["O3"] = 2
    p.write_text(json.dumps(r))
    assert any("violate O3" in e for e in validate(p))


def test_clean_handles_nan_and_numpy():
    assert clean({"a": np.float32(np.nan), "b": np.int64(3), "c": [np.bool_(True)]}) == {"a": None, "b": 3, "c": [True]}
