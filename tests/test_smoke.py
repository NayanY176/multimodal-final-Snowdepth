import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]


def test_smoke_config_runs_end_to_end_and_receipt_validates():
    for cmd in ("run", "evaluate"):
        out = subprocess.run([sys.executable, "-m", "src", cmd, "--config", "config/smoke.yaml", "--device", "cpu"],
                             cwd=ROOT, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr[-2000:]
    out = subprocess.run([sys.executable, "-m", "utilities.verification.validate", "--strict",
                          "experiments/smoke_receipt.json"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    r = json.loads((ROOT / "experiments/smoke_receipt.json").read_text())
    assert "clean" in r["scenarios"] and len(r["scenarios"]) >= 3
