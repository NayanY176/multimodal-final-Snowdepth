"""Usage:
  python -m src run      --config config/smoke.yaml --device cpu    # train + save checkpoints
  python -m src evaluate --config config/cpu.yaml   --device cpu    # cloud-cover sweep (trains if no checkpoint)
  python -m src h1h2     --config config/h1h2.yaml  --device cpu    # 5-fold × multi-seed H1/H2 evidence
  python -m src followup --config config/h1h2.yaml  --device cpu    # SMIL diag, H2 repair comparison, calibration, sensitivity
  python -m src inspect  data/raw/<file>.nc                         # print NetCDF structure
"""
import argparse

from .data import inspect_netcdf
from .pipeline import load_config, run


def main():
    ap = argparse.ArgumentParser(prog="python -m src")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--device", default="cpu", choices=["cpu"])
    for name, hlp in (
        ("h1h2", "five-fold multi-seed H1/H2 evidence (+ GradBlend, OGR, ECE/NLL)"),
        ("followup", "SMIL diagnosis, H2 repair-path comparison, exact calibration, sensitivity sweeps"),
        ("oracle", "NON-DEPLOYABLE oracle checker baseline vs real checker (moddrop, 5x5)"),
        ("smil-patched", "SMIL inference-time patched-scaler evaluation (all 25 runs, no retraining)"),
    ):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--config", default="config/h1h2.yaml")
        p.add_argument("--device", default="cpu", choices=["cpu"])
    sub.add_parser("inspect").add_argument("path")
    a = ap.parse_args()
    if a.cmd == "inspect":
        inspect_netcdf(a.path)
    elif a.cmd == "h1h2":
        from .h1h2 import run_h1h2
        run_h1h2(load_config(a.config), cfg_path=a.config, device=a.device)
    elif a.cmd == "followup":
        from .followup import run_all_followup
        run_all_followup(cfg_path=a.config, device=a.device)
    elif a.cmd == "oracle":
        from .report_extras import run_oracle_comparison
        run_oracle_comparison(cfg_path=a.config, device=a.device)
    elif a.cmd == "smil-patched":
        from .report_extras import run_smil_patched
        run_smil_patched(cfg_path=a.config, device=a.device)
    else:
        run(load_config(a.config), a.device, evaluate=(a.cmd == "evaluate"), cfg_path=a.config)


if __name__ == "__main__":
    main()
