"""Usage:
  python -m src run      --config config/smoke.yaml --device cpu    # train + save checkpoints
  python -m src evaluate --config config/cpu.yaml   --device cpu    # cloud-cover sweep (trains if no checkpoint)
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
    sub.add_parser("inspect").add_argument("path")
    a = ap.parse_args()
    if a.cmd == "inspect":
        inspect_netcdf(a.path)
    else:
        run(load_config(a.config), a.device, evaluate=(a.cmd == "evaluate"), cfg_path=a.config)


if __name__ == "__main__":
    main()
