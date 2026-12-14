"""Write data/cpu_eval_cache.npz from the Alps table used by config/cpu.yaml.

The cache stores the train, validation, and test rows that CPU evaluate reads, plus the
SHA-256 of data/raw/training_data.p. evaluate uses this file only when the raw table is absent.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import get_data, load_config
from src.receipt import sha256_file


def main():
    cfg = load_config(ROOT / "config/cpu.yaml")
    raw = ROOT / cfg["data"]["path"]
    if not raw.exists():
        raise SystemExit(f"missing {raw}")
    S = get_data(cfg)
    groups = S["groups"]
    out = ROOT / cfg["data"]["eval_cache"]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        dataset_sha256=np.array(sha256_file(raw)),
        group_names=np.array(list(groups)),
        group_columns=np.array([",".join(groups[g]) for g in groups]),
        Xtr=S["Xtr"], ytr=S["ytr"],
        Xva=S["Xva"], yva=S["yva"],
        Xte=S["Xte"], yte=S["yte"], rte=S["rte"],
        meta_site=S["meta_te"]["site"],
        meta_lat=S["meta_te"]["lat"],
        meta_lon=S["meta_te"]["lon"],
        meta_date=np.asarray(S["meta_te"]["date"], dtype=str),
        meta_orbit=S["meta_te"]["orbit"],
    )
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
