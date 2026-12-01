"""Machine-readable receipt + deterministic trace for the progress gate / final system."""
import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "snowdepth-receipt/1"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def trace_hash(actions, reasons):
    """SHA-256 over scenario names and decision arrays (actions, reasons). Floats are excluded on purpose so the
    hash does not depend on the platform's floating point rounding."""
    h = hashlib.sha256()
    for name in sorted(actions):
        h.update(name.encode())
        h.update(np.ascontiguousarray(actions[name], dtype=np.uint8).tobytes())
        h.update(np.ascontiguousarray(reasons[name], dtype=np.uint8).tobytes())
    return h.hexdigest()


def write_trace(path, actions, reasons):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"action__{k}": v for k, v in actions.items()},
                        **{f"reason__{k}": v for k, v in reasons.items()})


def read_trace(path):
    z = np.load(path)
    names = sorted(k[len("action__"):] for k in z.files if k.startswith("action__"))
    return {n: z[f"action__{n}"] for n in names}, {n: z[f"reason__{n}"] for n in names}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), indent=2, sort_keys=True, allow_nan=False))
