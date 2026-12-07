"""Fail-closed action gate: Predict / Repair / Defer."""
import numpy as np

PREDICT, REPAIR, DEFER = 0, 1, 2
ACTIONS = ["PREDICT", "REPAIR", "DEFER"]
R_OK, R_BOTH_FAIL, R_SAR_ONLY, R_WIDE, R_EMBED_COLLAPSE = 0, 1, 2, 3, 4
REASONS = ["ok", "sar_invalid_and_optical_missing", "sar_invalid_unenumerated_state",
           "interval_wider_than_v_max", "imputed_optical_embedding_collapsed"]


def initial_action(d, sar_ok):
    """Predict: optical + SAR pass. Repair: optical fails, SAR passes. Everything else defers
    (including SAR failing while optical passes: that state is not enumerated, so it fails closed).

    Optical failure (d=1) covers both missing optical inputs and optical-consistency failure.
    """
    act = np.full(len(d), DEFER, dtype=np.uint8)
    reason = np.zeros(len(d), dtype=np.uint8)
    act[(d == 0) & sar_ok] = PREDICT
    act[(d == 1) & sar_ok] = REPAIR
    reason[(d == 1) & ~sar_ok] = R_BOTH_FAIL
    reason[(d == 0) & ~sar_ok] = R_SAR_ONLY
    return act, reason


def apply_interval_check(act, reason, width_ok):
    """A claim (predicted or repaired) whose interval is wider than v_max is withheld."""
    act, reason = act.copy(), reason.copy()
    bad = (act != DEFER) & ~width_ok
    act[bad] = DEFER
    reason[bad] = R_WIDE
    return act, reason


def apply_embed_collapse_check(act, reason, collapsed):
    """A1: if the imputed optical embedding collapses, block repair and defer the query."""
    act, reason = act.copy(), reason.copy()
    bad = (act == REPAIR) & collapsed
    act[bad] = DEFER
    reason[bad] = R_EMBED_COLLAPSE
    return act, reason
