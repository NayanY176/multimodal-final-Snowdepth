"""Spatial fold rotation for Alps 5-fold evaluation.

Rule (documented): for test fold k in {1..5}, validation fold = ((k - 2) mod 5) + 1
(i.e. the previous fold, wrapping). Train = the remaining three folds.
Example: k=5 -> val=4, train={1,2,3}; k=1 -> val=5, train={2,3,4}.
Thresholds are always fit on the validation fold of that rotation — never on the test fold.
"""
from __future__ import annotations

import numpy as np

FOLDS = (1, 2, 3, 4, 5)


def val_fold_for_test(test_fold: int) -> int:
    """Validation fold for a given test fold (never equal)."""
    if test_fold not in FOLDS:
        raise ValueError(f"test_fold must be in {FOLDS}, got {test_fold}")
    return ((test_fold - 2) % 5) + 1


def train_folds_for(test_fold: int, val_fold: int | None = None) -> list[int]:
    val_fold = val_fold_for_test(test_fold) if val_fold is None else val_fold
    if val_fold == test_fold:
        raise ValueError("validation fold must be distinct from test fold")
    return [f for f in FOLDS if f not in (test_fold, val_fold)]


def rotations(folds=FOLDS):
    """Yield (test_fold, val_fold, train_folds) for each rotation."""
    for k in folds:
        v = val_fold_for_test(k)
        yield k, v, train_folds_for(k, v)


def split_alps_by_folds(X, y, ref, fold, meta, test_fold, val_fold, max_train_samples, seed):
    """Build train/val/test arrays for one rotation. Caps train with a seeded sample."""
    te = fold == test_fold
    va = fold == val_fold
    tr_idx = np.flatnonzero(~(te | va))
    if max_train_samples and len(tr_idx) > max_train_samples:
        tr_idx = np.sort(np.random.default_rng(seed).choice(tr_idx, max_train_samples, replace=False))
    return dict(
        Xtr=X[tr_idx], ytr=y[tr_idx],
        Xva=X[va], yva=y[va],
        Xte=X[te], yte=y[te], rte=ref[te],
        meta_te={k: v[te] for k, v in meta.items()},
        test_fold=int(test_fold), val_fold=int(val_fold),
        train_folds=train_folds_for(test_fold, val_fold),
        n_train=int(len(tr_idx)), n_val=int(va.sum()), n_test=int(te.sum()),
    )
