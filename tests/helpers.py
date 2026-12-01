import numpy as np

GROUPS = {"sar": ["a", "b"], "optical": ["o1", "o2"], "terrain": ["t"]}


def make_X(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 5)).astype(np.float64)


class DummyModel:
    """Stands in for the network: records the masks it was called with."""
    def __init__(self):
        self.calls = []

    def __call__(self, Z, mask):
        self.calls.append((Z.copy(), mask.copy()))
        m = np.abs(Z[:, 0]) * 0.1 + 0.5 * mask[:, 1]          # depends on the optical mask
        return m, np.full(len(Z), 0.05)
