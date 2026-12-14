import numpy as np

GROUPS = {"sar": ["a", "b"], "optical": ["o1", "o2"], "terrain": ["t"], "season": ["doy"]}


def make_X(n=200, seed=0):
    """Synthetic rows with a weak linear optical ~ SAR+terrain+season relation for consistency tests."""
    rng = np.random.default_rng(seed)
    sar = rng.normal(size=(n, 2))
    terrain = rng.normal(size=(n, 1))
    season = rng.normal(size=(n, 1))
    # Optical roughly predictable from other evidence (+ small noise)
    o1 = 0.5 * sar[:, 0] - 0.3 * sar[:, 1] + 0.4 * terrain[:, 0] + 0.2 * season[:, 0] + 0.05 * rng.normal(size=n)
    o2 = -0.2 * sar[:, 0] + 0.6 * terrain[:, 0] + 0.3 * season[:, 0] + 0.05 * rng.normal(size=n)
    return np.column_stack([sar, o1, o2, terrain, season]).astype(np.float64)


class DummyModel:
    """Stands in for the network: records the masks it was called with."""
    def __init__(self, embed=None):
        self.calls = []
        self.embed = embed  # optional [H] template; if set, embed_fn uses it

    def __call__(self, Z, mask):
        self.calls.append((Z.copy(), mask.copy()))
        m = np.abs(Z[:, 0]) * 0.1 + 0.5 * mask[:, 1]          # depends on the optical mask
        return m, np.full(len(Z), 0.05)


def dummy_embed_fn(template, collapsed_rows=None):
    """Return an embed_fn that yields a healthy optical embedding, or a collapsed one on given rows."""
    collapsed_rows = set(collapsed_rows or [])
    healthy = np.asarray(template, dtype=np.float64)

    def fn(Z, mask):
        n, h = len(Z), len(healthy)
        E = np.tile(healthy, (n, 1))
        # Row index is not known here; collapse the whole batch when requested via template==0
        if collapsed_rows == {"all"}:
            E[:] = 0.0
        return {
            "optical": E,
            "sar": np.tile(healthy, (n, 1)),
            "terrain": np.tile(healthy, (n, 1)),
            "season": np.tile(healthy, (n, 1)),
        }
    return fn
