"""Train + evaluate under progressive optical-modality dropout (simulated cloud cover).

Methods:
  concat      trained on all modalities; at test time a dropped optical group is zero-filled (mean imputation)
  moddrop     trained with random optical dropout + learned missing-modality embedding (NOT SMIL yet)
  moddrop_all same, but EVERY modality group is randomly dropped in training (for the drop-one-modality test)
  no_optical  fallback baseline: everything except the optical group
  smil        SMIL (Ma et al. 2021): prior-based reconstruction of the optical embedding, learned feature
              regularisation and Bayesian meta-learning (inner step on rows with optical hidden, outer step
              on rows with optical present). See model.SMILNet for the simplifications.
"""
import glob
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from torch.func import functional_call

from .checker import (
    DEFAULT_CONSISTENCY_FPR, DEFAULT_EMBED_COLLAPSE_FPR, OBLIGATIONS, Thresholds,
    fit_optical_consistency, fit_sar_limits, group_columns, select_embed_collapse_thresholds,
    select_vmax,
)
from .data import GROUPS, load_alps, load_cpu_eval_cache, load_netcdf, make_synthetic
from .gate import REPAIR
from .injection import inject
from .receipt import SCHEMA, sha256_file, trace_hash, write_json, write_trace
from .system import Z95, build_claims, run_system, run_ungated, scenario_metrics, standardize

from .model import GradBlendNet, MultiModalNet, SMILNet, gaussian_nll

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_data(cfg):
    """Returns a dict: Xtr ytr Xva yva Xte yte rte groups meta_te (val may be empty)."""
    d = cfg["data"]
    if d["source"] == "synthetic":
        X, y, site = make_synthetic(d["n_sites"], d["samples_per_site"], cfg["seed"])
        n = d["n_sites"]
        te, va = site == n - 1, site == n - 2
        tr = ~(te | va)
        meta = {"site": site[te], "lat": np.zeros(te.sum()), "lon": np.zeros(te.sum()),
                "date": np.array(["synthetic"] * te.sum()), "orbit": np.zeros(te.sum(), int)}
        return dict(Xtr=X[tr], ytr=y[tr], Xva=X[va], yva=y[va], Xte=X[te], yte=y[te],
                    rte=np.full(te.sum(), np.nan, np.float32), groups=GROUPS, meta_te=meta)
    if d["source"] == "alps":
        cache = d.get("eval_cache")
        if not Path(d["path"]).exists() and cache and Path(cache).exists():
            print(f"  alps: raw table missing; using cached evaluation slice {cache}")
            return load_cpu_eval_cache(cache)
        if not Path(d["path"]).exists():
            raise FileNotFoundError(
                f"Alps table not found at {d['path']}. Download it during setup, or keep {cache} in the repository."
            )
        X, y, ref, fold, _, groups, meta = load_alps(d["path"])
        test = np.isin(fold, d["test_folds"])
        val = np.isin(fold, d.get("val_folds", []))
        tr = np.flatnonzero(~(test | val))
        cap = d.get("max_train_samples")
        if cap and len(tr) > cap:
            tr = np.sort(np.random.default_rng(cfg["seed"]).choice(tr, cap, replace=False))
        print(f"  alps: train {len(tr)} val {val.sum()} test {test.sum()} (val folds {d.get('val_folds', [])}, test folds {d['test_folds']})")
        return dict(Xtr=X[tr], ytr=y[tr], Xva=X[val], yva=y[val], Xte=X[test], yte=y[test], rte=ref[test],
                    groups=groups, meta_te={k: v[test] for k, v in meta.items()})
    files = sorted(glob.glob(d["glob"]))
    if not files:
        raise FileNotFoundError(f"No NetCDF files match {d['glob']}")
    parts = {"train": ([], [], []), "test": ([], [], [])}
    for f in files:
        stem = Path(f).stem
        Xi, yi, ri = load_netcdf(f, d["dims"], d["max_samples_per_file"], cfg["seed"],
                                 d.get("lidar_dates", {}).get(stem), d.get("drop_wet", False),
                                 d.get("lidar_window_hours", 24))
        k = "test" if any(s in stem for s in d["test_name_contains"]) else "train"
        for lst, a in zip(parts[k], (Xi, yi, ri)):
            lst.append(a)
        print(f"  {stem}: {len(yi)} samples -> {k}")
    if not parts["test"][0] or not parts["train"][0]:
        raise ValueError("Need at least one train and one test file (check test_name_contains).")
    cat = lambda k, i: np.concatenate(parts[k][i])
    return dict(Xtr=cat("train", 0), ytr=cat("train", 1), Xva=np.zeros((0, cat("train", 0).shape[1]), np.float32),
                yva=np.zeros(0, np.float32), Xte=cat("test", 0), yte=cat("test", 1), rte=cat("test", 2),
                groups=GROUPS, meta_te=None)


def ckpt_path(cfg, method, seed, fold=None):
    tag = f"_f{fold}" if fold is not None else ""
    return Path(cfg["out_dir"]) / f"{cfg['name']}_{method}{tag}_s{seed}.pt"


def make_model(cfg, method, groups, device):
    if method == "smil":
        return SMILNet(groups, cfg["model"]["hidden"], cfg.get("smil", {}).get("n_priors", 8)).to(device)
    if method == "gradblend":
        return GradBlendNet(groups, cfg["model"]["hidden"]).to(device)
    return MultiModalNet(groups, cfg["model"]["hidden"], use_token=method.startswith("moddrop")).to(device)
def kmeans(x, k, iters=15, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = x[torch.randperm(len(x), generator=g)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(1)
        for j in range(k):
            if (a == j).any():
                c[j] = x[a == j].mean(0)
    return c


def fit_scaler(Xtr):
    """Per-column mean and std for standardisation. Constant training columns (std < 1e-6)
    keep scale 1.0 instead of 1e-6 so an unseen test indicator (e.g. a rare snowclass one-hot)
    stays O(1) rather than exploding to 1e6."""
    mean = Xtr.mean(0)
    s = Xtr.std(0)
    std = np.where(s < 1e-6, np.ones_like(s), s)
    return mean, std


def train_smil(Xtr, ytr, cfg, seed, device, groups, fold=None):
    """Bayesian meta-learning (paper Alg. 1): meta-train on modality-incomplete rows D_m, meta-test and
    meta-update on modality-complete rows D_f. Rows are split at random by smil.missing_frac."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sm, t = cfg.get("smil", {}), cfg["train"]
    mean, std = fit_scaler(Xtr)
    Xt = torch.tensor((Xtr - mean) / std, device=device)
    yt = torch.tensor(ytr, device=device)
    perm = rng.permutation(len(yt))
    n_m = int(sm.get("missing_frac", 0.5) * len(yt))
    idx_m, idx_f = perm[:n_m], perm[n_m:]
    model = make_model(cfg, "smil", groups, device)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    theta = [k for k, _ in model.named_parameters() if k.split(".")[0] not in ("recon", "reg")]
    alpha, lam, bs = sm.get("inner_lr", 0.01), sm.get("kl_weight", 1e-3), t["batch_size"]
    steps = int(np.ceil(len(idx_f) / bs))
    for epoch in range(t["epochs"]):
        model.eval()
        with torch.no_grad():                                   # modality priors: K-means on complete rows
            sub = torch.tensor(rng.choice(idx_f, min(20000, len(idx_f)), replace=False), device=device)
            model.priors.copy_(kmeans(model.optical_embedding(Xt[sub]), model.priors.shape[0], seed=seed))
        model.train()
        total = 0.0
        for _ in range(steps):
            bm = torch.tensor(rng.choice(idx_m, bs), device=device)
            bf = torch.tensor(rng.choice(idx_f, bs), device=device)
            params = dict(model.named_parameters())
            m, lv, kl = functional_call(model, params, (Xt[bm],), {"missing": True})       # meta-train
            inner = gaussian_nll(m, lv, yt[bm]) + lam * kl
            grads = torch.autograd.grad(inner, [params[k] for k in theta], create_graph=True, allow_unused=True)
            fast = {**params, **{k: params[k] - alpha * g for k, g in zip(theta, grads) if g is not None}}
            m, lv, kl = functional_call(model, fast, (Xt[bf],), {"missing": False})        # meta-test
            loss = gaussian_nll(m, lv, yt[bf]) + lam * kl
            opt.zero_grad(); loss.backward(); opt.step()                                    # meta-update theta, psi
            total += loss.item()
        print(f"  [smil s{seed}] epoch {epoch + 1}/{t['epochs']} meta-loss={total / steps:.4f}")
    path = ckpt_path(cfg, "smil", seed, fold=fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "mean": mean, "std": std}, path)
    return model, mean, std

@torch.no_grad()
def predict(model, xt, mask, n_samples=4):
    """(mean, logvar). SMIL averages several sampled reconstructions of the missing optical embedding."""
    if not isinstance(model, SMILNet):
        return model(xt, mask)[:2]
    ms, vs = [], []
    for _ in range(n_samples):
        m, lv, _ = model(xt, mask, sample_w=True, sample_r=False)
        ms.append(m); vs.append(torch.exp(lv))
    ms, vs = torch.stack(ms), torch.stack(vs)
    return ms.mean(0), torch.log(vs.mean(0) + ms.var(0, unbiased=False) + 1e-8)


def train_gradblend(Xtr, ytr, cfg, seed, device, groups, fold=None):
    """Wang-style gradient blending: fusion NLL + weighted per-modality aux NLLs.

    Blend weights are re-estimated each epoch from a seeded holdout of the training split
    (not the spatial val/test folds), using per-modality overfitting = max(NLL_holdout - NLL_train, 0).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t = cfg["train"]
    mean, std = fit_scaler(Xtr)
    Xt = torch.tensor((Xtr - mean) / std, device=device)
    yt = torch.tensor(ytr, device=device)
    n = len(yt)
    hold = max(1, int(0.1 * n))
    perm0 = rng.permutation(n)
    idx_h, idx_t = perm0[:hold], perm0[hold:]
    model = make_model(cfg, "gradblend", groups, device)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    opt_i = list(groups).index("optical")
    names = list(groups)

    def _nll_aux(split, g, mask_fn):
        model.eval()
        with torch.no_grad():
            b = torch.tensor(split[: min(4096, len(split))], device=device)
            mask = mask_fn(len(b))
            m, lv = model.aux_forward(Xt[b], mask)[g]
            return gaussian_nll(m, lv, yt[b]).item()

    for epoch in range(t["epochs"]):
        # Re-estimate blend weights from train vs holdout aux NLLs
        overs = []
        for gi, g in enumerate(names):
            def mask_only(bs, gi=gi):
                m = torch.zeros(bs, len(names), device=device)
                m[:, gi] = 1.0
                return m
            ntr = _nll_aux(idx_t, g, mask_only)
            nho = _nll_aux(idx_h, g, mask_only)
            overs.append(max(nho - ntr, 0.0))
        w = 1.0 / (np.asarray(overs) + 1e-3)
        model.set_blend_weights(w)

        model.train()
        perm = rng.permutation(idx_t)
        total = 0.0
        for i in range(0, len(perm), t["batch_size"]):
            b = torch.tensor(perm[i:i + t["batch_size"]], device=device)
            mask = torch.ones(len(b), len(groups), device=device)
            # mild optical dropout so missing-token path is trained
            mask[:, opt_i] = (torch.rand(len(b), device=device) > t.get("optical_drop_prob", 0.5)).float()
            m, lv = model(Xt[b], mask)
            loss = gaussian_nll(m, lv, yt[b])
            aux = model.aux_forward(Xt[b], mask)
            for gi, g in enumerate(names):
                loss = loss + float(model.blend_w[gi]) * gaussian_nll(aux[g][0], aux[g][1], yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(b)
        print(f"  [gradblend s{seed}] epoch {epoch + 1}/{t['epochs']} loss={total / max(len(idx_t), 1):.4f} "
              f"w={np.round(model.blend_w.detach().cpu().numpy(), 3).tolist()}")
    path = ckpt_path(cfg, "gradblend", seed, fold=fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "mean": mean, "std": std,
                "blend_w": model.blend_w.detach().cpu().numpy()}, path)
    return model, mean, std


def train_one(method, Xtr, ytr, cfg, seed, device, groups, fold=None):
    if method == "smil":
        return train_smil(Xtr, ytr, cfg, seed, device, groups, fold=fold)
    if method == "gradblend":
        return train_gradblend(Xtr, ytr, cfg, seed, device, groups, fold=fold)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt_i = list(groups).index("optical")
    mean, std = fit_scaler(Xtr)
    Xt = torch.tensor((Xtr - mean) / std, device=device)
    yt = torch.tensor(ytr, device=device)
    t = cfg["train"]
    model = make_model(cfg, method, groups, device)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    for epoch in range(t["epochs"]):
        model.train()
        perm = rng.permutation(len(yt))
        total = 0.0
        for i in range(0, len(perm), t["batch_size"]):
            b = torch.tensor(perm[i:i + t["batch_size"]], device=device)
            mask = torch.ones(len(b), len(groups), device=device)
            if method == "moddrop":
                mask[:, opt_i] = (torch.rand(len(b), device=device) > t["optical_drop_prob"]).float()
            elif method == "moddrop_all":
                mask = (torch.rand(len(b), len(groups), device=device) > t.get("group_drop_prob", 0.3)).float()
            elif method == "no_optical":
                mask[:, opt_i] = 0.0
            m, lv = model(Xt[b], mask)
            loss = gaussian_nll(m, lv, yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(b)
        print(f"  [{method} s{seed}] epoch {epoch + 1}/{t['epochs']} nll={total / len(yt):.4f}")
    path = ckpt_path(cfg, method, seed, fold=fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "mean": mean, "std": std}, path)
    return model, mean, std


def load_one(method, cfg, seed, device, groups, fold=None):
    ck = torch.load(ckpt_path(cfg, method, seed, fold=fold), map_location=device, weights_only=False)
    model = make_model(cfg, method, groups, device)
    model.load_state_dict(ck["state"])
    return model, ck["mean"], ck["std"]


def scores(pred, y):
    err = pred - y
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {"rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean()),
            "bias": float(err.mean()),
            "r2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
            "corr": float(np.corrcoef(pred, y)[0, 1]) if np.std(pred) > 0 and np.std(y) > 0 else float("nan")}


def reference_rows(ytr, yte, ref):
    """Context: predict-the-training-mean, and the file's own retrieved snow depth (never a model input)."""
    rows = {"train_mean_predictor": scores(np.full_like(yte, ytr.mean()), yte)}
    ok = np.isfinite(ref)
    if ok.any():
        rows["file_snow_depth_retrieval"] = scores(ref[ok], yte[ok])
    return rows


@torch.no_grad()
def metrics_at(model, mean, std, Xte, yte, p, seed, device, groups, method):
    """Drop optical for a random fraction p of test samples (simulated cloud cover)."""
    model.eval()
    opt_i = list(groups).index("optical")
    rng = np.random.default_rng(1000 + seed)
    n = len(yte)
    mask = torch.ones(n, len(groups), device=device)
    keep = np.zeros(n) if method == "no_optical" else (rng.random(n) >= p).astype(np.float32)
    mask[:, opt_i] = torch.tensor(keep, dtype=torch.float32, device=device)
    m, lv = predict(model, torch.tensor((Xte - mean) / std, device=device), mask)
    m, sd = m.cpu().numpy(), torch.exp(0.5 * lv).cpu().numpy()
    out = scores(m, yte)
    out.update({"ci95_coverage": float((np.abs(m - yte) <= 1.96 * sd).mean()),
                "ci95_width": float((2 * 1.96 * sd).mean())})
    return out


@torch.no_grad()
def metrics_drop_group(model, mean, std, Xte, yte, device, groups, method, g):
    """All samples: group `g` removed (g=None -> nothing removed). no_optical always has optical removed."""
    model.eval()
    mask = torch.ones(len(yte), len(groups), device=device)
    if method == "no_optical":
        mask[:, list(groups).index("optical")] = 0.0
    if g is not None:
        mask[:, list(groups).index(g)] = 0.0
    m, lv = predict(model, torch.tensor((Xte - mean) / std, device=device), mask)
    return scores(m.cpu().numpy(), yte)


def torch_predict_fn(model, device, n_samples=4, batch=20000):
    def fn(Z, mask):
        ms, ss = [], []
        for i in range(0, len(Z), batch):
            m, lv = predict(model, torch.tensor(Z[i:i + batch], device=device),
                            torch.tensor(mask[i:i + batch], device=device), n_samples)
            ms.append(m.cpu().numpy()); ss.append(torch.exp(0.5 * lv).cpu().numpy())
        return np.concatenate(ms).astype(np.float64), np.concatenate(ss).astype(np.float64)
    return fn


@torch.no_grad()
def torch_embed_fn(model, device, batch=20000):
    """Deterministic (sample_w=False) per-group embeddings for the A1 collapse check."""
    def fn(Z, mask):
        chunks = None
        for i in range(0, len(Z), batch):
            zt = torch.tensor(Z[i:i + batch], device=device)
            mt = torch.tensor(mask[i:i + batch], device=device)
            emb = model.group_embeddings(zt, mt, **({"sample_w": False} if isinstance(model, SMILNet) else {}))
            if chunks is None:
                chunks = {g: [] for g in emb}
            for g, e in emb.items():
                chunks[g].append(e.detach().cpu().numpy())
        return {g: np.concatenate(vs).astype(np.float64) for g, vs in chunks.items()}
    return fn


def fit_embed_thresholds_on_val(model, mean, std, Xva, groups, device, fpr_target):
    """Repair-path optical embeddings on CLEAN val -> collapse thresholds (never uses fold 5)."""
    if len(Xva) == 0:
        return 0.0, 0.0
    embed_fn = torch_embed_fn(model, device)
    Z = standardize(Xva, mean, std)
    mask = np.ones((len(Xva), len(groups)), dtype=np.float32)
    mask[:, list(groups).index("optical")] = 0.0
    emb = embed_fn(Z, mask)
    return select_embed_collapse_thresholds(emb["optical"], fpr_target=fpr_target)


def run_system_eval(cfg, cfg_path, device, S, bundle):
    """Checker + fail-closed gate + failure injection on the held-out test split -> receipt, trace, results."""
    sc = cfg["system"]
    groups, (model, mean, std) = S["groups"], bundle
    if len(S["yva"]) == 0:
        raise ValueError("system evaluation needs a validation split (data.val_folds)")
    model.eval()
    torch.manual_seed(cfg["seed"])
    fn = torch_predict_fn(model, device)
    efn = torch_embed_fn(model, device)
    cols = group_columns(groups)
    tol = sc.get("tolerance", 0.2)
    consist_fpr = sc.get("optical_consistency_fpr", DEFAULT_CONSISTENCY_FPR)
    embed_fpr = sc.get("embed_collapse_fpr", DEFAULT_EMBED_COLLAPSE_FPR)
    sar_lo, sar_hi = fit_sar_limits(S["Xtr"], cols["sar"])
    ev, sv = run_ungated(S["Xva"], fn, mean, std, groups)
    lo_v = np.clip(ev - Z95 * sv, 0, None)
    v_max, q = select_vmax(ev + Z95 * sv - lo_v, ev - S["yva"], tol)
    # Optical consistency: ridge on train, residual max on clean val (not on silent_optical injection)
    consist = fit_optical_consistency(S["Xtr"], S["Xva"], groups, fpr_target=consist_fpr)
    embed_min_dim_std, embed_min_eff_rank = fit_embed_thresholds_on_val(
        model, mean, std, S["Xva"], groups, device, embed_fpr)
    thr = Thresholds(
        v_max=v_max, sar_lo=sar_lo, sar_hi=sar_hi, tolerance=tol,
        embed_min_dim_std=embed_min_dim_std, embed_min_eff_rank=embed_min_eff_rank,
        embed_collapse_fpr_target=embed_fpr, **consist,
    )
    Xte, yte, meta = S["Xte"], S["yte"], S["meta_te"]
    clean_est, _ = run_ungated(Xte, fn, mean, std, groups)
    train_min = S["Xtr"].min(0)
    scenarios, actions, reasons, results = {}, {}, {}, {}
    for i, spec in enumerate(sc["scenarios"]):
        name = spec["name"]
        inj = {k: v for k, v in spec.items() if k != "name"}
        Xi, flags = inject(Xte, groups, inj, cfg["seed"] + 100 * (i + 1), train_min) if inj else (Xte, {})
        res = run_system(Xi, fn, mean, std, groups, thr, embed_fn=efn)
        ung, _ = run_ungated(Xi, fn, mean, std, groups)
        scenarios[name] = {"injection": inj, **scenario_metrics(res, yte, clean_est, ung, flags, thr)}
        actions[name], reasons[name], results[name] = res["action"], res["reason"], res
    d = cfg["data"]
    doi = "10.5281/zenodo.13342108" if d["source"] == "alps" else "synthetic"
    if d["source"] == "alps" and Path(d["path"]).exists():
        dataset_sha256 = sha256_file(d["path"])
    elif d["source"] == "alps":
        dataset_sha256 = S.get("dataset_sha256") or "cached-eval-slice"
    else:
        dataset_sha256 = "synthetic"
    ctx = {"doi": doi, "dataset_sha256": dataset_sha256,
           "config_sha256": sha256_file(cfg_path)}
    claims = build_claims(results["clean"], meta, range(min(3, len(yte))), ctx)
    rep_scn = next((n for n in results if (results[n]["action"] == REPAIR).any()), None)
    if rep_scn:
        rows = np.flatnonzero(results[rep_scn]["action"] == REPAIR)[:2]
        claims += build_claims(results[rep_scn], meta, rows, ctx)
    trace_path = Path(sc["trace"])
    write_trace(trace_path, actions, reasons)
    clean_false_flag = scenarios["clean"]["policy"].get("false_flag_optical_inconsistent_on_clean_rows")
    receipt = {
        "schema": SCHEMA,
        "config": {"name": cfg["name"], "path": str(cfg_path), "sha256": ctx["config_sha256"], "seed": cfg["seed"]},
        "dataset": {"source": d["source"], "doi": doi, "sha256": ctx["dataset_sha256"], "n_train": len(S["ytr"]),
                    "n_val": len(S["yva"]), "n_test": len(yte), "val_folds": d.get("val_folds"),
                    "test_folds": d.get("test_folds")},
        "model": {"method": sc.get("model", "smil"), "hidden": cfg["model"]["hidden"], "seed": cfg["seed"],
                  "repair": "optical group masked; optical embedding imputed by the model's missing-modality path; "
                            "repair blocked if imputed optical embedding collapses (A1)"},
        "thresholds": {
            **thr.to_dict(),
            "v_max_selected_at_quantile": q,
            "selected_on": "validation fold, clean inputs",
            "optical_consistency_note": (
                "ridge fitted on train folds; score = standardized one-sided residual L2 "
                "(optical lower than SAR/terrain/season predict); "
                "resid_max = (1-fpr) quantile of CLEAN val scores; "
                "never trained on silent_optical injection"
            ),
            "embed_collapse_note": (
                "min dim-std and participation-ratio = fpr-quantile of CLEAN val repair-path optical embeddings"
            ),
        },
        "obligations": {"definitions": OBLIGATIONS, "audited_in": "scenarios.*.policy.obligation_violations_among_issued"},
        "scenarios": scenarios,
        "claims_sample": claims,
        "trace": {"file": trace_path.name, "n_queries": int(len(yte)), "sha256": trace_hash(actions, reasons),
                  "note": "hash covers action and reason arrays only (platform-independent)"},
        "policy_summary": {
            "false_flag_optical_inconsistent_on_clean": clean_false_flag,
            "deferral_rate_clean": scenarios["clean"]["policy"]["deferral_rate"],
        },
        "known_limitations": [
            "optical group is snow-cover products (IMS binary mask and cumulative features), not raw Sentinel-2",
            "optical consistency uses a linear ridge one-sided residual; silent 'no snow' often mimics natural no-snow, so detection at 1% clean FPR is partial (~0.2), not near 1.0",
            "many consistency-flagged rows are deferred by v_max after repair (wide SMIL intervals), so Repair count << checker flags",
            "A1 embed-collapse thresholds come from clean val repair-path embeddings; on this SMIL checkpoint they rarely fire",
            "SMIL non-optical group embeddings in the receipt are obs-encoder views with other groups zeroed",
            "cloud is injected as independent per-query loss of the whole optical group",
            "one held-out test fold; thresholds tuned on one validation fold; never on fold 5",
        ],
    }
    write_json(sc["receipt"], receipt)
    print(f"\nreceipt: {sc['receipt']}  trace: {trace_path}  v_max={v_max:.3f} (q={q:.2f}) tolerance={tol} m")
    print(f"  opt_consist resid_max={thr.opt_consist_resid_max:.4f} (fpr={consist_fpr})  "
          f"embed_min_dim_std={embed_min_dim_std:.4g} embed_min_eff_rank={embed_min_eff_rank:.4g} (fpr={embed_fpr})")
    if clean_false_flag is not None:
        print(f"  clean false-flag (optical inconsistent): {clean_false_flag:.4f}")
    print(f"{'scenario':26s} {'PRED':>6s} {'REP':>6s} {'DEFER':>6s} {'FA gated':>9s} {'FA ungated':>11s} {'RMSE issued':>12s}  detection")
    for n, r in scenarios.items():
        c, p, t = r["counts"], r["policy"], r["task_performance_issued_claims"]
        rm = f"{t['rmse']:.3f}" if t["rmse"] is not None else "n/a"
        det = ", ".join(f"{k}={v:.2f}" for k, v in p["failure_detection_rate"].items() if v is not None) or "-"
        print(f"{n:26s} {c['PREDICT']:6d} {c['REPAIR']:6d} {c['DEFER']:6d} {p['false_admission_rate_gated']:9.3f} "
              f"{p['false_admission_rate_ungated']:11.3f} {rm:>12s}  {det}")


def run(cfg, device="cpu", evaluate=False, cfg_path="config/cpu.yaml"):
    """Train (or load) every method, sweep cloud loss, then run the full checker/gate system -> receipt."""
    t0 = time.time()
    stage = {}
    torch.set_num_threads(cfg.get("threads", 4))
    S = get_data(cfg)
    Xtr, ytr, Xte, yte, rte, groups = S["Xtr"], S["ytr"], S["Xte"], S["yte"], S["rte"], S["groups"]
    stage["load_data_s"] = round(time.time() - t0, 1)
    print(f"train={len(ytr)} val={len(S['yva'])} test={len(yte)} features={Xtr.shape[1]}")
    results, drop_one, bundles = {}, {}, {}
    t1 = time.time(); t_sweep = 0.0
    for method in cfg["eval"]["methods"]:
        for seed in cfg["seeds"]:
            if evaluate and ckpt_path(cfg, method, seed).exists():
                model, mean, std = load_one(method, cfg, seed, device, groups)
            else:
                model, mean, std = train_one(method, Xtr, ytr, cfg, seed, device, groups)
            bundles[(method, seed)] = (model, mean, std)
            if evaluate:
                ts = time.time()
                for p in cfg["eval"]["cloud_levels"]:
                    results.setdefault(method, {}).setdefault(str(p), []).append(
                        metrics_at(model, mean, std, Xte, yte, p, seed, device, groups, method))
                for g in [None] + list(groups):
                    drop_one.setdefault(method, {}).setdefault(str(g), []).append(
                        metrics_drop_group(model, mean, std, Xte, yte, device, groups, method, g))
                t_sweep += time.time() - ts
    stage["train_or_load_models_s"] = round(time.time() - t1 - t_sweep, 1)
    stage["cloud_sweep_s"] = round(t_sweep, 1)
    out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    if evaluate:
        summary = {m: {p: {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
                       for p, rs in lv.items()} for m, lv in results.items()}
        refs = reference_rows(ytr, yte, rte)
        d1 = {m: {g: {k: float(np.mean([r[k] for r in rs])) for k in ("rmse", "mae", "r2")}
                  for g, rs in gv.items()} for m, gv in drop_one.items()}
        (out / f"{cfg['name']}_results.json").write_text(
            json.dumps({"models": summary, "drop_one_modality": d1, "reference": refs}, indent=2))
        print(f"\nreference rows (test n={len(yte)}):")
        for k, r in refs.items():
            print(f"  {k:26s} RMSE {r['rmse']:.3f} MAE {r['mae']:.3f} bias {r['bias']:+.3f} R2 {r['r2']:.3f} corr {r['corr']:.2f}")
        print(f"\n{'method':10s} {'cloud':>5s} {'RMSE':>7s} {'MAE':>7s} {'bias':>7s} {'R2':>7s} {'corr':>6s} {'CI cov':>7s}")
        for m, lv in summary.items():
            for p, s in lv.items():
                print(f"{m:10s} {float(p):5.2f} {s['rmse']:7.3f} {s['mae']:7.3f} {s['bias']:+7.3f} {s['r2']:7.3f} {s['corr']:6.2f} {s['ci95_coverage']:7.2f}")
        print("\ndrop-one-modality RMSE (m):  none = all present")
        gs = ["None"] + list(groups)
        print(f"{'method':12s}" + "".join(f"{g:>10s}" for g in gs))
        for m, gv in d1.items():
            print(f"{m:12s}" + "".join(f"{gv[g]['rmse']:10.3f}" for g in gs))
    if "system" in cfg:
        t2 = time.time()
        run_system_eval(cfg, cfg_path, device, S, bundles[(cfg["system"].get("model", "smil"), cfg["seeds"][0])])
        stage["checker_gate_failure_injection_s"] = round(time.time() - t2, 1)
    compute = {"wall_seconds": round(time.time() - t0, 1), "stage_seconds": stage, "threads": cfg.get("threads", 4),
               "cpu_cores_available": __import__("os").cpu_count(),
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                    / (1024 * 1024 if __import__("sys").platform == "darwin" else 1024), 1),
               "device": device,
               "config": str(cfg_path), "mode": "evaluate" if evaluate else "run"}
    (out / f"{cfg['name']}_compute.json").write_text(json.dumps(compute, indent=2))
    if cfg.get("compute_json"):
        Path(cfg["compute_json"]).write_text(json.dumps(compute, indent=2))
    print("compute:", compute)
