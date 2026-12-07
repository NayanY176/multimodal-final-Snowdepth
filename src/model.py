"""Compact multimodal regression network (CPU-friendly, ~a few thousand parameters).

One small MLP encoder per modality -> fused by concatenation -> head predicting (mean, log-variance)
of snow depth. A confidence interval is mean +/- 1.96 * sigma.

Missing modalities are handled by a per-sample mask [B, G]:
  use_token=False : masked inputs are zero-filled (= training-mean imputation after standardisation).
                    Used for the 'concat' baseline.
  use_token=True  : masked modality embeddings are replaced by a learned vector. Trained with random
                    modality dropout ('moddrop'). This is a simple missing-modality baseline, NOT
                    the SMIL algorithm -- SMIL (feature reconstruction / meta-learning) is the next step.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import group_slices


class MultiModalNet(nn.Module):
    def __init__(self, groups, hidden=32, use_token=False, dropout=0.1):
        super().__init__()
        self.names = list(groups)
        self.slices = group_slices(groups)
        self.use_token = use_token
        self.enc = nn.ModuleDict({
            g: nn.Sequential(nn.Linear(len(c), hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
            for g, c in groups.items()})
        self.token = nn.ParameterDict({g: nn.Parameter(torch.zeros(hidden)) for g in groups})
        self.head = nn.Sequential(nn.Linear(hidden * len(groups), 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, 2))

    def group_embeddings(self, x, mask=None):
        """Per-group embeddings [B, H]; masked groups use the learned token when use_token=True."""
        if mask is None:
            mask = torch.ones(x.shape[0], len(self.names), device=x.device)
        out = {}
        for i, g in enumerate(self.names):
            m = mask[:, i:i + 1]
            xg = x[:, self.slices[g]]
            if self.use_token:
                out[g] = m * self.enc[g](xg) + (1 - m) * self.token[g]
            else:
                out[g] = self.enc[g](xg * m)
        return out

    def forward(self, x, mask=None):
        """x: [B, F] standardised features; mask: [B, G] with 1 = modality present."""
        if mask is None:
            mask = torch.ones(x.shape[0], len(self.names), device=x.device)
        zs = [self.group_embeddings(x, mask)[g] for g in self.names]
        out = self.head(torch.cat(zs, dim=-1))
        mean = F.softplus(out[:, 0])                 # snow depth >= 0 by construction
        logvar = out[:, 1].clamp(-6.0, 4.0)
        return mean, logvar


def gaussian_nll(mean, logvar, y):
    return 0.5 * (logvar + (y - mean) ** 2 * torch.exp(-logvar)).mean()


class GradBlendNet(MultiModalNet):
    """Gradient-blending multimodal regressor (Wang et al., 2020 — CPU-friendly adaptation).

    Shared per-group encoders + fusion head (as MultiModalNet with learned missing tokens),
    plus a per-modality auxiliary head. Training blends the main NLL with weighted auxiliary
    NLLs; blend weights are re-estimated from per-modality overfitting on a held-out slice
    of the *training* split (never the test fold):
        overfit_g = max(NLL_val_g - NLL_train_g, 0)
        w_g ∝ 1 / (overfit_g + eps), normalised to sum to 1.
    At test time only the fusion head is used (same interface as MultiModalNet).
    """

    def __init__(self, groups, hidden=32, dropout=0.1):
        super().__init__(groups, hidden=hidden, use_token=True, dropout=dropout)
        self.aux = nn.ModuleDict({
            g: nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 2)) for g in self.names
        })
        # Uniform blend weights until the first re-estimation
        self.register_buffer("blend_w", torch.ones(len(self.names)) / len(self.names))

    def aux_forward(self, x, mask=None):
        emb = self.group_embeddings(x, mask)
        out = {}
        for g in self.names:
            o = self.aux[g](emb[g])
            out[g] = (F.softplus(o[:, 0]), o[:, 1].clamp(-6.0, 4.0))
        return out

    def set_blend_weights(self, weights):
        w = torch.as_tensor(weights, dtype=self.blend_w.dtype, device=self.blend_w.device)
        w = w.clamp(min=1e-6)
        self.blend_w.copy_(w / w.sum())


class SMILNet(nn.Module):
    """SMIL-style network (Ma et al., AAAI 2021) for ONE missing modality (here: the optical group).

    - Missing-modality reconstruction: optical embedding ~= weighted sum of K "modality priors" M
      (K-means centres of optical embeddings of modality-complete rows); weights w ~ N(1, sigma(x_obs)),
      sigma predicted by the reconstruction network phi_c  (paper Eq. 2).
    - Uncertainty-guided feature regularisation: phi_r predicts (mu, sigma) of r ~ N(mu, sigma) from the
      fused features and the hidden layer is multiplied by Softplus(r)  (paper Eq. 3).
    - Trained by Bayesian meta-learning (see pipeline.train_smil): inner step on modality-incomplete rows,
      outer step on modality-complete rows, plus KL terms.
    Simplifications vs the paper: the weighted sum of priors is divided by K (otherwise w ~ N(1, sigma) gives a
    feature K times too large), regression head (mean, log-variance) instead of classification, one inner
    step, K and the KL weight chosen by us, and test-time prediction averages a few sampled reconstructions.
    """

    def __init__(self, groups, hidden=32, n_priors=8, dropout=0.1):
        super().__init__()
        self.names = list(groups)
        self.slices = group_slices(groups)
        self.opt_i = self.names.index("optical")
        opt = self.slices["optical"]
        obs_cols, obs_group = [], []
        for gi, g in enumerate(self.names):
            if g == "optical":
                continue
            sl = self.slices[g]
            obs_cols += list(range(sl.start, sl.stop))
            obs_group += [gi] * (sl.stop - sl.start)
        self.register_buffer("obs_idx", torch.tensor(obs_cols))
        self.register_buffer("obs_group", torch.tensor(obs_group))
        self.opt_slice = opt
        mlp = lambda d: nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.enc_obs, self.enc_opt = mlp(len(obs_cols)), mlp(opt.stop - opt.start)
        self.fuse = nn.Linear(2 * hidden, 64)
        self.head = nn.Linear(64, 2)
        self.drop = nn.Dropout(dropout)
        self.recon = nn.Linear(hidden, n_priors)        # phi_c: predicts sigma of the prior weights
        self.reg = nn.Linear(2 * hidden, 2 * 64)        # phi_r: predicts (mu, sigma) of r
        self.register_buffer("priors", torch.zeros(n_priors, hidden))

    def optical_embedding(self, x):
        return self.enc_opt(x[:, self.opt_slice])

    def _h_obs_and_opt(self, x, mask=None, missing=None, sample_w=False):
        """Observed-group and (possibly imputed) optical embeddings; also returns sigma_w for KL."""
        xo = x[:, self.obs_idx]
        if mask is not None:
            xo = xo * mask[:, self.obs_group]
        h_obs = self.enc_obs(xo)
        h_true = self.optical_embedding(x)
        sigma_w = F.softplus(self.recon(h_obs)) + 1e-3
        w = 1.0 + sigma_w * torch.randn_like(sigma_w) if sample_w else torch.ones_like(sigma_w)
        h_hat = (w @ self.priors) / self.priors.shape[0]   # divide by K so w = 1 gives the mean prior (our choice)
        if missing is None:
            present = (mask[:, self.opt_i] if mask is not None else torch.ones(x.shape[0], device=x.device))[:, None]
            h_opt = present * h_true + (1 - present) * h_hat
        else:
            h_opt = h_hat if missing else h_true
        return h_obs, h_opt, sigma_w

    def group_embeddings(self, x, mask=None, sample_w=False):
        """Embeddings for A1. Optical may be SMIL-imputed when masked.

        SMIL fuses non-optical groups into one observed encoder, so we log `optical` and
        `observed`, plus a per-group view obtained by encoding that group alone (other
        observed inputs zeroed) — enough for batch effective-rank / dim-std per evidence group.
        """
        h_obs, h_opt, _ = self._h_obs_and_opt(x, mask=mask, sample_w=sample_w)
        out = {"optical": h_opt, "observed": h_obs}
        for g in self.names:
            if g == "optical":
                continue
            gi = self.names.index(g)
            pos = (self.obs_group == gi).nonzero(as_tuple=False).view(-1)
            xo = torch.zeros(x.shape[0], len(self.obs_idx), device=x.device, dtype=x.dtype)
            local = x[:, self.slices[g]]
            if len(pos) == local.shape[1]:
                xo[:, pos] = local
            if mask is not None:
                xo = xo * mask[:, gi:gi + 1]
            out[g] = self.enc_obs(xo)
        return out

    def forward(self, x, mask=None, missing=None, sample_w=True, sample_r=True):
        """mask [B, G] (1 = present). missing=True/False forces all rows missing/present (meta-learning)."""
        h_obs, h_opt, sigma_w = self._h_obs_and_opt(x, mask=mask, missing=missing, sample_w=sample_w)
        z = torch.cat([h_obs, h_opt], dim=-1)
        mu_r, sraw = self.reg(z).chunk(2, dim=-1)
        sigma_r = F.softplus(sraw) + 1e-3
        r = mu_r + sigma_r * torch.randn_like(sigma_r) if sample_r else mu_r
        h1 = F.relu(self.fuse(z)) * F.softplus(r)
        out = self.head(self.drop(h1))
        kl_w = 0.5 * (sigma_w ** 2 - 1 - 2 * torch.log(sigma_w)).mean()
        kl_r = 0.5 * (mu_r ** 2 + sigma_r ** 2 - 1 - 2 * torch.log(sigma_r)).mean()
        return F.softplus(out[:, 0]), out[:, 1].clamp(-6.0, 4.0), kl_w + kl_r
