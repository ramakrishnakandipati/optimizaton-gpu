"""Adstock + Hill saturation estimator fitted with batched multi-start Adam in PyTorch.

Per channel: decay lambda, shape gamma in (0.5, 1.0) so the curve stays concave, and
half-saturation kappa. Per channel x property: the scale alpha.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from src.core import device as dev
from src.core.logger import get_logger


@dataclass
class MMMFit:
    lam: np.ndarray        # (C,)
    gamma: np.ndarray      # (C,)
    kappa: np.ndarray      # (C,)
    alpha: np.ndarray      # (C, P), at demand index 1
    a_init: np.ndarray     # (C, P), adstock carried into the planning horizon
    base_spend: np.ndarray  # (C, P), mean historical daily spend
    r2: np.ndarray         # (C,)
    seconds: float
    device: str
    loss_curve: list

    def parameters(self, channels: list[str], truth: list[dict] | None = None) -> list[dict]:
        rows = []
        for c, name in enumerate(channels):
            row = {"channel": name, "adstock": float(self.lam[c]), "gamma": float(self.gamma[c]),
                   "kappa": float(self.kappa[c]), "alpha_mean": float(self.alpha[c].mean()), "r2": float(self.r2[c])}
            if truth:
                row.update(true_adstock=truth[c]["adstock"], true_gamma=truth[c]["gamma"], true_kappa=truth[c]["kappa"])
            rows.append(row)
        return rows


def _logit(p):
    return torch.log(p / (1 - p))


def fit(ds, cfg: dict) -> MMMFit:
    opt_cfg = cfg["mmm"]
    device = dev.torch_device()
    torch.manual_seed(cfg["seed"])
    t0 = time.perf_counter()

    def tensor(a):
        return torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)

    spend, y, demand = tensor(ds.cube("spend")), tensor(ds.cube("bookings")), tensor(ds.cube("demand_index"))
    C, P, H = spend.shape
    lags = opt_cfg["max_lag"]
    # lagged[c, p, t, k] = spend at t-k; days before the history repeat the channel's mean spend
    pad = spend.mean(-1, keepdim=True).expand(C, P, lags - 1)
    lagged = torch.cat([pad, spend], -1).unfold(-1, lags, 1).flip(-1)

    K = opt_cfg["starts"]
    scale = spend.mean((1, 2))                                   # (C,)
    u = lambda lo, hi, *shape: lo + (hi - lo) * torch.rand(*shape, device=device)
    z_lam = _logit(u(0.15, 0.75, K, C)).requires_grad_()
    z_gam = _logit(u(0.2, 0.8, K, C)).requires_grad_()
    z_kap = torch.log(u(0.8, 3.0, K, C)).requires_grad_()
    z_alp = torch.log(2 * y.mean(-1).clamp(min=0.5) * u(0.7, 1.4, K, C, P)).requires_grad_()
    optim = torch.optim.Adam([z_lam, z_gam, z_kap, z_alp], lr=opt_cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, opt_cfg["epochs"], eta_min=opt_cfg["lr"] / 20)
    powers = torch.arange(lags, device=device, dtype=torch.float32)
    var = y.var(dim=(1, 2))

    # optional restrictions, used to compare simpler response models
    fixed_lam, fixed_gam = opt_cfg.get("fixed_adstock"), opt_cfg.get("fixed_gamma")

    def shapes():
        lam = torch.sigmoid(z_lam) if fixed_lam is None else torch.full_like(z_lam, fixed_lam)
        gam = 0.5 + 0.5 * torch.sigmoid(z_gam) if fixed_gam is None else torch.full_like(z_gam, fixed_gam)
        return lam, gam

    def predict():
        lam, gam = shapes()
        kap = torch.exp(z_kap) * scale
        decay = lam[..., None] ** powers                          # (K, C, lags)
        a = torch.einsum("cptk,sck->scpt", lagged, decay)
        ag = a.clamp(min=1e-3) ** gam[..., None, None]
        h = ag / (ag + (kap ** gam)[..., None, None])
        return torch.exp(z_alp)[..., None] * demand * h

    curve = []
    for epoch in range(opt_cfg["epochs"]):
        optim.zero_grad(set_to_none=True)
        per = ((predict() - y) ** 2).mean((2, 3)) / var           # (K, C)
        per.sum().backward()
        optim.step()
        sched.step()
        if epoch % 25 == 0:
            curve.append(float(per.detach().min(0).values.mean()))

    with torch.no_grad():
        per = ((predict() - y) ** 2).mean((2, 3)) / var
        best = per.argmin(0)                                      # best start per channel
        idx = torch.arange(C, device=device)
        lam, gam = (v[best, idx] for v in shapes())
        kap = torch.exp(z_kap)[best, idx] * scale
        alpha = torch.exp(z_alp)[best, idx]
        decay = lam[:, None] ** powers
        a_hist = torch.einsum("cptk,ck->cpt", lagged, decay)

    out = lambda t: t.double().cpu().numpy()
    result = MMMFit(out(lam), out(gam), out(kap), out(alpha), out(a_hist[..., -1]), out(spend.mean(-1)),
                    1 - out(per[best, idx]), time.perf_counter() - t0, device, curve)
    dev.record_backend("mmm.fit", f"torch-{device}")
    get_logger("solver").info("MMM fit on %s: %d starts, mean R2 %.3f, %.2fs", device, K, result.r2.mean(),
                              result.seconds)
    return result


def save(fit_: MMMFit, path) -> None:
    torch.save({k: getattr(fit_, k) for k in ("lam", "gamma", "kappa", "alpha", "a_init", "base_spend", "r2")}, path)
