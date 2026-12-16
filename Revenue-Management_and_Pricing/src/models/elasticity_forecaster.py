"""Stage 1: demand and price-elasticity models (monotone XGBoost, PyTorch NN, causal DML)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.synthetic_generator import LEAD_PRICE
from src.utils import gpu_manager as gm
from src.utils.logger import get_logger

CONTEXT = ["room_idx", "segment_idx", "lead_bucket", "dow", "month", "doy", "season", "event", "comp_price"]
MODEL_NAMES = ["xgboost_monotonic", "pytorch_monotonic_nn", "causal_dml"]


def _metrics(y: np.ndarray, mu: np.ndarray) -> dict:
    mu = np.clip(mu, 1e-6, None)
    dev = 2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))
    return {"wape": float(np.abs(y - mu).sum() / max(y.sum(), 1)),
            "rmse": float(np.sqrt(np.mean((y - mu) ** 2))), "poisson_deviance": float(dev)}


def _design(df: pd.DataFrame, n_rooms: int, n_segs: int, n_buckets: int) -> np.ndarray:
    """One-hot / cyclic context matrix (no price) for the neural network."""
    eye = lambda idx, n: np.eye(n, dtype=np.float32)[idx]
    cyc = 2 * np.pi * df.doy.values / 365.25
    num = np.stack([df.season.values - 1, df.event.values, np.sin(cyc), np.cos(cyc),
                    np.log(df.comp_price.values / df.ref_price.values) * 5, np.log(df.ref_price.values / 200)], 1)
    return np.concatenate([eye(df.room_idx.values, n_rooms), eye(df.segment_idx.values, n_segs),
                           eye(df.lead_bucket.values, n_buckets), eye(df.dow.values, 7), num], 1).astype(np.float32)


class ElasticityForecaster:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.rooms = list(cfg["room_types"])
        self.segments = list(cfg["segments"])
        self.n_buckets = len(cfg["demand"]["lead_buckets"])
        self.log = get_logger()
        self.leaderboard: list[dict] = []
        self.elasticity_table: pd.DataFrame | None = None

    # ------------------------------------------------------------------ XGBoost
    def _xgb(self, **kw):
        import xgboost as xgb

        device = gm.torch_device()
        return xgb.XGBRegressor(device=device, tree_method="hist", random_state=self.cfg["seed"], **kw)

    def _xgb_matrix(self, df: pd.DataFrame, price: bool):
        cols = CONTEXT + ["ref_price"] + (["price"] if price else [])
        x = df[cols].to_numpy(dtype=np.float32)
        if gm.cuda_available() and gm.has("cupy"):
            import cupy

            return cupy.asarray(x)
        return x

    def _fit_xgb(self, train: pd.DataFrame):
        mono = tuple([0] * (len(CONTEXT) + 1) + [-1])
        m = self._xgb(objective="count:poisson", n_estimators=self.cfg["forecast"]["xgb_rounds"],
                      learning_rate=0.04, max_depth=6, min_child_weight=8, subsample=0.8,
                      monotone_constraints=mono)
        m.fit(self._xgb_matrix(train, True), train.demand.values)
        gm.record_backend("forecast.xgboost", f"xgboost-{gm.torch_device()}")
        return m

    def _predict_xgb(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.xgb.predict(self._xgb_matrix(df, True)))

    # ------------------------------------------------------------------ PyTorch
    def _fit_nn(self, train: pd.DataFrame, valid: pd.DataFrame):
        import torch
        from torch import nn

        torch.manual_seed(self.cfg["seed"])
        dev = gm.torch_device()
        hidden = self.cfg["forecast"]["nn_hidden"]
        dims = (len(self.rooms), len(self.segments), self.n_buckets)

        class PriceResponseNet(nn.Module):
            """D(p) = alpha(x) * (p / ref)^(-eps(x)); alpha, eps > 0 so dD/dp <= 0 by construction."""

            def __init__(self, n_in: int, prior: float):
                super().__init__()
                self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
                self.alpha_head = nn.Linear(hidden, 1)
                self.eps_head = nn.Linear(hidden, 1)
                nn.init.constant_(self.alpha_head.bias, prior)
                nn.init.constant_(self.eps_head.bias, 1.5)

            def forward(self, x):
                h = self.body(x)
                return self.alpha_head(h).squeeze(-1), nn.functional.softplus(self.eps_head(h)).squeeze(-1)

        def tensors(df):
            return (torch.tensor(_design(df, *dims), device=dev),
                    torch.tensor(np.log(df.price.values / df.ref_price.values), dtype=torch.float32, device=dev),
                    torch.tensor(df.demand.values, dtype=torch.float32, device=dev))

        xtr, vtr, ytr = tensors(train)
        xva, vva, yva = tensors(valid)
        net = PriceResponseNet(xtr.shape[1], float(np.log(train.demand.mean() + 0.1))).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=6e-3, weight_decay=2e-2)
        epochs = self.cfg["forecast"]["nn_epochs"]
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

        def loss_fn(x, v, y):
            log_a, eps = net(x)
            log_mu = log_a - eps * v
            return (torch.exp(log_mu) - y * log_mu).mean()

        best, best_state, history = float("inf"), None, []
        for epoch in range(epochs):
            opt.zero_grad()
            loss = loss_fn(xtr, vtr, ytr)
            loss.backward()
            opt.step()
            sched.step()
            if epoch % 10 == 9 or epoch == epochs - 1:
                with torch.no_grad():
                    val = loss_fn(xva, vva, yva).item()
                history.append({"epoch": epoch + 1, "train": loss.item(), "valid": val})
                if val < best:
                    best, best_state = val, {k: t.clone() for k, t in net.state_dict().items()}
        net.load_state_dict(best_state)
        gm.record_backend("forecast.neural_net", f"pytorch-{dev}")
        self.nn_history = history
        return net

    def _nn_params(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """alpha = demand at ref_price, eps = elasticity."""
        import torch

        x = torch.tensor(_design(df, len(self.rooms), len(self.segments), self.n_buckets), device=gm.torch_device())
        with torch.no_grad():
            log_a, eps = self.nn(x)
        return torch.exp(log_a).cpu().numpy(), eps.cpu().numpy()

    # ------------------------------------------------------------------ DML
    def _crossfit(self, df: pd.DataFrame, target: np.ndarray, folds: np.ndarray, **kw):
        x = self._xgb_matrix(df, False)
        pred = np.zeros(len(df))
        models = []
        for k in range(folds.max() + 1):
            tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
            m = self._xgb(n_estimators=250, learning_rate=0.05, max_depth=4, min_child_weight=10, subsample=0.8, **kw)
            m.fit(x[tr], target[tr])
            pred[te] = np.asarray(m.predict(x[te]))
            models.append(m)
        return pred, models

    def _solve_theta(self, v, y, h, groups, n_groups):
        """Newton root of the orthogonal Poisson moment sum v*(y*exp(theta*v) - h) = 0, per group."""
        import torch

        dev = gm.torch_device()
        v, y, h = (torch.tensor(a, dtype=torch.float64, device=dev) for a in (v, y, h))
        g = torch.tensor(groups, device=dev)
        zeros = lambda: torch.zeros(n_groups, dtype=torch.float64, device=dev)
        theta = zeros() + 1.5
        for _ in range(30):
            w = y * torch.exp(theta[g] * v)
            f = zeros().index_add_(0, g, v * (w - h))
            df = zeros().index_add_(0, g, v * v * w)
            theta = (theta - (f / df.clamp_min(1e-9)).clamp(-0.5, 0.5)).clamp(0.05, 8.0)
        w = y * torch.exp(theta[g] * v)
        psi2 = zeros().index_add_(0, g, (v * (w - h)) ** 2)
        df = zeros().index_add_(0, g, v * v * w)
        return theta.cpu().numpy(), (psi2.sqrt() / df).cpu().numpy()

    def _fit_dml(self, train: pd.DataFrame):
        rng = np.random.default_rng(self.cfg["seed"])
        # folds are whole dates so that rows sharing date shocks stay together
        day_fold = rng.integers(0, self.cfg["forecast"]["dml_folds"], train.day_index.max() + 1)
        folds = day_fold[train.day_index.values]
        logp = np.log(train.price.values)
        m_hat, self.dml_price_models = self._crossfit(train, logp, folds, objective="reg:squarederror")
        v = logp - m_hat
        y = train.demand.values.astype(float)
        groups = train.room_idx.values * len(self.segments) + train.segment_idx.values
        n_g = len(self.rooms) * len(self.segments)
        theta, _ = self._solve_theta(v, y, np.zeros_like(y), groups, n_g)
        for _ in range(2):  # refit the outcome nuisance at the current theta
            z = y * np.exp(theta[groups] * v)
            h_hat, self.dml_outcome_models = self._crossfit(train, z, folds, objective="count:poisson")
            theta, se = self._solve_theta(v, y, h_hat, groups, n_g)
        gm.record_backend("forecast.dml", f"xgboost-{gm.torch_device()}+torch")
        return theta.reshape(len(self.rooms), -1), se.reshape(len(self.rooms), -1)

    def _predict_dml(self, df: pd.DataFrame) -> np.ndarray:
        x = self._xgb_matrix(df, False)
        m = np.mean([np.asarray(mm.predict(x)) for mm in self.dml_price_models], axis=0)
        h = np.mean([np.asarray(mm.predict(x)) for mm in self.dml_outcome_models], axis=0)
        theta = self.dml_theta[df.room_idx.values, df.segment_idx.values]
        return h * np.exp(-theta * (np.log(df.price.values) - m))

    # ------------------------------------------------------------------ public
    def fit(self, history: pd.DataFrame, truth: pd.DataFrame | None = None, valid_days: int = 60) -> dict:
        cut = history.day_index.max() - valid_days
        train = history[history.day_index <= cut].reset_index(drop=True)
        valid = history[history.day_index > cut].reset_index(drop=True)
        y = valid.demand.values
        self.leaderboard = []

        for name in MODEL_NAMES:
            t0 = time.perf_counter()
            if name == "xgboost_monotonic":
                self.xgb = self._fit_xgb(train)
                pred = self._predict_xgb(valid)
            elif name == "pytorch_monotonic_nn":
                self.nn = self._fit_nn(train, valid)
                a, e = self._nn_params(valid)
                pred = a * (valid.price.values / valid.ref_price.values) ** (-e)
            else:
                self.dml_theta, self.dml_se = self._fit_dml(train)
                pred = self._predict_dml(valid)
            row = {"model": name, **_metrics(y, pred), "train_seconds": round(time.perf_counter() - t0, 2)}
            self.leaderboard.append(row)
            self.log.info("%s: wape=%.3f rmse=%.3f (%.1fs)", name, row["wape"], row["rmse"], row["train_seconds"])

        self.elasticity_table = self._elasticity_table(train, truth)
        return {"leaderboard": self.leaderboard, "elasticity": self.elasticity_table.to_dict("records")}

    def _elasticity_table(self, train: pd.DataFrame, truth: pd.DataFrame | None) -> pd.DataFrame:
        alpha, eps = self._nn_params(train)
        rows = []
        for r, room in enumerate(self.rooms):
            for s, seg in enumerate(self.segments):
                sel = (train.room_idx.values == r) & (train.segment_idx.values == s)
                naive = -np.polyfit(np.log(train.price.values[sel]), np.log(train.demand.values[sel] + 0.5), 1)[0]
                rows.append({"room_type": room, "segment": seg, "naive_elasticity": float(naive),
                             "dml_elasticity": float(self.dml_theta[r, s]), "dml_std_error": float(self.dml_se[r, s]),
                             "nn_elasticity": float(np.average(eps[sel], weights=alpha[sel]))})
        table = pd.DataFrame(rows)
        return table.merge(truth, on=["room_type", "segment"]) if truth is not None else table

    def forecast(self, future: pd.DataFrame, model: str = "pytorch_monotonic_nn") -> pd.DataFrame:
        """Demand curve per (day, room, segment), summed over lead buckets.

        The decision price p is the standard rate; lead-bucket rates are p times LEAD_PRICE.
        Constant elasticity: D(p) = d0 (p/p0)^-eps.  Linearised at p0: D(p) = alpha - beta p.
        """
        lead = np.asarray(LEAD_PRICE)[future.lead_bucket.values]
        if model == "pytorch_monotonic_nn":
            d0, eps = self._nn_params(future)
        else:
            predict = self._predict_xgb if model == "xgboost_monotonic" else self._predict_dml
            at = lambda m: predict(future.assign(price=future.ref_price * m))
            d0 = at(1.0)
            if model == "causal_dml":
                eps = self.dml_theta[future.room_idx.values, future.segment_idx.values]
            else:  # arc elasticity of the tree model, +/-12% around the reference price
                eps = -np.log((at(1.12) + 1e-6) / (at(0.88) + 1e-6)) / np.log(1.12 / 0.88)
        eps = np.clip(eps, 0.05, 8.0)
        df = future[["date", "day_index", "room_type", "room_idx", "segment", "segment_idx"]].copy()
        df["d0"], df["w_eps"], df["p0"] = d0, d0 * eps, future.ref_price.values / lead
        df["comp_price"] = future.comp_price.values
        keys = ["date", "day_index", "room_type", "room_idx", "segment", "segment_idx"]
        out = df.groupby(keys, sort=False, as_index=False).agg(
            d0=("d0", "sum"), w_eps=("w_eps", "sum"), p0=("p0", "mean"), comp_price=("comp_price", "first"))
        out["eps"] = out.pop("w_eps") / out.d0.clip(lower=1e-9)
        out["beta"] = out.eps * out.d0 / out.p0
        out["alpha"] = out.d0 * (1 + out.eps)
        return out.sort_values(["day_index", "room_idx", "segment_idx"]).reset_index(drop=True)

    def save(self, directory: Path) -> list[str]:
        import torch

        directory.mkdir(parents=True, exist_ok=True)
        self.xgb.save_model(directory / "xgboost_demand.json")
        torch.save({"state_dict": self.nn.state_dict(), "rooms": self.rooms, "segments": self.segments},
                   directory / "price_response_nn.pt")
        (directory / "dml_elasticity.json").write_text(json.dumps(
            {"rooms": self.rooms, "segments": self.segments, "theta": self.dml_theta.tolist(),
             "std_error": self.dml_se.tolist()}, indent=2))
        return ["xgboost_demand.json", "price_response_nn.pt", "dml_elasticity.json"]
