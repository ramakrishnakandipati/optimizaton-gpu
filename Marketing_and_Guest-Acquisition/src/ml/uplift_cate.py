"""X-learner uplift (CATE) estimator on XGBoost, trained on a randomized offer campaign."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import xgboost as xgb

from src.core import device as dev
from src.core.logger import get_logger
from src.data.synthetic_generator import FEATURES


@dataclass
class UpliftResult:
    p0: np.ndarray          # (N,) acceptance with no offer
    tau: np.ndarray         # (N, J) estimated uplift per offer
    metrics: list
    seconds: float
    device: str
    models: dict

    @property
    def p_offer(self) -> np.ndarray:
        return np.clip(self.p0[:, None] + self.tau, 0.0, 1.0)


def qini(tau_hat, arm_is_treated, outcome) -> float:
    """Area between the Qini curve and random targeting, per campaign row."""
    order = np.argsort(-tau_hat, kind="stable")
    t, y = arm_is_treated[order], outcome[order]
    n_t, n_c = np.cumsum(t), np.cumsum(1 - t)
    gain = np.cumsum(y * t) - np.cumsum(y * (1 - t)) * n_t / np.maximum(n_c, 1)
    random = gain[-1] * np.arange(1, len(t) + 1) / len(t)
    return float((gain - random).mean() / len(t))


def fit(ds, cfg: dict) -> UpliftResult:
    u = cfg["uplift"]
    device = dev.torch_device()
    t0 = time.perf_counter()
    base = dict(device=device, tree_method="hist", max_depth=u["max_depth"], eta=u["learning_rate"],
                min_child_weight=u["min_child_weight"], reg_lambda=u["reg_lambda"], seed=cfg["seed"])

    camp = ds.campaign
    X, arm, y = camp[FEATURES].to_numpy(np.float32), camp["arm"].to_numpy(), camp["outcome"].to_numpy(np.float32)
    hold = np.random.default_rng(cfg["seed"]).random(len(camp)) < 0.2     # held out for the Qini score
    X_new = ds.guests[FEATURES].to_numpy(np.float32)

    def train(mask, target, objective):
        data = xgb.QuantileDMatrix(X[mask], target, feature_names=FEATURES)
        return xgb.train({**base, "objective": objective}, data, u["n_estimators"])

    def predict(model, matrix):
        return model.predict(xgb.DMatrix(matrix, feature_names=FEATURES))

    control = (arm == 0) & ~hold
    mu0 = train(control, y[control], "binary:logistic")
    models = {"mu0": mu0}
    taus, metrics = [], []
    for j, offer in enumerate(cfg["offers"], 1):
        treated = (arm == j) & ~hold
        mu1 = train(treated, y[treated], "binary:logistic")
        # X-learner: impute individual effects in each arm, regress them, blend by assignment share
        d1 = y[treated] - predict(mu0, X[treated])
        d0 = predict(mu1, X[control]) - y[control]
        tau1 = train(treated, d1, "reg:squarederror")
        tau0 = train(control, d0, "reg:squarederror")
        e = treated.sum() / (treated.sum() + control.sum())

        def tau_of(matrix, tau0=tau0, tau1=tau1, e=e):
            return e * predict(tau0, matrix) + (1 - e) * predict(tau1, matrix)

        est = tau_of(X_new)
        true = ds.guests[f"true_tau_{offer['key']}"].to_numpy()
        rows = hold & np.isin(arm, [0, j])
        treat_flag = (arm[rows] == j).astype(float)
        metrics.append({
            "offer": offer["name"], "pehe": float(np.sqrt(np.mean((est - true) ** 2))),
            "true_tau_sd": float(true.std()), "corr_with_truth": float(np.corrcoef(est, true)[0, 1]),
            "qini": qini(tau_of(X[rows]), treat_flag, y[rows]),
            "qini_oracle": qini(camp[f"true_tau_{offer['key']}"].to_numpy()[rows], treat_flag, y[rows])})
        taus.append(est)
        models.update({f"mu_{offer['key']}": mu1, f"tau0_{offer['key']}": tau0, f"tau1_{offer['key']}": tau1})

    result = UpliftResult(np.clip(predict(mu0, X_new), 0, 1).astype(float), np.column_stack(taus).astype(float),
                          metrics, time.perf_counter() - t0, device, models)
    dev.record_backend("uplift.fit", f"xgboost-{device}")
    get_logger("solver").info("X-learner on %s: mean corr with true uplift %.3f, %.2fs", device,
                              np.mean([m["corr_with_truth"] for m in metrics]), result.seconds)
    return result


def save(result: UpliftResult, folder) -> None:
    for name, model in result.models.items():
        model.save_model(folder / f"uplift_{name}.json")
