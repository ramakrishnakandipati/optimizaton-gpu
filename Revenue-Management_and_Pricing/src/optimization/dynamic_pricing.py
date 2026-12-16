"""Stage 3: joint dynamic room pricing (QP and constant-elasticity NLP) on PyTorch CUDA.

max sum_{t,r,s} (p - pi_{t,r}) D(p)          pi = network bid price (displacement cost)

Hard: ADR bounds, OTA >= Direct, negotiated <= ratio x Direct, room-tier ladder.
Soft (exact L1 penalties): capacity, competitor band (public segments), day-over-day smoothing.

Solver: augmented Lagrangian; inner problem by projected accelerated gradient with a
diagonal majoriser and adaptive restart. Gradients are analytic. Soft constraints are
handled by capping their multipliers at the penalty price.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.utils import gpu_manager as gm
from src.utils.logger import get_logger


class PricingProblem:
    def __init__(self, cfg: dict, forecast: pd.DataFrame, bid_prices: np.ndarray, booking_limit: np.ndarray,
                 overrides: dict | None = None):
        self.cfg = cfg
        pc = {**cfg["pricing"], **(overrides or {})}
        self.pc = pc
        self.rooms, self.segments = list(cfg["room_types"]), list(cfg["segments"])
        f = forecast.sort_values(["day_index", "room_idx", "segment_idx"])
        self.T, R, S = int(f.day_index.max()) + 1, len(self.rooms), len(self.segments)
        shape = (self.T, R, S)
        self.shape = shape
        self.dates = f.date.drop_duplicates().to_numpy()
        self.d0, self.p0, self.eps = (f[c].to_numpy().reshape(shape) for c in ("d0", "p0", "eps"))
        self.comp = f.comp_price.to_numpy().reshape(shape)
        self.pi = np.broadcast_to(bid_prices[:, :, None], shape).copy()
        self.cap = np.broadcast_to(np.asarray(booking_limit, float), (self.T, R)).copy()
        seg_cfg = [cfg["segments"][s] for s in self.segments]
        room_cfg = [cfg["room_types"][r] for r in self.rooms]
        lo = np.array([[r["min_rate"] * s["min_factor"] for s in seg_cfg] for r in room_cfg])
        hi = np.array([[r["max_rate"] * s["max_factor"] for s in seg_cfg] for r in room_cfg])
        self.lo = np.broadcast_to(lo, shape).copy()
        self.hi = np.broadcast_to(hi, shape).copy()
        self.bar = self.segments.index("Transient_BAR")
        self.ota = self.segments.index("OTA_Retail")
        self.public = [self.bar, self.ota]
        self.corp = self.segments.index("Corporate_Negotiated")
        self.ratio = float(pc["negotiated_max_ratio"])
        self.gaps = np.asarray(pc["ladder_gaps"], float)
        self.band = pc["competitor_band"]
        self.delta = float(pc["smoothing_delta"])
        self.validate()

    def validate(self):
        """Hard constraints must be jointly feasible: a cheapest ladder-compliant rate card has to exist."""
        if len(self.gaps) != len(self.rooms) - 1 or (self.gaps < 0).any():
            raise ValueError("ladder_gaps needs one non-negative value per tier step")
        low = self.lo[0].copy()
        low[:, self.ota] = np.maximum(low[:, self.ota], low[:, self.bar])
        for r in range(1, len(self.rooms)):
            low[r] = np.maximum(low[r], low[r - 1] + self.gaps[r - 1])
        if (low > self.hi[0] + 1e-9).any() or (low[:, self.corp] > self.ratio * self.hi[0][:, self.bar]).any() \
                or (low[:, self.corp] > self.ratio * low[:, self.bar] + 1e-9).any():
            raise ValueError("ADR bounds, parity and ladder gaps are jointly infeasible")
        if self.band[0] > self.band[1]:
            raise ValueError("competitor band lower factor exceeds upper factor")

    # numpy helpers used for reporting, repair and reference solvers
    def demand(self, p: np.ndarray, model: str) -> np.ndarray:
        if model == "qp":
            return np.maximum(self.d0 * (1 + self.eps) - self.d0 * self.eps / self.p0 * p, 0)
        return self.d0 * (p / self.p0) ** (-self.eps)

    def repair(self, p: np.ndarray) -> np.ndarray:
        """Make the hard constraints hold exactly (moves rates by at most the solver tolerance)."""
        p = np.clip(np.round(p, 2), self.lo, self.hi)
        p[..., self.ota] = np.maximum(p[..., self.ota], p[..., self.bar])
        for r in range(1, len(self.rooms)):
            p[:, r] = np.maximum(p[:, r], p[:, r - 1] + self.gaps[r - 1])
        p = np.minimum(p, self.hi)
        for r in range(len(self.rooms) - 2, -1, -1):
            p[:, r] = np.minimum(p[:, r], p[:, r + 1] - self.gaps[r])
        p[..., self.bar] = np.minimum(p[..., self.bar], p[..., self.ota])
        c = self.corp
        p[..., c] = np.minimum(p[..., c], np.floor(self.ratio * p[..., self.bar] * 100) / 100)
        for r in range(len(self.rooms) - 2, -1, -1):
            p[:, r, c] = np.minimum(p[:, r, c], p[:, r + 1, c] - self.gaps[r])
        return np.round(p, 2)

    def diagnostics(self, p: np.ndarray, model: str, tol: float = 0.5) -> dict:
        sold = self.demand(p, model).sum(2)
        low, high = self.band[0] * self.comp[..., self.public], self.band[1] * self.comp[..., self.public]
        pub = p[..., self.public]
        step = np.abs(np.diff(p, axis=0))
        ladder = np.diff(p, axis=1) - self.gaps[None, :, None]
        parity = p[..., self.ota] - p[..., self.bar]

        negotiated = self.ratio * p[..., self.bar] - p[..., self.corp]

        def count(mask):
            return int(np.count_nonzero(mask))

        return {
            "binding": {
                "capacity": count(sold >= self.cap - 0.5), "min_adr": count(p <= self.lo + tol),
                "max_adr": count(p >= self.hi - tol), "parity": count(parity <= tol),
                "negotiated_ceiling": count(negotiated <= tol),
                "ladder": count(ladder <= tol), "competitor_floor": count(pub <= low + tol),
                "competitor_ceiling": count(pub >= high - tol), "smoothing": count(step >= self.delta - tol),
            },
            "hard_violations": {
                "adr_bounds": float(max((self.lo - p).max(), (p - self.hi).max(), 0)),
                "parity": float(max((-parity).max(), 0)), "ladder": float(max((-ladder).max(), 0)),
                "negotiated_ceiling": float(max((-negotiated).max(), 0)),
            },
            "soft_violations": {
                "capacity_max_rooms": float(max((sold - self.cap).max(), 0)),
                "capacity_cells": count(sold > self.cap + 0.5),
                "competitor_max": float(max((low - pub).max(), (pub - high).max(), 0)),
                "competitor_cells": count((pub < low - tol) | (pub > high + tol)),
                "smoothing_max": float(max((step - self.delta).max() if step.size else 0, 0)),
                "smoothing_cells": count(step > self.delta + tol),
            },
        }

    def profit(self, p: np.ndarray, model: str) -> float:
        return float(((p - self.pi) * self.demand(p, model)).sum())


def solve(problem: PricingProblem, model: str = "nlp", device: str | None = None, starts: int | None = None) -> dict:
    """model: 'qp' (linearised demand) or 'nlp' (constant elasticity, multi-start, local optimum)."""
    import torch

    pb, pc = problem, problem.pc
    device = device or gm.torch_device()
    dtype = torch.float64

    def tensor(a):
        return torch.tensor(np.asarray(a), dtype=dtype, device=device)

    d0, p0, eps, pi, comp, lo, hi, cap = (tensor(a) for a in
                                          (pb.d0, pb.p0, pb.eps, pb.pi, pb.comp, pb.lo, pb.hi, pb.cap))
    gaps = tensor(pb.gaps).view(1, 1, -1, 1)
    bar, ota, corp, ratio = pb.bar, pb.ota, pb.corp, pb.ratio
    public = torch.zeros(len(pb.segments), dtype=dtype, device=device)
    public[pb.public] = 1
    beta = d0 * eps / p0
    alpha = d0 * (1 + eps)
    cap_scale = beta.sum(2).clamp_min(1e-6)                       # capacity row in price units

    K = 1 if model == "qp" else (starts or pc["nlp_starts"])
    base = torch.min(torch.max(p0, lo), hi)
    inits = [base] + [lo + float(w) * (hi - lo) for w in np.linspace(0.2, 0.8, K - 1)]
    p = torch.stack(inits)                                        # (K, T, R, S)

    def demand(x):
        if model == "qp":
            return alpha - beta * x, -beta.expand_as(x)
        D = d0 * (x / p0) ** (-eps)
        return D, -eps * D / x

    low, high = pb.band[0] * comp, pb.band[1] * comp

    def constraints(x, D):
        step = x[:, 1:] - x[:, :-1]
        return {"parity": x[..., bar] - x[..., ota],
                "negotiated": x[..., corp] - ratio * x[..., bar],
                "ladder": x[:, :, :-1] - x[:, :, 1:] + gaps,
                "capacity": (D.sum(3) - cap) / cap_scale,
                "comp_low": (low - x) * public, "comp_high": (x - high) * public,
                "smooth_up": step - pb.delta, "smooth_down": -step - pb.delta}

    b_cell = beta.mean(2)
    rho = {"parity": (beta[..., bar] + beta[..., ota]) / 2,
           "negotiated": (beta[..., bar] + beta[..., corp]) / 2,
           "ladder": (b_cell[:, :-1] + b_cell[:, 1:]).unsqueeze(-1) / 2,
           "capacity": cap_scale, "comp_low": beta, "comp_high": beta,
           "smooth_up": (beta[1:] + beta[:-1]) / 4, "smooth_down": (beta[1:] + beta[:-1]) / 4}
    inf = torch.tensor(float("inf"), dtype=dtype, device=device)
    limit = {"parity": inf, "negotiated": inf, "ladder": inf, "capacity": pc["penalty_capacity"] * cap_scale,
             **{k: inf.new_tensor(float(pc["penalty_competitor"])) for k in ("comp_low", "comp_high")},
             **{k: inf.new_tensor(float(pc["penalty_smoothing"])) for k in ("smooth_up", "smooth_down")}}

    def multipliers(g, lam):
        return {k: torch.minimum((lam[k] + rho[k] * g[k]).clamp_min(0), limit[k]) for k in g}

    def gradient(x, lam):
        D, dD = demand(x)
        grad = -(D + (x - pi) * dD)
        m = multipliers(constraints(x, D), lam)
        grad[..., bar] += m["parity"]
        grad[..., ota] -= m["parity"]
        grad[..., corp] += m["negotiated"]
        grad[..., bar] -= ratio * m["negotiated"]
        grad[:, :, :-1] += m["ladder"]
        grad[:, :, 1:] -= m["ladder"]
        grad += (m["capacity"] / cap_scale).unsqueeze(-1) * dD
        grad += (m["comp_high"] - m["comp_low"]) * public
        net = m["smooth_up"] - m["smooth_down"]
        grad[:, 1:] += net
        grad[:, :-1] -= net
        return grad

    def lipschitz(x):
        """Diagonal majoriser of the augmented-Lagrangian Hessian."""
        D, dD = demand(x)
        if model == "qp":
            L = (2 * beta).expand_as(x).clone()
        else:
            hess = eps * D / x ** 2 * ((eps - 1) * x - (eps + 1) * pi).abs()
            L = torch.maximum(hess, -2 * dD).clone()
        L[..., bar] += 2 * rho["parity"]
        L[..., ota] += 2 * rho["parity"]
        L[..., corp] += (1 + ratio) * rho["negotiated"]
        L[..., bar] += ratio * (1 + ratio) * rho["negotiated"]
        L[:, :, :-1] += 2 * rho["ladder"]
        L[:, :, 1:] += 2 * rho["ladder"]
        L += rho["capacity"].unsqueeze(-1) * dD.abs() / cap_scale.unsqueeze(-1)
        L += rho["comp_low"] * public
        L[:, 1:] += 2 * rho["smooth_up"]
        L[:, :-1] += 2 * rho["smooth_up"]
        return L.clamp_min(1e-6)

    lam = {k: torch.zeros_like(v) for k, v in constraints(p, demand(p)[0]).items()}
    history, t0 = [], time.perf_counter()
    one = torch.ones((), dtype=dtype, device=device)
    previous = float("inf")
    growth = 1.0
    for outer in range(pc["max_outer"]):
        L = lipschitz(p)
        y, prev, t = p.clone(), p, torch.ones_like(p)
        for _ in range(pc["inner_iters"]):
            grad = gradient(y, lam)
            new = torch.minimum(torch.maximum(y - grad / L, lo), hi)
            restart = (y - new) * (new - prev) > 0            # per-rate adaptive restart
            t_next = (1 + torch.sqrt(1 + 4 * t * t)) / 2
            momentum = torch.where(restart, one * 0, (t - 1) / t_next)
            t = torch.where(restart, one, t_next)
            y = torch.minimum(torch.maximum(new + momentum * (new - prev), lo), hi)
            prev = new
        p = prev
        D, _ = demand(p)
        g = constraints(p, D)
        new_lam = multipliers(g, lam)
        step = torch.minimum(torch.maximum(p - gradient(p, lam) / L, lo), hi)
        stationarity = (step - p).abs().max().item()
        hard = max(g[k].clamp_min(0).max().item() for k in ("parity", "negotiated", "ladder"))
        drift = max(((new_lam[k] - lam[k]).abs() / rho[k]).max().item() for k in lam if lam[k].numel())
        lam = new_lam
        violation = max(hard, drift)
        if violation > 0.6 * previous and growth < 200:            # slow progress: stiffen the penalty
            growth *= 1.6
            rho = {k: v * 1.6 for k, v in rho.items()}
        previous = violation
        history.append({"iteration": (outer + 1) * pc["inner_iters"],
                        "profit": ((p - pi) * D).sum((1, 2, 3)).max().item(),
                        "hard_violation": hard, "multiplier_drift": drift, "stationarity": stationarity})
        if max(hard, drift, stationarity) < pc["tolerance"]:
            break

    # choose the start with the best penalised objective
    D, _ = demand(p)
    g = constraints(p, D)
    score = ((p - pi) * D).sum((1, 2, 3))
    for k in ("capacity", "comp_low", "comp_high", "smooth_up", "smooth_down"):
        score = score - (limit[k] * g[k].clamp_min(0)).flatten(1).sum(1)
    best = int(score.argmax())
    prices = pb.repair(p[best].cpu().numpy())
    seconds = time.perf_counter() - t0
    gm.record_backend(f"pricing.{model}", f"torch-{device}")
    final = history[-1]
    converged = max(final[k] for k in ("hard_violation", "multiplier_drift", "stationarity")) < pc["tolerance"]
    result = {"model": model, "prices": prices, "profit": pb.profit(prices, model), "seconds": seconds,
              "iterations": final["iteration"], "converged": converged, "history": history,
              "starts": K, "diagnostics": pb.diagnostics(prices, model), "backend": f"torch-{device}"}
    get_logger("solver").info("pricing.%s %s profit=%.0f iters=%d converged=%s %.2fs", model, device,
                              result["profit"], result["iterations"], converged, seconds,
                              extra={"data": {"final": final, "diagnostics": result["diagnostics"]}})
    return result


def solve_qp_reference(problem: PricingProblem, solver: str = "OSQP") -> dict:
    """Independent check of the QP through CVXPY (OSQP on CPU, or CUOPT on GPU)."""
    import cvxpy as cp

    pb, pc = problem, problem.pc
    T, R, S = pb.shape
    p = cp.Variable(pb.shape, bounds=[pb.lo, pb.hi])
    beta = pb.d0 * pb.eps / pb.p0
    alpha = pb.d0 * (1 + pb.eps)
    D = alpha - cp.multiply(beta, p)
    cap_slack = cp.Variable((T, R), nonneg=True)
    low, high = cp.Variable((T, R, S), nonneg=True), cp.Variable((T, R, S), nonneg=True)
    smooth = cp.Variable((max(T - 1, 1), R, S), nonneg=True)
    cons = [p[:, :, pb.ota] >= p[:, :, pb.bar], p[:, :, pb.corp] <= pb.ratio * p[:, :, pb.bar]]
    cons += [p[:, r + 1, :] - p[:, r, :] >= pb.gaps[r] for r in range(R - 1)]
    cons += [cp.sum(D, axis=2) - cap_slack <= pb.cap]
    for s in pb.public:
        cons += [p[:, :, s] + low[:, :, s] >= pb.band[0] * pb.comp[:, :, s],
                 p[:, :, s] - high[:, :, s] <= pb.band[1] * pb.comp[:, :, s]]
    if T > 1:
        step = p[1:] - p[:-1]
        cons += [step - smooth <= pb.delta, -step - smooth <= pb.delta]
    objective = (cp.sum(cp.multiply(alpha + beta * pb.pi, p)) - cp.sum(cp.multiply(beta, cp.square(p)))
                 - float((pb.pi * alpha).sum()))
    penalty = (pc["penalty_capacity"] * cp.sum(cap_slack) + pc["penalty_competitor"] * (cp.sum(low) + cp.sum(high))
               + pc["penalty_smoothing"] * cp.sum(smooth))
    prob = cp.Problem(cp.Maximize(objective - penalty), cons)
    t0 = time.perf_counter()
    kwargs = {"eps_abs": 1e-6, "eps_rel": 1e-6, "max_iter": 200000} if solver == "OSQP" else {}
    prob.solve(solver=solver, **kwargs)
    if p.value is None:
        raise RuntimeError(f"{solver} failed: {prob.status}")
    return {"prices": p.value, "status": prob.status, "objective": float(prob.value),
            "seconds": time.perf_counter() - t0, "solver": solver}


def penalised_objective(problem: PricingProblem, p: np.ndarray) -> float:
    """QP objective minus soft penalties, matching solve_qp_reference (linear demand, unclipped)."""
    pb, pc = problem, problem.pc
    D = pb.d0 * (1 + pb.eps) - pb.d0 * pb.eps / pb.p0 * p
    pub = p[..., pb.public]
    band = (np.maximum(pb.band[0] * pb.comp[..., pb.public] - pub, 0)
            + np.maximum(pub - pb.band[1] * pb.comp[..., pb.public], 0))
    return float(((p - pb.pi) * D).sum()
                 - pc["penalty_capacity"] * np.maximum(D.sum(2) - pb.cap, 0).sum()
                 - pc["penalty_competitor"] * band.sum()
                 - pc["penalty_smoothing"] * np.maximum(np.abs(np.diff(p, axis=0)) - pb.delta, 0).sum())
