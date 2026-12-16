"""Convex NLP budget allocation over (channel, property, stay night) with adstock and Hill saturation.

    max  sum_pt M_pt y_pt - eps * sum x
    s.t. y_pt <= sum_c R_cpt(x)                 served bookings cannot exceed response      (dual mu)
         0 <= y_pt <= slack_pt                  and cannot exceed the empty rooms           (dual lambda_occ)
         sum x <= B                                                                         (dual lambda_budget)
         sum_pt M_pt y_pt >= roas_min * sum x                                               (dual mu_roas)
         L <= x <= U

R_cpt = alpha_cpt * a^g / (a^g + k^g), a = adstock(x). With g <= 1, R is concave, so the problem is convex.

GPU path: augmented Lagrangian outer loop, projected L-BFGS inner loop, exact autograd gradients,
initial inverse-Hessian from the exact Hessian diagonal. The same code runs on CPU.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
import torch

from src.core import device as dev
from src.core.logger import get_logger

F_SCALE = 1e4      # objective units ($)
Y_SCALE = 10.0     # served bookings / occupancy constraint units (room-nights)
B_SCALE = 1e4      # budget and ROAS constraint units ($)


@dataclass
class NLPProblem:
    alpha: np.ndarray     # (C, P, T)
    lam: np.ndarray       # (C,)
    gamma: np.ndarray     # (C,)
    kappa: np.ndarray     # (C,)
    a_init: np.ndarray    # (C, P)
    value: np.ndarray     # (P, T) net revenue per incremental room-night, M_pt
    slack: np.ndarray     # (P, T) empty rooms
    lower: np.ndarray     # (C, P, T)
    upper: np.ndarray     # (C, P, T)
    budget: float
    roas_min: float
    eps: float = 0.01

    @property
    def shape(self):
        return self.alpha.shape

    @property
    def n_variables(self) -> int:
        return int(np.prod(self.alpha.shape) + self.value.size)


@dataclass
class NLPSolution:
    x: np.ndarray          # (C, P, T) spend
    y: np.ndarray          # (P, T) served bookings
    response: np.ndarray   # (C, P, T) unconstrained response at x
    revenue: float
    spend: float
    roas: float
    lambda_budget: float
    mu_roas: float
    mu_demand: np.ndarray  # (P, T) value of one more unit of demand
    lambda_occ: np.ndarray  # (P, T) value of one more empty room
    violation: dict        # relative / room-night units, before the final feasibility polish
    kkt_residual: float
    status: str
    backend: str
    seconds: float
    iterations: int
    history: list
    tensor_device: str = "cpu"

    @property
    def objective(self) -> float:
        return self.revenue

    def max_violation(self) -> float:
        return max(self.violation.values())


def build_problem(ds, fit, cfg: dict, value=None, slack=None, **overrides) -> NLPProblem:
    n = {**cfg["nlp"], **{k: v for k, v in overrides.items() if v is not None}}
    demand, adr, occ = ds.grid("demand_index"), ds.grid("net_adr"), ds.grid("base_occ")
    C, (P, T) = len(fit.lam), demand.shape
    alpha = fit.alpha[:, :, None] * demand[None, :, :]
    base = np.broadcast_to(fit.base_spend[:, :, None], (C, P, T))
    slack = np.clip(ds.grid("rooms") * (1 - occ), 0, None) if slack is None else slack
    return NLPProblem(alpha=alpha, lam=fit.lam, gamma=np.minimum(fit.gamma, 1.0), kappa=fit.kappa,
                      a_init=fit.a_init, value=adr if value is None else value, slack=np.floor(slack),
                      lower=n["lower_frac"] * base, upper=n["upper_frac"] * base,
                      budget=float(n["budget"]), roas_min=float(n["roas_min"]), eps=n["spend_penalty"])


def subset(p: NLPProblem, n_properties: int, n_days: int) -> NLPProblem:
    """A smaller instance with the budget scaled by cell count (used for benchmarks and tests)."""
    s3 = (slice(None), slice(n_properties), slice(n_days))
    s2 = (slice(n_properties), slice(n_days))
    frac = (n_properties * n_days) / (p.value.size)
    return replace(p, alpha=p.alpha[s3], a_init=p.a_init[:, :n_properties], value=p.value[s2],
                   slack=p.slack[s2], lower=p.lower[s3], upper=p.upper[s3], budget=p.budget * frac)


class _Torch:
    """Response model on a torch device."""

    def __init__(self, p: NLPProblem, device: str):
        t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)
        C, P, T = p.shape
        self.p, self.device, self.C, self.P, self.T = p, device, C, P, T
        self.alpha, self.value, self.slack = t(p.alpha), t(p.value), t(p.slack)
        self.lower, self.upper = t(p.lower), t(p.upper)
        lam, self.gamma, kappa = t(p.lam), t(p.gamma)[:, None, None], t(p.kappa)[:, None, None]
        self.kg = kappa ** self.gamma
        lag = torch.arange(T, device=device)
        d = (lag[None, :] - lag[:, None]).double()                      # K[s, t] = lam^(t-s), t >= s
        self.K = torch.where(d >= 0, lam[:, None, None] ** d.clamp(min=0), torch.zeros((), dtype=torch.float64, device=device))
        self.carry = t(p.a_init)[:, :, None] * lam[:, None, None] ** (lag.double() + 1)

    def adstock(self, x):
        return torch.bmm(x, self.K) + self.carry

    def response(self, x):
        ag = self.adstock(x).clamp(min=1e-9) ** self.gamma
        return self.alpha * ag / (ag + self.kg)

    def curvature(self, x):
        """dR/da and d2R/da2."""
        a = self.adstock(x).clamp(min=1e-9)
        g, ag = self.gamma, a ** self.gamma
        d = ag + self.kg
        r1 = self.alpha * g * self.kg * ag / (a * d ** 2)
        r2 = self.alpha * g * self.kg * ag * ((g - 1) * self.kg - (g + 1) * ag) / (a ** 2 * d ** 3)
        return r1, r2


def _two_loop(S, Y, g, h0):
    """L-BFGS direction. The recursion runs on small Gram matrices on the CPU, so the GPU does a
    handful of matrix products and one transfer per iteration instead of hundreds of small kernels."""
    m = S.shape[0]
    hg = h0 * g
    gram = torch.cat([(S @ Y.T).flatten(), ((Y * h0) @ Y.T).flatten(), S @ g, Y @ hg]).cpu().numpy()
    sy, yy = gram[:m * m].reshape(m, m), gram[m * m:2 * m * m].reshape(m, m)
    sg, yhg = gram[2 * m * m:2 * m * m + m], gram[2 * m * m + m:]
    rho = np.where(sy.diagonal() > 1e-14, 1.0 / np.maximum(sy.diagonal(), 1e-14), 0.0)
    a = np.zeros(m)
    for i in range(m - 1, -1, -1):
        a[i] = rho[i] * (sg[i] - sy[i, i + 1:] @ a[i + 1:])
    scale = 1.0
    if rho[-1] > 0 and yy[-1, -1] > 0:
        scale = float(np.clip(sy[-1, -1] / yy[-1, -1], 0.05, 20.0))
    yd = scale * (yhg - yy @ a)                  # y_i . d for the initial direction
    b = np.zeros(m)
    for i in range(m):
        b[i] = rho[i] * (yd[i] + (a[:i] - b[:i]) @ sy[:i, i])
    ab = torch.as_tensor(np.stack([a, a - b]), dtype=g.dtype, device=g.device)
    return scale * h0 * (g - ab[0] @ Y) + ab[1] @ S


def _projected_lbfgs(fg, z, lo, hi, h0, max_iter: int, tol: float, memory: int):
    """Minimise fg over the box [lo, hi]. h0 is a diagonal approximation of the inverse Hessian."""
    f, g = fg(z)
    n = z.numel()
    S_all = torch.zeros((memory, n), dtype=z.dtype, device=z.device)
    Y_all = torch.zeros_like(S_all)
    count, residual, it = 0, float("inf"), 0
    for it in range(1, max_iter + 1):
        residual = (z - torch.minimum(torch.maximum(z - g, lo), hi)).abs().max().item()
        if residual <= tol:
            break
        free = (~(((z <= lo + 1e-12) & (g > 0)) | ((z >= hi - 1e-12) & (g < 0)))).to(z.dtype)
        g_free = g * free
        d = h0 * g_free
        if count:
            d = _two_loop(S_all[-count:] * free, Y_all[-count:] * free, g_free, h0)
        d = -d * free
        if count and torch.dot(d, g).item() >= 0:          # not a descent direction: restart memory
            count, d = 0, -h0 * g_free
        step, accepted = 1.0, False
        for _ in range(30):
            z_new = torch.minimum(torch.maximum(z + step * d, lo), hi)
            f_new, g_new = fg(z_new)
            gain, slope, value = torch.stack([f_new - f, torch.dot(g, z_new - z), f]).tolist()
            if gain <= 1e-4 * slope + 1e-12 * abs(value):
                accepted = True
                break
            step *= 0.4
        if not accepted:
            if not count:
                break
            count = 0
            continue
        s, y = z_new - z, g_new - g
        if torch.dot(s, y).item() > 1e-14:
            S_all = torch.roll(S_all, -1, 0)
            Y_all = torch.roll(Y_all, -1, 0)
            S_all[-1], Y_all[-1] = s, y
            count = min(count + 1, memory)
        z, f, g = z_new, f_new, g_new
    return z, residual, it


def _solve_al(p: NLPProblem, settings: dict, device: str) -> NLPSolution:
    t0 = time.perf_counter()
    m = _Torch(p, device)
    C, P, T = p.shape
    nx, ny = C * P * T, P * T
    xs = m.upper.clamp(min=1.0)
    tol = settings["tol"]

    def unpack(z):
        return z[:nx].view(C, P, T) * xs, z[nx:].view(P, T) * Y_SCALE

    lo = torch.cat([(m.lower / xs).flatten(), torch.zeros(ny, dtype=torch.float64, device=device)])
    hi = torch.cat([(m.upper / xs).flatten(), (m.slack / Y_SCALE).flatten()])
    x0 = m.lower + (m.upper - m.lower) * 0.3
    x0 = m.lower + (x0 - m.lower) * min(1.0, max(0.0, (p.budget - p.lower.sum()) / max(1e-9, (x0 - m.lower).sum().item())))
    y0 = torch.minimum(m.response(x0).sum(0), m.slack)
    z = torch.cat([(x0 / xs).flatten(), (y0 / Y_SCALE).flatten()])
    z = torch.minimum(torch.maximum(z, lo), hi)

    mu_occ = torch.zeros((P, T), dtype=torch.float64, device=device)
    mu_bud = torch.zeros((), dtype=torch.float64, device=device)
    mu_roas = torch.zeros((), dtype=torch.float64, device=device)
    rho = 1.0

    def constraints(x, y):
        spend = x.sum()
        return ((y - m.response(x).sum(0)) / Y_SCALE, (spend - p.budget) / B_SCALE,
                (p.roas_min * spend - (m.value * y).sum()) / B_SCALE)

    def objective(x, y):
        return -((m.value * y).sum() - p.eps * x.sum()) / F_SCALE

    def lagrangian(z_):
        x, y = unpack(z_)
        g_occ, g_bud, g_roas = constraints(x, y)
        pen = lambda g, mu: (torch.clamp(mu + rho * g, min=0) ** 2 - mu ** 2).sum() / (2 * rho)
        return objective(x, y) + pen(g_occ, mu_occ) + pen(g_bud, mu_bud) + pen(g_roas, mu_roas)

    def fg(z_):
        z_ = z_.detach().requires_grad_()
        val = lagrangian(z_)
        (grad,) = torch.autograd.grad(val, z_)
        return val.detach(), grad

    def inverse_hessian_diag(z_):
        x, y = unpack(z_)
        g_occ, g_bud, g_roas = constraints(x, y)
        r1, r2 = m.curvature(x)
        w = torch.clamp(mu_occ + rho * g_occ, min=0)                    # (P, T)
        active = torch.ones_like(g_occ)      # assume binding: a too-small curvature overshoots
        K2 = (m.K ** 2).transpose(1, 2)                                 # (C, T, T): [t, s]
        curv = w / Y_SCALE * (-r2) + rho * active * (r1 / Y_SCALE) ** 2  # (C, P, T)
        hx = torch.bmm(curv, K2)
        if (mu_bud + rho * g_bud).item() > 0:
            hx = hx + rho / B_SCALE ** 2
        hx = hx * xs ** 2
        hy = rho * active + 1e-3
        return 1.0 / torch.cat([hx.flatten(), hy.flatten()]).clamp(min=1e-3)

    history, prev_viol, total_inner, status = [], float("inf"), 0, "max_iterations"
    for outer in range(1, settings["max_outer"] + 1):
        inner_tol = max(tol * 0.3, 0.1 * 0.5 ** outer)
        z, residual, its = _projected_lbfgs(fg, z, lo, hi, inverse_hessian_diag(z), settings["max_inner"],
                                            inner_tol, settings["memory"])
        total_inner += its
        with torch.no_grad():
            x, y = unpack(z)
            g_occ, g_bud, g_roas = constraints(x, y)
            viol = max(g_occ.max().item(), g_bud.item(), g_roas.item(), 0.0)
            # primal residual including complementarity
            comp = max(torch.maximum(g_occ, -mu_occ / rho).abs().max().item(),
                       torch.maximum(g_bud, -mu_bud / rho).abs().item(),
                       torch.maximum(g_roas, -mu_roas / rho).abs().item())
            mu_occ = torch.clamp(mu_occ + rho * g_occ, min=0)
            mu_bud = torch.clamp(mu_bud + rho * g_bud, min=0)
            mu_roas = torch.clamp(mu_roas + rho * g_roas, min=0)
            history.append({"outer": outer, "inner_iterations": total_inner, "rho": rho,
                            "primal_residual": viol, "complementarity": comp, "dual_residual": residual,
                            "al_loss": float(lagrangian(z).item()), "revenue": float((m.value * y).sum().item())})
        # the same violations in reporting units (room-nights; share of budget) must also be within tolerance
        in_units = max(g_occ.max().item() * Y_SCALE, g_bud.item() * B_SCALE / p.budget,
                       g_roas.item() * B_SCALE / p.budget)
        if comp <= tol and in_units <= tol and residual <= tol:
            status = "optimal"
            break
        if max(comp, in_units) > 0.25 * prev_viol:
            rho = min(rho * 3.0, 1e4)
        prev_viol = max(comp, in_units)

    with torch.no_grad():
        x, y = unpack(z)
        spend = x.sum().item()
        raw_occ = torch.clamp(y - m.response(x).sum(0), min=0).max().item()
        violation = {
            "budget": max(spend - p.budget, 0) / p.budget,
            "occupancy": torch.clamp(y - m.slack, min=0).max().item(),
            "served_vs_response": raw_occ,
            "roas": max(p.roas_min * spend - (m.value * y).sum().item(), 0) / max(p.budget, 1),
            "pacing": max(torch.clamp(m.lower - x, min=0).max().item(), torch.clamp(x - m.upper, min=0).max().item()),
        }
        # feasibility polish: pull spend above the floor back onto the budget, cap y by response
        floor = m.lower.sum().item()
        if spend > p.budget > floor:
            x = m.lower + (x - m.lower) * (p.budget - floor) / (spend - floor)
        response = m.response(x)
        y = torch.minimum(torch.minimum(y, response.sum(0)), m.slack)
        revenue, spend = (m.value * y).sum().item(), x.sum().item()
        mu_demand = mu_occ * F_SCALE / Y_SCALE
        lam_b = mu_bud.item() * F_SCALE / B_SCALE
        mu_r = mu_roas.item() * F_SCALE / B_SCALE
        full = y >= m.slack - 1e-6
        lam_occ = torch.where(full, torch.clamp(m.value * (1 + mu_r) - mu_demand, min=0), torch.zeros_like(y))
        tensor_device = z.device.type

    if status != "optimal" and revenue < p.roas_min * spend * (1 - 1e-3):
        status = "infeasible_roas"
    np_ = lambda t_: t_.detach().cpu().numpy()
    return NLPSolution(np_(x), np_(y), np_(response), revenue, spend, revenue / max(spend, 1e-9), lam_b, mu_r,
                       np_(mu_demand), np_(lam_occ), violation, history[-1]["dual_residual"], status,
                       f"torch-{device}", time.perf_counter() - t0, total_inner, history, tensor_device)


def _solve_scipy(p: NLPProblem, settings: dict, method="trust-constr", time_limit=600.0) -> NLPSolution:
    """Independent CPU reference with analytic sparse derivatives."""
    from scipy.optimize import Bounds, NonlinearConstraint, LinearConstraint, minimize
    import scipy.sparse as sp

    t0 = time.perf_counter()
    C, P, T = p.shape
    nx, ny = C * P * T, P * T
    xs = np.maximum(p.upper, 1.0)
    lag = np.arange(T)[None, :] - np.arange(T)[:, None]
    K = np.where(lag >= 0, p.lam[:, None, None] ** np.maximum(lag, 0), 0.0)   # (C, s, t)
    carry = p.a_init[:, :, None] * p.lam[:, None, None] ** (np.arange(T) + 1)
    g = p.gamma[:, None, None]
    kg = p.kappa[:, None, None] ** g

    def parts(z):
        x = z[:nx].reshape(C, P, T) * xs
        a = np.maximum(np.einsum("cps,cst->cpt", x, K) + carry, 1e-9)
        return x, a, a ** g

    def resp(z):
        _, _, ag = parts(z)
        return p.alpha * ag / (ag + kg)

    def con(z):
        x = z[:nx].reshape(C, P, T) * xs
        y = z[nx:] * Y_SCALE
        occ = (y - resp(z).sum(0).ravel()) / Y_SCALE
        return np.append(occ, (p.roas_min * x.sum() - p.value.ravel() @ y) / B_SCALE)

    rows_base = np.arange(ny).reshape(P, T)

    def jac(z):
        _, a, ag = parts(z)
        r1 = p.alpha * g * kg * ag / (a * (ag + kg) ** 2)
        blocks_r, blocks_c, data = [], [], []
        s_idx, t_idx = np.nonzero(lag >= 0)                     # spend day s affects night t
        for c in range(C):
            for q in range(P):
                v = -K[c, s_idx, t_idx] * r1[c, q, t_idx] * xs[c, q, s_idx] / Y_SCALE
                blocks_r.append(rows_base[q, t_idx])
                blocks_c.append((c * P + q) * T + s_idx)
                data.append(v)
        blocks_r.append(np.arange(ny)); blocks_c.append(nx + np.arange(ny)); data.append(np.ones(ny))
        blocks_r.append(np.full(nx, ny)); blocks_c.append(np.arange(nx)); data.append(p.roas_min * xs.ravel() / B_SCALE)
        blocks_r.append(np.full(ny, ny)); blocks_c.append(nx + np.arange(ny)); data.append(-p.value.ravel() * Y_SCALE / B_SCALE)
        return sp.csr_matrix((np.concatenate(data), (np.concatenate(blocks_r), np.concatenate(blocks_c))),
                             shape=(ny + 1, nx + ny))

    def hess(z, v):
        _, a, ag = parts(z)
        d = ag + kg
        r2 = p.alpha * g * kg * ag * ((g - 1) * kg - (g + 1) * ag) / (a ** 2 * d ** 3)
        w = v[:ny].reshape(P, T) / Y_SCALE
        blocks = []
        for c in range(C):
            for q in range(P):
                Kx = (K[c] * xs[c, q][:, None])
                blocks.append(sp.csr_matrix((Kx * (-w[q] * r2[c, q])[None, :]) @ Kx.T))
        blocks.append(sp.csr_matrix((ny, ny)))
        return sp.block_diag(blocks, format="csr")

    cost_x = p.eps * xs.ravel() / F_SCALE
    cost_y = -p.value.ravel() * Y_SCALE / F_SCALE
    cost = np.concatenate([cost_x, cost_y])
    bounds = Bounds(np.concatenate([(p.lower / xs).ravel(), np.zeros(ny)]),
                    np.concatenate([(p.upper / xs).ravel(), p.slack.ravel() / Y_SCALE]))
    budget_row = np.concatenate([xs.ravel() / B_SCALE, np.zeros(ny)])
    z0 = np.concatenate([(p.lower / xs).ravel() * 1.01, np.zeros(ny)])
    z0 = np.clip(z0, bounds.lb, bounds.ub)
    history = []

    if method == "SLSQP":
        cons = [{"type": "ineq", "fun": lambda z: -con(z), "jac": lambda z: -jac(z).toarray()},
                {"type": "ineq", "fun": lambda z: p.budget / B_SCALE - budget_row @ z, "jac": lambda z: -budget_row}]
        res = minimize(lambda z: cost @ z, z0, jac=lambda z: cost, method="SLSQP",
                       bounds=Bounds(bounds.lb, bounds.ub), constraints=cons,
                       options={"maxiter": 500, "ftol": 1e-10})
    else:
        def stop(xk, state):
            history.append({"outer": state.nit, "primal_residual": float(state.constr_violation),
                            "dual_residual": float(state.optimality)})
            return time.perf_counter() - t0 > time_limit

        cons = [NonlinearConstraint(con, -np.inf, 0.0, jac=jac, hess=hess),
                LinearConstraint(sp.csr_matrix(budget_row), -np.inf, p.budget / B_SCALE)]
        res = minimize(lambda z: cost @ z, z0, jac=lambda z: cost, hess=lambda z: sp.csr_matrix((nx + ny, nx + ny)),
                       method="trust-constr", bounds=bounds, constraints=cons, callback=stop,
                       options={"maxiter": 3000, "gtol": 1e-5, "xtol": 1e-10, "barrier_tol": 1e-6,
                                "sparse_jacobian": True})

    z = np.clip(res.x, bounds.lb, bounds.ub)
    x = z[:nx].reshape(C, P, T) * xs
    y = z[nx:].reshape(P, T) * Y_SCALE
    spend = x.sum()
    R = resp(z)
    violation = {"budget": max(spend - p.budget, 0) / p.budget,
                 "occupancy": float(np.maximum(y - p.slack, 0).max()),
                 "served_vs_response": float(np.maximum(y - R.sum(0), 0).max()),
                 "roas": max(p.roas_min * spend - (p.value * y).sum(), 0) / max(p.budget, 1),
                 "pacing": 0.0}
    y = np.minimum(y, R.sum(0))
    revenue = float((p.value * y).sum())
    timed_out = time.perf_counter() - t0 > time_limit
    status = "time_limit" if timed_out else ("optimal" if res.success else "not_converged")
    nan = np.full((P, T), np.nan)
    return NLPSolution(x, y, R, revenue, float(spend), revenue / max(spend, 1e-9), np.nan, np.nan, nan, nan,
                       violation, float(getattr(res, "optimality", np.nan)), status, f"scipy-{method}",
                       time.perf_counter() - t0, int(res.nit), history)


def solve(p: NLPProblem, cfg: dict, backend: str = "auto", **scipy_options) -> NLPSolution:
    """backend: auto | cuda | cpu (same algorithm on CPU torch) | scipy | slsqp."""
    settings = cfg["nlp"]
    if backend == "auto":
        backend = "cuda" if dev.cuda_available() else "cpu"
    if backend == "cuda" and not dev.cuda_available():
        dev.record_fallback("nlp", "torch-cuda", "torch-cpu", "CUDA unavailable")
        backend = "cpu"
    if p.lower.sum() > p.budget * (1 + 1e-9):
        raise ValueError(f"infeasible: pacing floors total ${p.lower.sum():,.0f}, above the ${p.budget:,.0f} budget")
    if backend in ("scipy", "slsqp"):
        sol = _solve_scipy(p, settings, "SLSQP" if backend == "slsqp" else "trust-constr", **scipy_options)
    else:
        sol = _solve_al(p, settings, backend)
    dev.record_backend("nlp", sol.backend)
    get_logger("solver").info(
        "NLP %s n=%d status=%s revenue=%.0f spend=%.0f roas=%.2f %.2fs", sol.backend, p.n_variables, sol.status,
        sol.revenue, sol.spend, sol.roas, sol.seconds,
        extra={"data": {"violation": sol.violation, "kkt_residual": sol.kkt_residual, "iterations": sol.iterations}})
    return sol


def bid_plan(p: NLPProblem, sol: NLPSolution, ds, fit, cfg: dict):
    """Daily meta-search bid sheet. Spend is taken to scale with bid^elasticity."""
    import pandas as pd

    C, P, T = p.shape
    channels = cfg["channels"]
    hist = fit.base_spend[:C, :P, None]
    mult = np.clip((sol.x / hist) ** (1 / cfg["nlp"]["bid_elasticity"]), 0.3, 2.0)
    cpc = np.array([c["cpc"] for c in channels])[:, None, None]
    commission = np.array([c["commission"] for c in channels])[:, None, None]
    c_i, p_i, t_i = (a.ravel() for a in np.meshgrid(range(C), range(P), range(T), indexing="ij"))
    return pd.DataFrame({
        "channel": np.array(ds.meta["channels"])[c_i], "property": np.array(ds.meta["properties"])[p_i],
        "stay_day": t_i, "base_occupancy": ds.grid("base_occ")[p_i, t_i].round(4),
        "optimal_spend": sol.x.ravel().round(2), "pacing_floor": p.lower.ravel().round(2),
        "at_floor": (sol.x <= p.lower * 1.02 + 0.5).ravel(),
        "bid_multiplier": mult.ravel().round(3), "max_cpc": (cpc * mult).ravel().round(2),
        "commission_bid": (commission * mult).ravel().round(4),
        "expected_clicks": (sol.x / (cpc * mult)).ravel().round(1),
        "expected_incremental_room_nights": sol.response.ravel().round(3)})
