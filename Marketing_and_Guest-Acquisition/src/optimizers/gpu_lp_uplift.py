"""Per-guest offer allocation as a large-scale LP with integer rounding.

    max  sum_ij (tau_ij m_i - cost_ij) z_ij,   cost_ij = p_ij * face_cost_ij
    s.t. sum_j z_ij <= 1                                   one contact per guest
         sum_{i in house on night t} p_ij z_ij <= cap_rt   expected upgrade acceptances per tier and night (dual mu)
         sum_ij cost_ij z_ij <= promo budget               (dual lambda_budget)
         z in {0, 1}

Backends: restarted PDHG in PyTorch CUDA (native), NVIDIA cuOpt, and SciPy HiGHS on CPU.
GPU solutions are rounded by a parallel priority auction that cannot violate any constraint.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch

from src.core import device as dev
from src.core.logger import get_logger

ROOM_TIERS = ["Deluxe", "Oceanfront Suite"]


@dataclass
class LPProblem:
    w: np.ndarray            # (N, J) expected incremental margin
    cost: np.ndarray         # (N, J) expected subsidy
    p_offer: np.ndarray      # (N, J) acceptance probability under each offer
    uses_room: np.ndarray    # (J,) bool
    capacity: np.ndarray     # (2, P, T) upgrade rooms
    budget: float
    room_guest: np.ndarray   # guest index of each (guest, night) pair
    room_row: np.ndarray     # capacity row of each (guest, night) pair
    keep: np.ndarray         # flat (N*J) indices of variables with positive margin

    @property
    def shape(self):
        return self.w.shape

    def matrix(self):
        """Constraint matrix over the kept variables. Rows: capacity, budget, then one per guest."""
        N, J = self.shape
        n_cap = self.capacity.size
        col_of = -np.ones(N * J, np.int64)
        col_of[self.keep] = np.arange(self.keep.size)
        rows, cols, vals = [], [], []
        for j in np.flatnonzero(self.uses_room):
            col = col_of[self.room_guest * J + j]
            ok = col >= 0
            rows.append(self.room_row[ok]); cols.append(col[ok]); vals.append(self.p_offer[self.room_guest[ok], j])
        k = np.arange(self.keep.size)
        rows.append(np.full(k.size, n_cap)); cols.append(k); vals.append(self.cost.ravel()[self.keep])
        rows.append(n_cap + 1 + self.keep // J); cols.append(k); vals.append(np.ones(k.size))
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n_cap + 1 + N, k.size))
        b = np.concatenate([self.capacity.ravel(), [self.budget], np.ones(N)])
        return A, b, self.w.ravel()[self.keep]


@dataclass
class LPSolution:
    assignment: np.ndarray   # (N,) offer index 0..J-1, or -1 for No Offer
    z_lp: np.ndarray         # (N, J) fractional solution
    mu: np.ndarray           # (2, P, T) shadow price per unit of upgrade capacity
    lambda_budget: float
    lp_objective: float
    objective: float         # integer objective
    expected_cost: float
    violation: dict
    rel_gap: float
    status: str
    backend: str
    seconds: float
    solve_seconds: float
    rounding_seconds: float
    iterations: int
    history: list
    tensor_device: str = "cpu"

    def max_violation(self) -> float:
        return max(self.violation.values())


def build_problem(guests, p_offer: np.ndarray, tau: np.ndarray, deluxe: np.ndarray, suite: np.ndarray,
                  cfg: dict, promo_budget: float | None = None) -> LPProblem:
    offers = cfg["offers"]
    N, J = p_offer.shape
    P, T = deluxe.shape
    face = np.column_stack([np.full(N, o["face_cost"]) if o["face_cost"] is not None else guests["spa_face_cost"]
                            for o in offers]).astype(float)
    cost = p_offer * face
    w = tau * guests["margin_at_stake"].to_numpy()[:, None] - cost
    los = guests["los"].to_numpy().astype(int)
    guest = np.repeat(np.arange(N), los)
    night = guests["arrival_day"].to_numpy()[guest] + (np.arange(guest.size) - np.repeat(np.cumsum(los) - los, los))
    inside = night < T
    guest, night = guest[inside], night[inside]
    tier = guests["room_type"].to_numpy()[guest]
    row = (tier * P + guests["property_id"].to_numpy()[guest]) * T + night
    capacity = np.floor(np.stack([deluxe, suite]))
    budget = float(cfg["lp"]["promo_budget"] if promo_budget is None else promo_budget)
    return LPProblem(w, cost, p_offer, np.array([o["uses_room"] for o in offers]), capacity, budget,
                     guest, row, np.flatnonzero(w.ravel() > 0))


def _pdhg(A: sp.csr_matrix, b: np.ndarray, w: np.ndarray, settings: dict, device: str):
    """max w'z, Az <= b, 0 <= z <= 1 by primal-dual hybrid gradient with restarts and diagonal scaling."""
    f64 = dict(dtype=torch.float64, device=device)
    coo = A.tocoo()
    m, n = coo.shape
    r = torch.tensor(coo.row, dtype=torch.int64, device=device)
    k = torch.tensor(coo.col, dtype=torch.int64, device=device)
    v = torch.tensor(coo.data, **f64)
    b_t, c = torch.tensor(b, **f64), -torch.tensor(w, **f64)
    dr, dc = torch.ones(m, **f64), torch.ones(n, **f64)

    def reduce(idx, vals, size, how):
        return torch.zeros(size, **f64).scatter_reduce(0, idx, vals, how, include_self=False)

    for how in ["amax"] * 10 + ["sum"]:                    # Ruiz, then Pock-Chambolle
        scaled = (v * dr[r] * dc[k]).abs()
        rn, cn = reduce(r, scaled, m, how), reduce(k, scaled, n, how)
        dr /= torch.where(rn > 0, rn, 1.0).sqrt()
        dc /= torch.where(cn > 0, cn, 1.0).sqrt()

    vs = v * dr[r] * dc[k]
    As = torch.sparse_coo_tensor(torch.stack([r, k]), vs, (m, n), check_invariants=False).coalesce().to_sparse_csr()
    At = torch.sparse_coo_tensor(torch.stack([k, r]), vs, (n, m), check_invariants=False).coalesce().to_sparse_csr()
    mv = lambda M, x: torch.mv(M, x)
    cs, bs, ub = c * dc, b_t * dr, 1.0 / dc

    x = torch.ones(n, **f64) / np.sqrt(n)
    for _ in range(40):
        x = mv(At, mv(As, x))
        sigma_max = x.norm()
        x /= sigma_max
    eta = 0.99 / sigma_max.sqrt().item()
    omega = (cs.norm() / bs.norm().clamp(min=1e-12)).item() or 1.0
    b_norm = 1.0 + b_t.norm().item()

    def kkt(z_s, y_s):
        z, y = z_s * dc, y_s * dr
        primal = torch.clamp(mv(As, z_s) - bs, min=0) / dr
        reduced = c + mv(At, y_s) / dc
        p_obj, d_obj = torch.dot(c, z), -torch.dot(b_t, y) + torch.clamp(reduced, max=0).sum()
        values = torch.stack([primal.norm() / b_norm, (p_obj - d_obj).abs() / (1 + p_obj.abs() + d_obj.abs()),
                              p_obj, d_obj])
        return values.tolist()

    z, y = torch.zeros(n, **f64), torch.zeros(m, **f64)
    z0, y0, z_sum, y_sum = z, y, torch.zeros_like(z), torch.zeros_like(y)
    since, last_restart_err, prev_err = 0, float("inf"), float("inf")
    history, status, it = [], "iteration_limit", 0
    every, tol = settings["check_every"], settings["tol"]
    Az = mv(As, z)
    while it < settings["max_iters"]:
        tau, sig = eta / omega, eta * omega
        for _ in range(every):
            z_new = torch.minimum(torch.clamp(z - tau * (cs + mv(At, y)), min=0), ub)
            Az_new = mv(As, z_new)
            y = torch.clamp(y + sig * (2 * Az_new - Az - bs), min=0)
            z, Az = z_new, Az_new
            z_sum += z
            y_sum += y
        it += every
        since += every
        cur, avg = kkt(z, y), kkt(z_sum / since, y_sum / since)
        use_avg = avg[0] + avg[1] < cur[0] + cur[1]
        best = avg if use_avg else cur
        err = best[0] + best[1]
        history.append({"iteration": it, "primal_residual": best[0], "dual_gap": best[1],
                        "objective": -best[2], "dual_bound": -best[3]})
        zc, yc = (z_sum / since, y_sum / since) if use_avg else (z, y)
        if best[0] <= tol and best[1] <= tol:
            z, y, status = zc, yc, "optimal"
            break
        if err <= 0.2 * last_restart_err or (err <= 0.8 * last_restart_err and err > prev_err) or since >= 0.36 * it:
            z, y = zc.clone(), yc.clone()
            dz, dy = (z - z0).norm().item(), (y - y0).norm().item()
            if dz > 1e-10 and dy > 1e-10:
                omega = float(np.exp(0.5 * np.log(dy / dz) + 0.5 * np.log(omega)))
            z0, y0, z_sum, y_sum = z, y, torch.zeros_like(z), torch.zeros_like(y)
            since, last_restart_err, prev_err = 0, err, float("inf")
            Az = mv(As, z)
        else:
            prev_err = err
    if status != "optimal":
        z, y = zc, yc
    final = history[-1]
    return ((z * dc).cpu().numpy(), (y * dr).cpu().numpy(), final["dual_gap"], status, it, history, z.device.type)


def _cuopt(A, b, w, settings, integer=False, time_limit=60.0):
    from cuopt.linear_programming import DataModel, Solve, SolverSettings

    model = DataModel()
    model.set_csr_constraint_matrix(A.data.astype(np.float64), A.indices.astype(np.int32), A.indptr.astype(np.int32))
    model.set_constraint_lower_bounds(np.full(A.shape[0], -np.inf))
    model.set_constraint_upper_bounds(np.asarray(b, np.float64))
    model.set_objective_coefficients(-np.asarray(w, np.float64))
    model.set_variable_lower_bounds(np.zeros(A.shape[1]))
    model.set_variable_upper_bounds(np.ones(A.shape[1]))
    s = SolverSettings()
    s.set_parameter("log_to_console", False)
    if integer:
        model.set_variable_types(np.full(A.shape[1], "I"))
        s.set_parameter("time_limit", float(time_limit))
    else:
        for name in ("absolute_primal_tolerance", "relative_primal_tolerance", "absolute_dual_tolerance",
                     "relative_dual_tolerance", "absolute_gap_tolerance", "relative_gap_tolerance"):
            s.set_parameter(name, float(settings["tol"]))
    sol = Solve(model, s)
    z = np.asarray(sol.get_primal_solution())
    status = str(sol.get_termination_reason())
    if z.size != A.shape[1]:
        raise RuntimeError(f"cuOpt returned no solution: {status}")
    return z, -np.asarray(sol.get_dual_solution()), status


def greedy_round(p: LPProblem, priority: np.ndarray, eligible: np.ndarray, device: str) -> np.ndarray:
    """Assign offers in priority order without breaking any limit, many guests per round on the device.

    priority and eligible are (N, J). Returns (N,) offer index or -1.
    """
    N, J = p.shape
    t = lambda a, dtype=torch.float64: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)
    n_cap = p.capacity.size
    keys = np.flatnonzero(eligible.ravel())
    col_of = -np.ones(N * J, np.int64)
    col_of[keys] = np.arange(keys.size)
    e_row, e_var, e_load = [np.full(keys.size, n_cap)], [np.arange(keys.size)], [p.cost.ravel()[keys]]
    for j in np.flatnonzero(p.uses_room):
        col = col_of[p.room_guest * J + j]
        ok = col >= 0
        e_row.append(p.room_row[ok]); e_var.append(col[ok]); e_load.append(p.p_offer[p.room_guest[ok], j])
    e_row, e_var = t(np.concatenate(e_row), torch.int64), t(np.concatenate(e_var), torch.int64)
    e_load = t(np.concatenate(e_load))
    remaining = t(np.append(p.capacity.ravel(), p.budget))
    guest = t(keys // J, torch.int64)
    n = keys.size

    order = torch.argsort(t(priority.ravel()[keys]), descending=True, stable=True)
    rank = torch.empty(n, dtype=torch.int64, device=device)
    rank[order] = torch.arange(n, device=device)
    # entries sorted by (row, rank) once; each round only masks them
    entry_order = torch.argsort(e_row * (n + 1) + rank[e_var])
    e_row, e_var, e_load = e_row[entry_order], e_var[entry_order], e_load[entry_order]

    alive = torch.ones(n, dtype=torch.bool, device=device)
    taken = torch.zeros(n, dtype=torch.bool, device=device)
    for _ in range(2000):
        misfit = torch.zeros(n, dtype=torch.int32, device=device)
        misfit.index_add_(0, e_var, (e_load > remaining[e_row] + 1e-9).int())
        alive &= misfit == 0
        live = alive.nonzero().squeeze(1)
        if live.numel() == 0:
            break
        best = torch.full((N,), n, dtype=torch.int64, device=device)
        best.scatter_reduce_(0, guest[live], rank[live], "amin", include_self=True)
        cand = torch.zeros(n, dtype=torch.bool, device=device)
        cand[order[best[best < n]]] = True
        use = cand[e_var]
        row, var, load = e_row[use], e_var[use], e_load[use]
        total = torch.cumsum(load, 0)
        start = torch.ones_like(row, dtype=torch.bool)
        start[1:] = row[1:] != row[:-1]
        offset = (total - load)[start]
        within = total - offset[torch.cumsum(start.long(), 0) - 1]
        over = torch.zeros(n, dtype=torch.int32, device=device)
        over.index_add_(0, var, (within > remaining[row] + 1e-9).int())
        accept = cand & (over == 0)
        if not accept.any():                       # floating-point edge: drop the top candidate
            alive[live[rank[live].argmin()]] = False
            continue
        taken |= accept
        remaining.index_add_(0, e_row[accept[e_var]], -e_load[accept[e_var]])
        done = torch.zeros(N, dtype=torch.bool, device=device)
        done[guest[accept]] = True
        alive &= ~done[guest]
    assignment = -np.ones(N, np.int64)
    chosen = keys[taken.cpu().numpy()]
    assignment[chosen // J] = chosen % J
    return assignment


def evaluate(p: LPProblem, assignment: np.ndarray):
    """Objective, expected cost, capacity load and violations of an integer assignment."""
    N, J = p.shape
    z = np.zeros((N, J))
    on = assignment >= 0
    z[np.flatnonzero(on), assignment[on]] = 1
    load = np.zeros(p.capacity.size)
    for j in np.flatnonzero(p.uses_room):
        np.add.at(load, p.room_row, (p.p_offer[:, j] * z[:, j])[p.room_guest])
    cost = float((p.cost * z).sum())
    violation = {"contact": float(max(z.sum(1).max() - 1, 0)),
                 "upgrade_capacity": float(max((load - p.capacity.ravel()).max(), 0)),
                 "budget": float(max(cost - p.budget, 0) / max(p.budget, 1))}
    return float((p.w * z).sum()), cost, load.reshape(p.capacity.shape), violation


def solve(p: LPProblem, cfg: dict, backend: str = "auto", milp_time_limit: float = 60.0) -> LPSolution:
    """backend: auto | pdhg (torch, CUDA or CPU) | cuopt | highs."""
    settings = cfg["lp"]
    gpu = dev.cuda_available()
    if backend == "auto":
        backend = "pdhg" if gpu else "highs"
    if backend == "cuopt" and not dev.cuopt_available():
        dev.record_fallback("lp", "cuopt", "highs", "cuOpt or CUDA unavailable")
        backend = "highs"
    device = "cuda" if gpu and backend != "highs" else "cpu"
    t0 = time.perf_counter()
    A, b, w = p.matrix()
    N, J = p.shape
    history, iterations, tensor_device = [], 0, device
    assignment = None

    if p.keep.size == 0:
        z, y, gap, status = np.zeros(0), np.zeros(A.shape[0]), 0.0, "optimal"
    elif backend == "pdhg":
        z, y, gap, status, iterations, history, tensor_device = _pdhg(A, b, w, settings, device)
    elif backend == "cuopt":
        try:
            z, y, status = _cuopt(A, b, w, settings)
            gap = np.nan
        except Exception as exc:  # noqa: BLE001
            dev.record_fallback("lp", "cuopt", "highs", f"{type(exc).__name__}: {exc}")
            backend, device = "highs", "cpu"
    if p.keep.size and backend == "highs":
        from scipy.optimize import Bounds, LinearConstraint, linprog, milp

        res = linprog(-w, A_ub=A, b_ub=b, bounds=(0, 1), method="highs")
        if res.x is None:
            raise RuntimeError(f"HiGHS failed: {res.message}")
        z, y, gap, status, tensor_device = res.x, -res.ineqlin.marginals, 0.0, "optimal", "cpu"
        mip = milp(-w, integrality=np.ones(w.size), bounds=Bounds(0, 1),
                   constraints=LinearConstraint(A, -np.inf, b),
                   options={"time_limit": milp_time_limit, "mip_rel_gap": 1e-3}) if milp_time_limit else None
        if mip is not None and mip.x is not None:
            full = np.zeros(N * J)
            full[p.keep] = mip.x
            full = full.reshape(N, J)
            assignment = np.where(full.max(1) > 0.5, full.argmax(1), -1)
    t_solve = time.perf_counter() - t0

    z_lp = np.zeros(N * J)
    z_lp[p.keep] = np.clip(z, 0, 1)
    z_lp = z_lp.reshape(N, J)
    y = np.where(y < 1e-7, 0.0, y)
    t1 = time.perf_counter()
    if assignment is None or max(evaluate(p, assignment)[3].values()) > 1e-6:
        scale = max(p.w.max(), 1e-9)
        eligible = np.zeros(N * J, bool)
        eligible[p.keep] = True
        # follow the LP first, then fill leftover capacity with the best remaining margins
        assignment = greedy_round(p, np.round(z_lp, 3) + 1e-3 * p.w / scale, eligible.reshape(N, J), device)
    t_round = time.perf_counter() - t1

    objective, cost, _, violation = evaluate(p, assignment)
    n_cap = p.capacity.size
    sol = LPSolution(assignment, z_lp, y[:n_cap].reshape(p.capacity.shape), float(y[n_cap]),
                     float((p.w * z_lp).sum()), objective, cost, violation, float(gap), status,
                     {"pdhg": f"torch-{device} PDHG", "cuopt": "cuopt", "highs": "scipy-highs"}[backend],
                     time.perf_counter() - t0, t_solve, t_round, iterations, history, tensor_device)
    dev.record_backend("lp", sol.backend)
    get_logger("solver").info(
        "LP %s vars=%d status=%s lp=%.0f int=%.0f solve %.2fs round %.2fs", sol.backend, p.keep.size, status,
        sol.lp_objective, objective, t_solve, t_round, extra={"data": {"violation": violation, "iterations": iterations}})
    return sol


def audit(p: LPProblem, sol: LPSolution, guests, cfg: dict, p0: np.ndarray, seed: int = 0) -> dict:
    """Optimised allocation against propensity targeting, both scored on the synthetic ground truth."""
    offers = cfg["offers"]
    N, J = p.shape
    device = "cuda" if dev.cuda_available() else "cpu"
    # naive: most likely bookers first, each given the offer they are most likely to accept
    priority = guests["propensity"].to_numpy()[:, None] + 1e-4 * p.p_offer
    naive = greedy_round(p, priority, np.ones((N, J), bool), device)

    true_tau = guests[[f"true_tau_{o['key']}" for o in offers]].to_numpy()
    true_p = np.clip(guests["true_p0"].to_numpy()[:, None] + true_tau, 0, 1)
    face = p.cost / np.maximum(p.p_offer, 1e-12)
    margin = guests["margin_at_stake"].to_numpy()
    segment = guests["true_segment"].to_numpy()

    def score(assignment):
        on = assignment >= 0
        i, j = np.flatnonzero(on), assignment[on]
        subsidy = true_p[i, j] * face[i, j]
        sure = segment[i] == "Sure Thing"
        _, _, _, violation = evaluate(p, assignment)
        return {"offers": int(on.sum()),
                "sure_things_targeted": int(sure.sum()),
                "persuadables_targeted": int((segment[i] == "Persuadable").sum()),
                "lost_causes_targeted": int((segment[i] == "Lost Cause").sum()),
                "subsidy": float(subsidy.sum()), "subsidy_on_sure_things": float(subsidy[sure].sum()),
                "true_incremental_margin": float((true_tau[i, j] * margin[i] - subsidy).sum()),
                "max_violation": max(violation.values())}

    best, base = score(sol.assignment), score(naive)
    # how often actual acceptances exceed the rooms that were planned on an expected-value basis
    rng = np.random.default_rng(seed)
    over, rows = 0.0, 0
    for j in np.flatnonzero(p.uses_room):
        chosen = sol.assignment == j
        for _ in range(100):
            accepted = chosen & (rng.random(N) < true_p[:, j])
            used = np.bincount(p.room_row, weights=accepted[p.room_guest].astype(float), minlength=p.capacity.size)
            planned = np.bincount(p.room_row, weights=chosen[p.room_guest].astype(float), minlength=p.capacity.size)
            over += float((used > p.capacity.ravel())[planned > 0].sum())
            rows += int((planned > 0).sum())
    return {"optimised": best, "naive_propensity": base,
            "sure_things_excluded_vs_naive": base["sure_things_targeted"] - best["sure_things_targeted"],
            "sure_things_total": int((segment == "Sure Thing").sum()),
            "cannibalization_savings": base["subsidy_on_sure_things"] - best["subsidy_on_sure_things"],
            "incremental_margin_lift": best["true_incremental_margin"] - base["true_incremental_margin"],
            "upgrade_overbooking_probability": over / max(rows, 1)}
