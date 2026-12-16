"""Stage 2: network revenue management (DLP, Monte Carlo RLP, MILP) with length-of-stay controls.

max  sum revenue_{a,L,r,s} x_{a,L,r,s} - sum upgrade_cost_r u_{t,r}
s.t. sum_{stays covering t} x_{.,r,.} - u_{t,r} + u_{t,r-1} <= capacity_{t,r}     (dual = bid price)
     u_{t,r} - u_{t,r-1} - sum_{stays covering t} x_{.,r,.} <= 0                  (cascade flow balance)
     0 <= x <= demand, u >= 0
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.data.synthetic_generator import los_distribution
from src.utils import gpu_manager as gm
from src.utils.logger import get_logger


# ---------------------------------------------------------------------------- LP backends
@dataclass
class LPSolution:
    x: np.ndarray
    duals: np.ndarray          # >= 0 for <= rows of a maximisation
    objective: float           # maximisation value
    seconds: float
    status: str
    backend: str


def _lp_cuopt(c, A, b, ub, tol, integer=None, time_limit=None):
    from cuopt.linear_programming import DataModel, Solve, SolverSettings

    m = DataModel()
    m.set_csr_constraint_matrix(A.data.astype(np.float64), A.indices.astype(np.int32), A.indptr.astype(np.int32))
    m.set_constraint_lower_bounds(np.full(A.shape[0], -np.inf))
    m.set_constraint_upper_bounds(np.asarray(b, np.float64))
    m.set_objective_coefficients(np.asarray(c, np.float64))
    m.set_variable_lower_bounds(np.zeros(A.shape[1]))
    m.set_variable_upper_bounds(np.asarray(ub, np.float64))
    s = SolverSettings()
    s.set_parameter("log_to_console", False)
    if integer is not None:
        m.set_variable_types(np.where(integer, "I", "C"))
        s.set_parameter("time_limit", float(time_limit))
        s.set_parameter("mip_relative_gap", 1e-3)
    else:
        for name in ("absolute_primal_tolerance", "relative_primal_tolerance", "absolute_dual_tolerance",
                     "relative_dual_tolerance", "absolute_gap_tolerance", "relative_gap_tolerance"):
            s.set_parameter(name, float(tol))
    sol = Solve(m, s)
    status = str(sol.get_termination_reason())
    x = np.asarray(sol.get_primal_solution())
    if x.size != A.shape[1]:
        raise RuntimeError(f"cuOpt returned no solution: {status}")
    y = None if integer is not None else -np.asarray(sol.get_dual_solution())
    return x, y, status


def _lp_cupdlpx(c, A, b, ub, tol):
    import cupdlpx

    m = cupdlpx.Model(objective_vector=np.asarray(c, np.float64), constraint_matrix=A.astype(np.float64),
                      constraint_lower_bound=np.full(A.shape[0], -np.inf),
                      constraint_upper_bound=np.asarray(b, np.float64),
                      variable_lower_bound=np.zeros(A.shape[1]), variable_upper_bound=np.asarray(ub, np.float64))
    m.setParams(OutputFlag=False, OptimalityTol=tol, FeasibilityTol=tol, TimeLimit=600)
    m.optimize()
    if m.X is None:
        raise RuntimeError(f"cuPDLPx returned no solution: {m.Status}")
    return np.asarray(m.X), -np.asarray(m.Pi), str(m.Status)


def _lp_highs(c, A, b, ub, tol):
    from scipy.optimize import linprog

    res = linprog(c, A_ub=A, b_ub=b, bounds=np.column_stack([np.zeros(len(ub)), ub]), method="highs")
    if res.x is None:
        raise RuntimeError(f"HiGHS failed: {res.message}")
    return res.x, -res.ineqlin.marginals, "Optimal" if res.status == 0 else res.message


LP_BACKENDS = {"cuopt": _lp_cuopt, "cupdlpx": _lp_cupdlpx, "highs": _lp_highs}


def solve_lp(c, A, b, ub, backend="cuopt", tol=1e-4, task="network.lp") -> LPSolution:
    """min c'x, Ax <= b, 0 <= x <= ub. Falls back to HiGHS (recorded) if a GPU backend fails."""
    if backend != "highs" and not gm.cuda_available():
        gm.record_fallback(task, backend, "highs", "CUDA unavailable")
        backend = "highs"
    A = A.tocsr()
    t0 = time.perf_counter()
    try:
        x, y, status = LP_BACKENDS[backend](c, A, b, ub, tol)
    except Exception as exc:  # noqa: BLE001
        if backend == "highs":
            raise
        gm.record_fallback(task, backend, "highs", f"{type(exc).__name__}: {exc}")
        backend = "highs"
        x, y, status = _lp_highs(c, A, b, ub, tol)
    seconds = time.perf_counter() - t0
    gm.record_backend(task, backend)
    x = np.clip(x, 0, ub)
    y = np.where(y < 1e-7, 0.0, y)
    get_logger("solver").info("%s %s rows=%d cols=%d nnz=%d status=%s %.3fs", task, backend, *A.shape, A.nnz,
                              status, seconds, extra={"data": {
                                  "objective": float(-(c @ x)), "max_primal_violation": float((A @ x - b).max()),
                                  "solve_seconds": seconds}})
    return LPSolution(x, y, float(-(c @ x)), seconds, status, backend)


# ---------------------------------------------------------------------------- network model
class NetworkRM:
    def __init__(self, cfg: dict, forecast: pd.DataFrame):
        self.cfg, net = cfg, cfg["network"]
        self.rooms, self.segments = list(cfg["room_types"]), list(cfg["segments"])
        self.H = int(forecast.day_index.max()) + 1
        self.R, self.S, self.Lmax = len(self.rooms), len(self.segments), net["los_max"]
        H, R, S, L = self.H, self.R, self.S, self.Lmax
        f = forecast.sort_values(["day_index", "room_idx", "segment_idx"])
        self.dates = f.date.drop_duplicates().to_numpy()
        self.d0 = f.d0.to_numpy().reshape(H, R, S)
        self.p0 = f.p0.to_numpy().reshape(H, R, S)    # reference rate per segment
        self.capacity = np.array([cfg["room_types"][r]["capacity"] for r in self.rooms], float)

        cancel = np.array([cfg["demand"]["cancel_rate"][s] for s in self.segments])
        self.cancel = (self.d0 * cancel).sum(2) / np.maximum(self.d0.sum(2), 1e-9)        # (H, R)
        buffer = np.minimum(net["overbooking_safety"] * self.cancel / (1 - self.cancel), net["overbooking_max_pct"])
        self.overbooking = np.floor(self.capacity * buffer)

        # products: arrivals may start before day 0 so that early nights are not artificially empty
        a, los, r, s = (g.ravel() for g in np.meshgrid(np.arange(-(L - 1), H), np.arange(1, L + 1),
                                                      np.arange(R), np.arange(S), indexing="ij"))
        keep = a + los > 0
        self.prod_a, self.prod_L, self.prod_r, self.prod_s = a[keep], los[keep], r[keep], s[keep]
        n = self.n_prod = int(keep.sum())

        mixes = np.stack([los_distribution(cfg["segments"][k]["mean_los"], L) for k in self.segments])
        mean_los = (mixes * np.arange(1, L + 1)).sum(1)
        day = np.clip(self.prod_a, 0, H - 1)
        self.demand = (self.d0[day, self.prod_r, self.prod_s] / mean_los[self.prod_s]
                       * mixes[self.prod_s, self.prod_L - 1])

        cols = np.repeat(np.arange(n), self.prod_L)
        offset = np.arange(cols.size) - np.repeat(np.cumsum(self.prod_L) - self.prod_L, self.prod_L)
        night = self.prod_a[cols] + offset
        inside = (night >= 0) & (night < H)
        cols, night = cols[inside], night[inside]
        row = night * R + self.prod_r[cols]
        self.incidence = sp.csr_matrix((np.ones(cols.size), (row, cols)), shape=(H * R, n))
        self.revenue = np.bincount(cols, weights=self.p0[night, self.prod_r[cols], self.prod_s[cols]], minlength=n)

        # upgrade variables u[t, r] for r = 0..R-2
        U = H * (R - 1)
        t, k = (g.ravel() for g in np.meshgrid(np.arange(H), np.arange(R - 1), indexing="ij"))
        out = sp.csr_matrix((np.ones(U), (t * R + k, np.arange(U))), shape=(H * R, U))
        into = sp.csr_matrix((np.ones(U), (t * R + k + 1, np.arange(U))), shape=(H * R, U))
        cap_rows = sp.hstack([self.incidence, into - out])
        below = np.arange(U)[k > 0]
        chain = sp.csr_matrix((np.ones(below.size), (below, below - 1)), shape=(U, U))
        flow_rows = sp.hstack([-self.incidence[t * R + k], sp.identity(U) - chain])
        self.A = sp.vstack([cap_rows, flow_rows]).tocsr()
        self.n_cap = H * R
        self.c = np.concatenate([-self.revenue, np.asarray(net["upgrade_cost"], float)[k]])
        self.u_ub = np.full(U, self.capacity.sum())

    def _b(self, cap: np.ndarray) -> np.ndarray:
        return np.concatenate([cap.ravel(), np.zeros(self.A.shape[0] - self.n_cap)])

    def _ub(self, demand: np.ndarray) -> np.ndarray:
        return np.concatenate([demand, self.u_ub])

    @property
    def booking_limit(self) -> np.ndarray:
        return self.capacity + self.overbooking

    # -------------------------------------------------------------- DLP / RLP / MILP
    def solve_dlp(self, backend: str | None = None) -> dict:
        sol = solve_lp(self.c, self.A, self._b(self.booking_limit), self._ub(self.demand),
                       backend or self.cfg["network"]["dlp_backend"], self.cfg["network"]["lp_tolerance"],
                       "network.dlp")
        return {"solution": sol, "bid_prices": sol.duals[:self.n_cap].reshape(self.H, self.R),
                "objective": sol.objective, "seconds": sol.seconds, "backend": sol.backend}

    def sample_scenarios(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Monte Carlo demand and cancellation scenarios, generated on the GPU with CuPy."""
        xp, net = gm.array_module(), self.cfg["network"]
        rs = xp.random.RandomState(self.cfg["seed"] + 101)
        sigma = net["scenario_sigma"]
        day = xp.asarray(np.clip(self.prod_a, 0, self.H - 1))
        market = rs.standard_normal((k, 1))
        daily = rs.standard_normal((k, self.H))
        shock = xp.exp(sigma * (0.6 * market + 0.8 * daily[:, day]) - 0.5 * sigma ** 2)
        demand = rs.poisson(xp.asarray(self.demand)[None, :] * shock).astype(xp.float64)
        cancel = xp.asarray(self.cancel)[None] * xp.exp(0.35 * rs.standard_normal((k, self.H, self.R)))
        cap = xp.asarray(self.capacity)
        limit = xp.floor(xp.minimum(cap / (1 - xp.clip(cancel, 0, 0.6)), cap * (1 + net["overbooking_max_pct"])))
        gm.record_backend("network.scenarios", "cupy" if xp.__name__ == "cupy" else "numpy")
        return gm.to_numpy(demand), gm.to_numpy(limit)

    def solve_rlp(self, n_scenarios: int | None = None, backend: str | None = None) -> dict:
        """One LP per scenario; scenarios are stacked block-diagonally into batched GPU solves."""
        net = self.cfg["network"]
        K, batch = n_scenarios or net["n_scenarios"], net["scenario_batch"]
        backend = backend or net["rlp_backend"]
        t0 = time.perf_counter()
        demand, limit = self.sample_scenarios(K)
        duals, objectives, used = [], [], backend
        for start in range(0, K, batch):
            n = min(batch, K - start)
            A = sp.kron(sp.identity(n, format="csr"), self.A, format="csr")
            b = np.concatenate([self._b(limit[start + i]) for i in range(n)])
            ub = np.concatenate([self._ub(demand[start + i]) for i in range(n)])
            sol = solve_lp(np.tile(self.c, n), A, b, ub, backend, net["lp_tolerance"], "network.rlp")
            used = sol.backend
            duals.append(sol.duals.reshape(n, -1)[:, :self.n_cap])
            objectives.extend((-(sol.x.reshape(n, -1) @ self.c)).tolist())
        duals = np.concatenate(duals)
        return {"bid_prices": duals.mean(0).reshape(self.H, self.R),
                "bid_price_std": duals.std(0).reshape(self.H, self.R),
                "objective": float(np.mean(objectives)), "objective_std": float(np.std(objectives)),
                "scenarios": K, "seconds": time.perf_counter() - t0, "backend": used}

    def solve_milp(self) -> dict:
        """Integer room and upgrade allocation. A MILP has no duals: bid prices come from the LPs."""
        net = self.cfg["network"]
        rng = np.random.default_rng(self.cfg["seed"])
        demand = np.floor(self.demand + rng.random(self.n_prod))     # unbiased integer rounding
        ub = self._ub(demand)
        b = self._b(np.floor(self.booking_limit))
        integer = np.ones(self.A.shape[1], bool)
        t0 = time.perf_counter()
        backend = "cuopt"
        try:
            if not gm.cuda_available():
                raise RuntimeError("CUDA unavailable")
            x, _, status = _lp_cuopt(self.c, self.A.tocsr(), b, ub, None, integer, net["milp_time_limit"])
        except Exception as exc:  # noqa: BLE001
            from scipy.optimize import Bounds, LinearConstraint, milp

            gm.record_fallback("network.milp", "cuopt", "highs", f"{type(exc).__name__}: {exc}")
            res = milp(self.c, constraints=LinearConstraint(self.A, -np.inf, b), integrality=integer,
                       bounds=Bounds(0, ub), options={"time_limit": net["milp_time_limit"], "mip_rel_gap": 1e-3})
            x, status, backend = res.x, res.message, "highs"
        x = np.round(x)
        seconds = time.perf_counter() - t0
        gm.record_backend("network.milp", backend)
        violation = float((self.A @ x - b).max())
        get_logger("solver").info("network.milp %s status=%s %.3fs violation=%.2e", backend, status, seconds,
                                  violation)
        upgrades = x[self.n_prod:].reshape(self.H, self.R - 1)
        return {"objective": float(-(self.c @ x)), "seconds": seconds, "status": status, "backend": backend,
                "max_violation": violation, "upgrades_by_step": upgrades.sum(0).tolist(), "allocation": x}

    # -------------------------------------------------------------- controls
    def hurdle_rates(self, bid: np.ndarray) -> np.ndarray:
        """H[a, L, r] = sum of bid prices over the stay nights inside the horizon."""
        cum = np.vstack([np.zeros((1, self.R)), np.cumsum(bid, 0)])
        a = np.arange(self.H)[:, None]
        end = np.minimum(a + np.arange(1, self.Lmax + 1)[None, :], self.H)
        return cum[end] - cum[a]

    def stay_revenue(self) -> np.ndarray:
        """Reference revenue [a, L, r, s] of each stay inside the horizon."""
        cum = np.concatenate([np.zeros((1, self.R, self.S)), np.cumsum(self.p0, 0)])
        a = np.arange(self.H)[:, None]
        end = np.minimum(a + np.arange(1, self.Lmax + 1)[None, :], self.H)
        return cum[end] - cum[a]

    def los_controls(self, bid: np.ndarray) -> pd.DataFrame:
        hurdle, revenue = self.hurdle_rates(bid), self.stay_revenue()
        a, l, r = (g.ravel() for g in np.meshgrid(np.arange(self.H), np.arange(self.Lmax), np.arange(self.R),
                                                  indexing="ij"))
        out = pd.DataFrame({"arrival_date": self.dates[a], "room_type": np.asarray(self.rooms)[r], "los": l + 1,
                            "hurdle_rate": hurdle.ravel().round(2)})
        for s, seg in enumerate(self.segments):
            out[f"open_{seg}"] = (revenue[..., s].ravel() >= hurdle.ravel() - 0.01).astype(int)
        return out

    def bid_price_table(self, rlp: dict, dlp: dict) -> pd.DataFrame:
        t, r = (g.ravel() for g in np.meshgrid(np.arange(self.H), np.arange(self.R), indexing="ij"))
        sold = self.incidence @ dlp["solution"].x[:self.n_prod]
        return pd.DataFrame({
            "date": self.dates[t], "room_type": np.asarray(self.rooms)[r], "capacity": self.capacity[r].astype(int),
            "overbooking_limit": self.overbooking.ravel().astype(int),
            "bid_price": rlp["bid_prices"].ravel().round(2), "bid_price_std": rlp["bid_price_std"].ravel().round(2),
            "bid_price_dlp": dlp["bid_prices"].ravel().round(2), "expected_room_nights": sold.round(2),
        })
