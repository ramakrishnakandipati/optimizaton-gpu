import numpy as np
import pytest
from scipy.optimize import LinearConstraint, minimize

from src.optimization import dynamic_pricing as dp
from src.utils import gpu_manager as gm


@pytest.mark.parametrize("model", ["qp", "nlp"])
def test_hard_guardrails_hold_exactly(pipe, model):
    pb = pipe.problem
    prices = getattr(pipe, model)["prices"]
    assert getattr(pipe, model)["converged"]
    assert (prices >= pb.lo - 1e-9).all() and (prices <= pb.hi + 1e-9).all()
    assert (prices[..., pb.ota] >= prices[..., pb.bar] - 1e-9).all()                     # OTA parity
    assert (prices[..., pb.corp] <= pb.ratio * prices[..., pb.bar] + 1e-9).all()         # negotiated ceiling
    assert (np.diff(prices, axis=1) >= pb.gaps[None, :, None] - 1e-6).all()             # tier ladder


@pytest.mark.parametrize("model", ["qp", "nlp"])
def test_capacity_and_soft_guardrails(pipe, model):
    soft = getattr(pipe, model)["diagnostics"]["soft_violations"]
    T, R, S = pipe.problem.shape
    # each share is measured against the number of cells that constraint applies to
    assert soft["capacity_cells"] <= 0.05 * T * R
    assert soft["smoothing_cells"] <= 0.08 * (T - 1) * R * S
    assert soft["competitor_cells"] <= 0.05 * T * R * 2


def test_qp_objective_is_concave(pipe):
    pb = pipe.problem
    assert (pb.d0 * pb.eps / pb.p0 > 0).all()                       # Hessian = -2 diag(beta)
    rng = np.random.default_rng(0)
    a, b = (pb.lo + rng.random(pb.shape) * (pb.hi - pb.lo) for _ in range(2))
    mid = dp.penalised_objective(pb, (a + b) / 2)
    assert mid >= (dp.penalised_objective(pb, a) + dp.penalised_objective(pb, b)) / 2 - 1e-6


@pytest.mark.parametrize("solver", ["OSQP", *(["CUOPT"] if gm.cuda_available() else [])])
def test_qp_matches_reference_solver(pipe, solver):
    reference = dp.solve_qp_reference(pipe.problem, solver)
    ours = dp.penalised_objective(pipe.problem, pipe.qp["prices"])
    assert ours == pytest.approx(reference["objective"], rel=2e-3)


def test_nlp_matches_scipy_on_a_small_instance(pipe):
    """Capacity, ladder and parity only, 2 days, so trust-constr is a reliable reference."""
    forecast = pipe.forecast[pipe.forecast.day_index < 2]
    pb = dp.PricingProblem(pipe.cfg, forecast, np.full((2, 4), 20.0), np.full((2, 4), 1e6),
                           {"competitor_band": [0.01, 100.0], "smoothing_delta": 1e6})
    ours = dp.solve(pb, "nlp")
    n = int(np.prod(pb.shape))
    index = np.arange(n).reshape(pb.shape)
    rows, lower = [], []
    for t in range(2):
        for r in range(4):
            row = np.zeros(n)
            row[index[t, r, pb.ota]], row[index[t, r, pb.bar]] = 1, -1
            rows.append(row)
            lower.append(0)
            row = np.zeros(n)
            row[index[t, r, pb.bar]], row[index[t, r, pb.corp]] = pb.ratio, -1
            rows.append(row)
            lower.append(0)
        for r in range(3):
            for s in range(3):
                row = np.zeros(n)
                row[index[t, r + 1, s]], row[index[t, r, s]] = 1, -1
                rows.append(row)
                lower.append(pb.gaps[r])
    start = pb.repair(pb.p0.copy()).ravel()
    res = minimize(lambda p: -pb.profit(p.reshape(pb.shape), "nlp") / 1e3, start, method="trust-constr",
                   bounds=list(zip(pb.lo.ravel(), pb.hi.ravel())),
                   constraints=LinearConstraint(np.array(rows), lower, np.inf), options={"maxiter": 3000})
    assert ours["profit"] >= -res.fun * 1e3 * (1 - 2e-3)


def test_infeasible_guardrails_are_rejected(pipe):
    with pytest.raises(ValueError, match="infeasible"):
        dp.PricingProblem(pipe.cfg, pipe.forecast, pipe.rlp["bid_prices"], pipe.net.booking_limit,
                          {"ladder_gaps": [500, 500, 500]})
