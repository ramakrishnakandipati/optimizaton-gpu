"""Capacity, optimality and shadow-price tests for the offer allocation LP/MILP."""
import copy

import numpy as np
import pandas as pd
import pytest

from src.core import device as dev
from src.optimizers import gpu_lp_uplift as lp

TOL = 1e-4
needs_cuda = pytest.mark.skipif(not dev.cuda_available(), reason="no CUDA device")


@pytest.fixture(scope="module")
def problem(ds, uplift, cfg):
    return lp.build_problem(ds.guests, uplift.p_offer, uplift.tau, ds.grid("deluxe_avail"), ds.grid("suite_avail"), cfg)


@pytest.fixture(scope="module")
def solution(problem, cfg):
    return lp.solve(problem, cfg)


@pytest.fixture(scope="module")
def highs(problem, cfg):
    return lp.solve(problem, cfg, "highs", milp_time_limit=30)


def check_integer_feasible(problem, assignment):
    _, cost, load, violation = lp.evaluate(problem, assignment)
    assert max(violation.values()) <= TOL, violation
    assert set(np.unique(assignment)) <= {-1, 0, 1, 2}
    assert (load <= problem.capacity + TOL).all()
    assert cost <= problem.budget + TOL


def test_integer_solution_is_feasible_and_near_bound(problem, solution):
    assert solution.status == "optimal"
    check_integer_feasible(problem, solution.assignment)
    assert solution.objective >= 0.98 * solution.lp_objective


@needs_cuda
def test_pdhg_runs_on_gpu(solution):
    assert solution.backend == "torch-cuda PDHG"
    assert solution.tensor_device == "cuda"


def test_pdhg_matches_highs(solution, highs, problem):
    assert solution.lp_objective == pytest.approx(highs.lp_objective, rel=2e-3)
    assert solution.lambda_budget == pytest.approx(highs.lambda_budget, rel=0.05)
    check_integer_feasible(problem, highs.assignment)


@pytest.mark.skipif(not dev.cuopt_available(), reason="cuOpt not available")
def test_cuopt_matches_highs(problem, highs, cfg):
    s = lp.solve(problem, cfg, "cuopt")
    assert s.backend == "cuopt"
    assert s.lp_objective == pytest.approx(highs.lp_objective, rel=2e-3)
    check_integer_feasible(problem, s.assignment)


@pytest.mark.parametrize("backend", ["auto", "highs"])
def test_upgrade_shadow_price_on_a_hand_solved_case(cfg, backend):
    """One night, one Deluxe room, expected acceptance 0.4: 2.5 guests fit, so the third sets the price 10 / 0.4."""
    toy = copy.deepcopy(cfg)
    toy["offers"] = [{"key": "upgrade", "name": "Upgrade", "face_cost": 0.0, "uses_room": True}]
    guests = pd.DataFrame({"margin_at_stake": [100.0] * 4, "los": [1] * 4, "arrival_day": [0] * 4,
                           "room_type": [0] * 4, "property_id": [0] * 4, "spa_face_cost": [0.0] * 4})
    tau = np.array([[0.3], [0.2], [0.1], [0.05]])
    p = lp.build_problem(guests, np.full((4, 1), 0.4), tau, np.array([[1.0]]), np.array([[0.0]]), toy, 1000.0)
    s = lp.solve(p, toy, backend, milp_time_limit=0)
    assert s.lp_objective == pytest.approx(55.0, rel=1e-3)
    assert s.mu[0, 0, 0] == pytest.approx(25.0, rel=1e-2)
    assert (s.assignment >= 0).tolist() == [True, True, False, False]


def test_budget_shadow_price_predicts_extra_margin(problem, cfg, solution):
    step = 0.02 * problem.budget
    more = copy.copy(problem)
    more.budget = problem.budget + step
    gain = lp.solve(more, cfg).lp_objective - solution.lp_objective
    assert gain == pytest.approx(solution.lambda_budget * step, rel=0.15)


def test_rounding_never_breaks_limits(problem):
    rng = np.random.default_rng(1)
    device = "cuda" if dev.cuda_available() else "cpu"
    assignment = lp.greedy_round(problem, rng.random(problem.shape), np.ones(problem.shape, bool), device)
    check_integer_feasible(problem, assignment)
    assert (assignment >= 0).any()


def test_zero_budget_gives_no_offers(ds, uplift, cfg):
    p = lp.build_problem(ds.guests, uplift.p_offer, uplift.tau, ds.grid("deluxe_avail"), ds.grid("suite_avail"),
                         cfg, promo_budget=0.0)
    s = lp.solve(p, cfg)
    assert (s.assignment < 0).all()


def test_sure_things_are_spared_compared_with_propensity_targeting(problem, solution, ds, uplift, cfg):
    audit = lp.audit(problem, solution, ds.guests, cfg, uplift.p0)
    assert audit["sure_things_excluded_vs_naive"] > 0
    assert audit["cannibalization_savings"] > 0
    assert audit["optimised"]["true_incremental_margin"] > audit["naive_propensity"]["true_incremental_margin"]
    assert audit["optimised"]["max_violation"] <= TOL
