"""Optimality, KKT and constraint tests for the marketing NLP."""
from dataclasses import replace

import numpy as np
import pytest

from src.core import device as dev
from src.optimizers import gpu_nlp_mmm as nlp

TOL = 1e-4
needs_cuda = pytest.mark.skipif(not dev.cuda_available(), reason="no CUDA device")


@pytest.fixture(scope="module")
def problem(ds, mmm, cfg):
    return nlp.build_problem(ds, mmm, cfg)


@pytest.fixture(scope="module")
def solution(problem, cfg):
    return nlp.solve(problem, cfg, "auto")


def test_kkt_and_constraints(problem, solution):
    assert solution.status == "optimal"
    assert solution.kkt_residual <= TOL
    assert solution.max_violation() <= TOL
    assert solution.spend <= problem.budget * (1 + TOL)
    assert (solution.x >= problem.lower - TOL).all() and (solution.x <= problem.upper + TOL).all()
    assert (solution.y <= problem.slack + TOL).all()
    assert (solution.y <= solution.response.sum(0) + TOL).all()
    assert solution.lambda_budget >= 0 and (solution.lambda_occ >= 0).all()


@needs_cuda
def test_runs_on_gpu_tensors(solution):
    assert solution.backend == "torch-cuda"
    assert solution.tensor_device == "cuda"


def test_matches_independent_scipy_solver(problem, cfg):
    small = nlp.subset(problem, 2, 14)
    ours = nlp.solve(small, cfg, "auto")
    reference = nlp.solve(small, cfg, "slsqp")
    assert reference.status == "optimal"
    assert ours.revenue == pytest.approx(reference.revenue, rel=1e-3)


def test_budget_shadow_price_matches_finite_difference(problem, cfg, solution):
    step = 0.02 * problem.budget
    up = nlp.solve(replace(problem, budget=problem.budget + step), cfg)
    down = nlp.solve(replace(problem, budget=problem.budget - step), cfg)
    marginal = (up.revenue - down.revenue) / (2 * step)
    # lambda prices the objective, which carries the small spend tie-break
    assert solution.lambda_budget + problem.eps == pytest.approx(marginal, rel=0.05)


def test_spend_leaves_sold_out_nights(problem, solution):
    full = problem.slack == 0
    assert full.any(), "the generator must create sold-out nights"
    at_floor = solution.x <= problem.lower * 1.02 + 0.5
    assert at_floor[:, full].mean() > 0.8
    assert solution.x.sum(0)[full].mean() < 0.4 * solution.x.sum(0)[~full].mean()
    assert np.allclose(solution.y[full], 0)


def test_roas_floor_is_enforced(problem, cfg):
    loose = nlp.solve(replace(problem, budget=problem.budget * 6, roas_min=0.0), cfg)
    floor = loose.roas * 1.3
    tight = nlp.solve(replace(problem, budget=problem.budget * 6, roas_min=floor), cfg)
    assert tight.roas >= floor * (1 - 1e-3)
    assert tight.spend < loose.spend
    assert tight.mu_roas > 0


def test_pacing_floor_above_budget_is_rejected(problem, cfg):
    with pytest.raises(ValueError, match="infeasible"):
        nlp.solve(replace(problem, budget=problem.lower.sum() * 0.5), cfg)


def test_cpu_fallback_agrees(problem, cfg, solution, monkeypatch):
    monkeypatch.setenv("HMO_FORCE_CPU", "1")
    cpu = nlp.solve(problem, cfg, "auto")
    assert cpu.backend == "torch-cpu" and cpu.tensor_device == "cpu"
    assert cpu.revenue == pytest.approx(solution.revenue, rel=1e-4)
