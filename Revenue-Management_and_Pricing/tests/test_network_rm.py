import numpy as np
import pytest

from src.optimization.network_rm import NetworkRM, solve_lp
from src.utils import gpu_manager as gm

GPU_BACKENDS = ["cuopt", "cupdlpx"] if gm.cuda_available() else []


@pytest.fixture(scope="module")
def tight(pipe):
    """Inflated demand so that capacity binds and controls must close something."""
    forecast = pipe.forecast.assign(d0=pipe.forecast.d0 * 1.8)
    return NetworkRM(pipe.cfg, forecast)


@pytest.mark.parametrize("backend", ["highs", *GPU_BACKENDS])
def test_shadow_prices_non_negative_and_optimal(tight, backend):
    reference = tight.solve_dlp("highs")
    result = tight.solve_dlp(backend)
    assert result["backend"] == backend
    assert result["bid_prices"].min() >= 0
    assert result["objective"] == pytest.approx(reference["objective"], rel=1e-3)
    x = result["solution"].x
    assert (tight.A @ x - tight._b(tight.booking_limit)).max() < 0.5
    # complementary slackness: a night with a positive price is (nearly) full
    used = (tight.A @ x)[:tight.n_cap].reshape(tight.H, tight.R)
    assert (used >= tight.booking_limit - 1.0)[result["bid_prices"] > 5].all()


def test_duals_match_finite_difference(tight):
    base = tight.solve_dlp("highs")
    t, r = np.unravel_index(base["bid_prices"].argmax(), base["bid_prices"].shape)
    cap = tight.booking_limit.copy()
    cap[t, r] += 0.01
    more = solve_lp(tight.c, tight.A, tight._b(cap), tight._ub(tight.demand), "highs")
    assert (more.objective - base["objective"]) / 0.01 == pytest.approx(base["bid_prices"][t, r], rel=0.05)


def test_los_fencing_follows_hurdle_rates(tight):
    bid = tight.solve_dlp()["bid_prices"]
    hurdle = tight.hurdle_rates(bid)
    np.testing.assert_allclose(hurdle[2, 2], bid[2:5].sum(0))              # arrival day 2, three nights
    controls = tight.los_controls(bid)
    closed = (controls.filter(like="open_") == 0).to_numpy()
    assert closed.any() and not closed.all()
    revenue = tight.stay_revenue()
    for s, segment in enumerate(tight.segments):
        expected = revenue[..., s].ravel() >= hurdle.ravel() - 0.01
        assert (controls[f"open_{segment}"].to_numpy() == expected).all()


def test_randomized_lp(pipe):
    net, rlp = pipe.net, pipe.rlp
    assert rlp["scenarios"] == pipe.cfg["network"]["n_scenarios"]
    assert rlp["bid_prices"].min() >= 0 and np.isfinite(rlp["bid_prices"]).all()
    demand, limit = net.sample_scenarios(8)
    assert (demand >= 0).all()
    assert (limit >= net.capacity).all() and (limit <= net.capacity * 1.1 + 1e-9).all()


def test_batched_rlp_matches_independent_cpu_solves(pipe):
    net = pipe.net
    rlp = net.solve_rlp(n_scenarios=6)
    demand, limit = net.sample_scenarios(6)
    cpu = [solve_lp(net.c, net.A, net._b(limit[i]), net._ub(demand[i]), "highs").objective for i in range(6)]
    assert rlp["objective"] == pytest.approx(np.mean(cpu), rel=2e-3)


def test_milp_is_integral_and_feasible(pipe):
    result = pipe.net.solve_milp()
    x = result["allocation"]
    np.testing.assert_array_equal(x, np.round(x))
    assert result["max_violation"] <= 1e-6
