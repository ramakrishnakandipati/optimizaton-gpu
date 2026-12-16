"""GPU vs CPU timings at 30 / 90 / 365 day horizons.

Each task is warmed up once before timing. CPU baselines run in this process: NumPy for
scenarios, HiGHS (sequential, one scenario at a time) for the RLP, XGBoost and PyTorch with
their default CPU threading. HiGHS solves to simplex accuracy while cuPDLPx stops at the
configured tolerance, so the RLP comparison is not at identical accuracy.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.synthetic_generator import generate                      # noqa: E402
from src.models.elasticity_forecaster import ElasticityForecaster      # noqa: E402
from src.optimization import dynamic_pricing as dp                     # noqa: E402
from src.optimization.network_rm import NetworkRM, solve_lp            # noqa: E402
from src.pipeline import load_config                                   # noqa: E402
from src.utils import gpu_manager as gm                                # noqa: E402
from src.utils.artifact_exporter import ArtifactExporter               # noqa: E402

CPU_SCENARIO_SAMPLE = 25


def timed(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def scenario_draws(xp, mean, k):
    rs = xp.random.RandomState(0)
    lam = xp.asarray(mean)[None, :] * xp.exp(0.22 * rs.standard_normal((k, mean.size)))
    out = rs.poisson(lam)
    if xp.__name__ == "cupy":
        xp.cuda.Device().synchronize()
    return out


def run_benchmark(horizons=(30, 90, 365), cfg: dict | None = None, exporter: ArtifactExporter | None = None) -> dict:
    if not gm.cuda_available():
        raise RuntimeError("the benchmark needs a CUDA GPU")
    import cupy
    import xgboost as xgb

    cfg = copy.deepcopy(cfg or load_config())
    K = cfg["network"]["n_scenarios"]
    base = generate(cfg)
    forecaster = ElasticityForecaster(cfg)
    forecaster.fit(base.demand, base.truth)
    rows = []

    def add(task, days, size, cpu, gpu, note=""):
        rows.append({"task": task, "horizon_days": days, "size": size, "cpu_seconds": cpu, "gpu_seconds": gpu,
                     "speedup": cpu / gpu, "note": note})
        print(f"{task:<22} {days:>4}d  cpu {cpu:9.3f}s  gpu {gpu:8.3f}s  x{cpu / gpu:6.2f}  {note}")

    for days in horizons:
        future = generate(cfg, horizon_days=days).future
        forecast = forecaster.forecast(future)
        net = NetworkRM(cfg, forecast)

        scenario_draws(cupy, net.demand, 4)
        add("monte_carlo", days, K * net.n_prod, timed(lambda: scenario_draws(np, net.demand, K)),
            timed(lambda: scenario_draws(cupy, net.demand, K)))

        demand, limit = net.sample_scenarios(K)
        net.solve_rlp(n_scenarios=4)                                            # warm-up
        gpu = net.solve_rlp()["seconds"]
        sample = min(CPU_SCENARIO_SAMPLE, K)
        cpu = timed(lambda: [solve_lp(net.c, net.A, net._b(limit[i]), net._ub(demand[i]), "highs", task="bench")
                             for i in range(sample)]) * K / sample
        add("randomized_lp", days, K * net.A.shape[1], cpu, gpu,
            f"CPU extrapolated from {sample} of {K} scenarios" if sample < K else "")

        bid = net.solve_dlp()["bid_prices"]
        problem = dp.PricingProblem(cfg, forecast, bid, net.booking_limit)
        dp.solve(dp.PricingProblem(cfg, forecast, bid, net.booking_limit, {"max_outer": 1}), "nlp")
        g = dp.solve(problem, "nlp", device="cuda")
        c = dp.solve(problem, "nlp", device="cpu")
        add("pricing_nlp", days, int(np.prod(problem.shape)) * g["starts"], c["seconds"], g["seconds"],
            f"iterations cpu={c['iterations']} gpu={g['iterations']}")

        x = np.random.default_rng(0).random((days * 288, 12), dtype=np.float32)    # same row count per day as the panel
        y = np.random.default_rng(1).poisson(3 + 4 * x[:, 0]).astype(np.float32)

        def fit(device):
            xgb.XGBRegressor(device=device, tree_method="hist", n_estimators=200, max_depth=6,
                             objective="count:poisson").fit(cupy.asarray(x) if device == "cuda" else x, y)

        fit("cuda")
        add("xgboost_training", days, x.shape[0], timed(lambda: fit("cpu")), timed(lambda: fit("cuda")))

    result = {"gpu": gm.hardware_report().get("gpu_name"), "cpu_threads": os.cpu_count(), "results": rows}
    (exporter or ArtifactExporter()).json(result, "benchmark_results.json")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="30,90,365")
    args = ap.parse_args()
    exporter = ArtifactExporter()
    result = run_benchmark(tuple(int(h) for h in args.horizons.split(",")), exporter=exporter)
    from src.visualization.plot_generator import plot_benchmark

    plot_benchmark(result, exporter)
