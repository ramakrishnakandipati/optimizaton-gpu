"""Generate data, train, optimise, benchmark and export every artifact under outputs/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api.service import Service, jsonable  # noqa: E402
from src.core import device as dev  # noqa: E402
from src.core.logger import output_dir  # noqa: E402
from src.core.schemas import ClosedLoopRequest, DataRequest, TrainRequest  # noqa: E402
from src.optimizers import gpu_nlp_mmm as nlp_mod  # noqa: E402
from src.optimizers import pipeline_orchestrator as orch  # noqa: E402
from src.viz import plots  # noqa: E402

MEDIA_KEYS = ("status", "backend", "iterations", "solve_seconds", "kkt_residual", "violation", "spend", "revenue",
              "roas", "sellout", "n_variables", "new_room_nights")
OFFER_KEYS = ("status", "backend", "iterations", "solve_seconds", "rounding_seconds", "n_variables",
              "n_positive_margin", "margin_lift", "lp_bound", "integrality_gap", "violation", "offers", "audit",
              "expected_cost")


def main() -> int:
    service = Service()
    print("hardware:", json.dumps(dev.hardware_report(), indent=1))
    service.generate(DataRequest())
    training = service.train(TrainRequest())
    result = service.closed_loop(ClosedLoopRequest())
    cfg, ds, mmm = service.cfg, service.ds, service.mmm

    points = []
    for budget in [200e3, 350e3, 500e3, 650e3, 900e3, 1200e3, 1600e3]:
        s = nlp_mod.solve(nlp_mod.build_problem(ds, mmm, cfg, budget=budget), cfg)
        points.append({"budget": budget, "revenue": s.revenue, "spend": s.spend, "roas": s.roas,
                       "lambda_budget": s.lambda_budget, "status": s.status})

    print("scaling benchmark (several minutes)")
    rows = orch.benchmark(nlp_mod.build_problem(ds, mmm, cfg), service._offer_problem(None), cfg,
                          nlp_factors=(0.04, 0.2, 1, 4, 16, 64), lp_factors=(0.2, 1, 4),
                          scipy_max_size=2500, scipy_time_limit=600)

    media, offers = result["media"], result["offers"]
    files = plots.static_plots(media, offers, points, rows, output_dir("plots"))
    files += plots.interactive(media, offers, points, rows, output_dir("interactive"))

    report = jsonable({
        "hardware": dev.hardware_report(), "training": training, "kpis": result["kpis"], "rounds": result["rounds"],
        "converged": result["converged"], "frontier": points, "scaling_benchmark": rows,
        "media": {k: media[k] for k in MEDIA_KEYS} | {"lambda_budget": media["shadow_prices"]["budget"]},
        "offers": {k: offers[k] for k in OFFER_KEYS}
        | {"tiers": offers["shadow_prices"]["tiers"], "lambda_budget": offers["shadow_prices"]["budget"]}})
    (output_dir("logs") / "benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"kpis": report["kpis"], "media": report["media"], "benchmark": rows}, indent=1, default=str))
    print("\n".join(files + list(result["files"].values())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
