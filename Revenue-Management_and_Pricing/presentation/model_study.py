"""Measure the model and scenario comparisons used in the presentation (writes model_study.json)."""
import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from src.optimization import dynamic_pricing as dp            # noqa: E402
from src.optimization.network_rm import NetworkRM             # noqa: E402
from src.pipeline import RMSPipeline                          # noqa: E402
from src.utils.artifact_exporter import ArtifactExporter      # noqa: E402

p = RMSPipeline(exporter=ArtifactExporter(tempfile.mkdtemp()))
p.generate_data()
p.train()
out = {"leaderboard": p.forecaster.leaderboard, "flow_models": [], "solvers": {}, "scenarios": {}}

# 1. each demand model carried through network RM and pricing, always scored on true demand
for model in ("pytorch_monotonic_nn", "causal_dml", "xgboost_monotonic"):
    p.forecast = p.forecaster.forecast(p.data.future, model)
    p.net = NetworkRM(p.cfg, p.forecast)
    p.dlp, p.rlp = p.net.solve_dlp(), p.net.solve_rlp()
    for bid_name, bid in (("RLP", p.rlp["bid_prices"]), ("DLP", p.dlp["bid_prices"])):
        problem = dp.PricingProblem(p.cfg, p.forecast, bid, p.net.booking_limit)
        for kind in ("nlp", "qp"):
            res = dp.solve(problem, kind)
            k = p.compute_kpis(res["prices"], problem)
            out["flow_models"].append({
                "demand_model": model, "bid_prices": bid_name, "pricing": kind.upper(),
                "mean_elasticity": float(problem.eps.mean()), "mean_bid": float(bid.mean()),
                "revpar_lift_true": k["true_demand"]["lift"]["revpar_lift_pct"],
                "revpar_lift_model": k["model_demand"]["lift"]["revpar_lift_pct"],
                "adr_lift_true": k["true_demand"]["lift"]["adr_lift_pct"],
                "occ_change_true": k["true_demand"]["lift"]["occupancy_change_pts"],
                "converged": res["converged"], "seconds": res["seconds"]})
            print(out["flow_models"][-1], flush=True)

# 2. solver comparisons on the default (neural net) forecast
p.forecast = p.forecaster.forecast(p.data.future)
net = p.net = NetworkRM(p.cfg, p.forecast)
net.solve_dlp("cuopt"); net.solve_dlp("cupdlpx")           # warm-up
lp = []
for backend in ("cuopt", "cupdlpx", "highs"):
    r = net.solve_dlp(backend)
    lp.append({"solver": r["backend"], "objective": r["objective"], "seconds": r["seconds"],
               "mean_bid": float(r["bid_prices"].mean()), "nights_priced": float((r["bid_prices"] > 0.01).mean())})
out["solvers"]["dlp"] = lp
p.dlp, p.rlp = net.solve_dlp(), net.solve_rlp()
mip = net.solve_milp()
out["solvers"]["network"] = [
    {"model": "DLP (mean demand)", "objective": p.dlp["objective"], "seconds": p.dlp["seconds"],
     "mean_bid": float(p.dlp["bid_prices"].mean()), "nights_priced": float((p.dlp["bid_prices"] > 1).mean())},
    {"model": "RLP (500 scenarios)", "objective": p.rlp["objective"], "seconds": p.rlp["seconds"],
     "mean_bid": float(p.rlp["bid_prices"].mean()), "nights_priced": float((p.rlp["bid_prices"] > 1).mean())},
    {"model": "MILP (integer rooms)", "objective": mip["objective"], "seconds": mip["seconds"],
     "mean_bid": None, "nights_priced": None}]
problem = dp.PricingProblem(p.cfg, p.forecast, p.rlp["bid_prices"], net.booking_limit)
ours = dp.solve(problem, "qp")
qp = [{"solver": "PyTorch CUDA (ours)", "objective": dp.penalised_objective(problem, ours["prices"]),
       "seconds": ours["seconds"]}]
for name in ("OSQP", "CUOPT"):
    ref = dp.solve_qp_reference(problem, name)
    qp.append({"solver": "OSQP (CPU)" if name == "OSQP" else "cuOpt QP (GPU)", "objective": ref["objective"],
               "seconds": ref["seconds"]})
out["solvers"]["qp"] = qp

# 3. what-if scenarios shown in the UI
for pct in (0.0, 0.10, 0.20):
    r = p.optimize_network(overbooking_max_pct=pct, milp=False, sandbox=True)
    out["scenarios"].setdefault("overbooking", []).append(
        {"pct": pct, "revenue": r["rlp"]["objective"], "mean_bid": float(r["bid_prices"].bid_price.mean())})
for delta in (20, 40, 150):
    problem = dp.PricingProblem(p.cfg, p.forecast, p.rlp["bid_prices"], net.booking_limit,
                                {"smoothing_delta": delta})
    res = dp.solve(problem, "nlp")
    k = p.compute_kpis(res["prices"], problem)["true_demand"]["lift"]
    soft = res["diagnostics"]["soft_violations"]
    out["scenarios"].setdefault("smoothing", []).append(
        {"delta": delta, "revpar_lift": k["revpar_lift_pct"], "smoothing_cells": soft["smoothing_cells"],
         "capacity_cells": soft["capacity_cells"], "converged": res["converged"]})
(HERE / "model_study.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps({"solvers": out["solvers"], "scenarios": out["scenarios"]}, default=float))
