"""Application state and JSON payloads, shared by the Flask API and the Streamlit in-process fallback."""
from __future__ import annotations

import json
import threading

import numpy as np

from src import flow as flow_mod
from src.core import device as dev
from src.core.logger import get_logger, output_dir
from src.core.schemas import ClosedLoopRequest, DataRequest, LPRequest, NLPRequest, TrainRequest, load_config
from src.data import synthetic_generator as data_mod
from src.ml import mmm_saturation as mmm_mod
from src.ml import uplift_cate as uplift_mod
from src.optimizers import gpu_lp_uplift as lp_mod
from src.optimizers import gpu_nlp_mmm as nlp_mod
from src.optimizers import pipeline_orchestrator as orch


def jsonable(obj):
    """NumPy to plain Python, NaN/inf to None."""
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


class Service:
    def __init__(self, config: dict | None = None):
        self.cfg = config or load_config()
        self.lock = threading.RLock()
        self.ds = self.mmm = self.uplift = None
        self.last: dict = {}

    # -------------------------------------------------------------- lifecycle
    def health(self) -> dict:
        return jsonable({"status": "ok", "hardware": dev.hardware_report(),
                         "data_loaded": self.ds is not None,
                         "models": {"mmm": self.mmm is not None, "uplift": self.uplift is not None},
                         "scale": None if self.ds is None else self._scale()})

    def _scale(self) -> dict:
        m = self.ds.meta
        return {"properties": m["n_properties"], "stay_nights": m["horizon_days"], "channels": m["n_channels"],
                "guests": len(self.ds.guests)}

    def generate(self, req: DataRequest) -> dict:
        with self.lock:
            values = req.model_dump(exclude_none=True)
            if "seed" in values:
                self.cfg["seed"] = values.pop("seed")
            self.cfg["data"].update(values)
            self.ds = data_mod.generate(self.cfg)
            self.mmm = self.uplift = None
            self.last = {}
            files = data_mod.save(self.ds, output_dir("data"))
            return jsonable({"scale": self._scale(), "files": files,
                             "sellout_nights": int((self.ds.grid("base_occ") >= 0.99).sum())})

    def ensure_data(self):
        if self.ds is None:
            self.generate(DataRequest())

    def train(self, req: TrainRequest) -> dict:
        with self.lock:
            self.ensure_data()
            if req.mmm_epochs:
                self.cfg["mmm"]["epochs"] = req.mmm_epochs
            if req.uplift_rounds:
                self.cfg["uplift"]["n_estimators"] = req.uplift_rounds
            self.mmm = mmm_mod.fit(self.ds, self.cfg)
            self.uplift = uplift_mod.fit(self.ds, self.cfg)
            mmm_mod.save(self.mmm, output_dir("models") / "mmm_hill_adstock.pt")
            uplift_mod.save(self.uplift, output_dir("models"))
            return jsonable(self._training_report())

    def _training_report(self) -> dict:
        return {"mmm": {"device": self.mmm.device, "seconds": self.mmm.seconds, "loss_curve": self.mmm.loss_curve,
                        "parameters": self.mmm.parameters(self.ds.meta["channels"], self.cfg["channels"])},
                "uplift": {"device": self.uplift.device, "seconds": self.uplift.seconds, "metrics": self.uplift.metrics}}

    def ensure_models(self):
        self.ensure_data()
        if self.mmm is None or self.uplift is None:
            self.train(TrainRequest())

    # -------------------------------------------------------------- macro
    def marketing_nlp(self, req: NLPRequest) -> dict:
        with self.lock:
            self.ensure_models()
            problem = nlp_mod.build_problem(self.ds, self.mmm, self.cfg, budget=req.budget, roas_min=req.roas_min,
                                            lower_frac=req.lower_frac, upper_frac=req.upper_frac)
            sol = nlp_mod.solve(problem, self.cfg, req.backend)
            out = self._media_payload(problem, sol, req.include_plan)
            if req.benchmark:
                other = "cpu" if "cuda" in sol.backend else "scipy"
                ref = nlp_mod.solve(problem, self.cfg, other, **({"time_limit": 120} if other == "scipy" else {}))
                out["benchmark"] = [{"backend": s.backend, "seconds": s.seconds, "objective": s.revenue,
                                     "status": s.status} for s in (sol, ref)]
            self.last["media"] = out
            return jsonable(out)

    def _media_payload(self, p, sol, include_plan=False) -> dict:
        ds, mmm = self.ds, self.mmm
        occ, demand = ds.grid("base_occ"), ds.grid("demand_index")
        hist = mmm.base_spend[:, :, None]
        open_nights = occ < 0.99
        adr = float(ds.grid("net_adr").mean())
        curves = []
        for c, name in enumerate(ds.meta["channels"]):
            point = float(sol.x[c][open_nights].mean())
            grid = np.linspace(0, max(float(p.upper[c].mean()), point) * 1.1, 80)
            alpha = float(mmm.alpha[c].mean() * demand.mean())
            value = lambda s, c=c: alpha * data_mod.hill(np.maximum(s / (1 - mmm.lam[c]), 1e-9), mmm.gamma[c], mmm.kappa[c]) * adr
            curves.append({"channel": name, "spend": grid, "revenue": value(grid), "point_spend": point,
                           "point_revenue": float(value(point)), "historical_spend": float(hist[c].mean())})
        floor = sol.x <= p.lower * 1.02 + 0.5
        full = ~open_nights
        distressed = occ < 0.65
        mean_on = lambda mask: float(sol.x.sum(0)[mask].mean()) if mask.any() else None
        plan = nlp_mod.bid_plan(p, sol, ds, mmm, self.cfg)
        out = {
            "status": sol.status, "backend": sol.backend, "solve_seconds": sol.seconds, "iterations": sol.iterations,
            "revenue": sol.revenue, "spend": sol.spend, "roas": sol.roas, "budget": p.budget, "roas_min": p.roas_min,
            "new_room_nights": float(sol.y.sum()), "n_variables": p.n_variables, "kkt_residual": sol.kkt_residual,
            "violation": sol.violation,
            "shadow_prices": {"budget": sol.lambda_budget, "roas_floor": sol.mu_roas,
                              "occupancy": sol.lambda_occ, "demand": sol.mu_demand},
            "channels": ds.meta["channels"], "properties": ds.meta["properties"],
            "channel_spend": [{"channel": n, "optimal": float(sol.x[c].sum()), "historical": float(hist[c].sum() * occ.shape[1])}
                              for c, n in enumerate(ds.meta["channels"])],
            "curves": curves,
            "heatmap": {"spend": sol.x.sum(0), "change": sol.x.sum(0) - hist.sum(0), "base_occupancy": occ},
            "sellout": {"nights": int(full.sum()), "mean_spend_sellout": mean_on(full),
                        "mean_spend_distressed": mean_on(distressed),
                        "share_at_floor_sellout": float(floor[:, full].mean()) if full.any() else None,
                        "share_at_floor_other": float(floor[:, open_nights].mean())},
            "history": sol.history,
            "bid_multipliers": plan.nlargest(25, "optimal_spend").to_dict("records"),
        }
        if include_plan:
            out["plan"] = plan.to_dict("records")
        return out

    # -------------------------------------------------------------- micro
    def _offer_problem(self, promo_budget, deluxe_scale=1.0, suite_scale=1.0):
        ds = self.ds
        return lp_mod.build_problem(ds.guests, self.uplift.p_offer, self.uplift.tau,
                                    ds.grid("deluxe_avail") * deluxe_scale, ds.grid("suite_avail") * suite_scale,
                                    self.cfg, promo_budget)

    def offers_lp(self, req: LPRequest) -> dict:
        with self.lock:
            self.ensure_models()
            problem = self._offer_problem(req.promo_budget, req.deluxe_cap_scale, req.suite_cap_scale)
            sol = lp_mod.solve(problem, self.cfg, req.backend)
            out = self._offer_payload(problem, sol, req.include_assignments)
            if req.benchmark:
                other = "highs" if "torch" in sol.backend or sol.backend == "cuopt" else "pdhg"
                ref = lp_mod.solve(problem, self.cfg, other, milp_time_limit=0)
                out["benchmark"] = [{"backend": s.backend, "seconds": s.seconds, "objective": s.objective,
                                     "status": s.status} for s in (sol, ref)]
            self.last["offers"] = out
            return jsonable(out)

    def _offer_payload(self, p, sol, include_assignments=False) -> dict:
        ds, offers = self.ds, self.cfg["offers"]
        audit = lp_mod.audit(p, sol, ds.guests, self.cfg, self.uplift.p0, self.cfg["seed"])
        _, _, load, _ = lp_mod.evaluate(p, sol.assignment)
        sample = np.random.default_rng(0).choice(len(ds.guests), min(2500, len(ds.guests)), replace=False)
        tiers = [{"room_tier": t, "mean_shadow_price": float(sol.mu[i].mean()),
                  "max_shadow_price": float(sol.mu[i].max()), "binding_share": float((sol.mu[i] > 1e-3).mean()),
                  "capacity": float(p.capacity[i].sum()), "expected_used": float(load[i].sum())}
                 for i, t in enumerate(lp_mod.ROOM_TIERS)]
        out = {
            "status": sol.status, "backend": sol.backend, "solve_seconds": sol.solve_seconds,
            "rounding_seconds": sol.rounding_seconds, "iterations": sol.iterations,
            "n_variables": int(p.w.size), "n_positive_margin": int(p.keep.size),
            "margin_lift": sol.objective, "lp_bound": sol.lp_objective,
            "integrality_gap": (sol.lp_objective - sol.objective) / max(abs(sol.lp_objective), 1.0),
            "expected_cost": sol.expected_cost, "promo_budget": p.budget,
            "offers": [{"offer": o["name"], "guests": int((sol.assignment == j).sum())} for j, o in enumerate(offers)]
                      + [{"offer": "No Offer", "guests": int((sol.assignment < 0).sum())}],
            "violation": sol.violation,
            "shadow_prices": {"budget": sol.lambda_budget, "tiers": tiers, "properties": ds.meta["properties"],
                              "upgrade": {t: sol.mu[i] for i, t in enumerate(lp_mod.ROOM_TIERS)}},
            "audit": audit,
            "scatter": {"baseline": self.uplift.p0[sample], "uplift": self.uplift.tau[sample].max(1),
                        "segment": ds.guests["true_segment"].to_numpy()[sample].tolist(),
                        "offered": (sol.assignment[sample] >= 0)},
            "history": sol.history,
        }
        if include_assignments:
            out["assignments"] = orch.crm_payload(ds, p, sol, self.cfg).to_dict("records")
        return out

    # -------------------------------------------------------------- closed loop
    def closed_loop(self, req: ClosedLoopRequest) -> dict:
        with self.lock:
            self.ensure_models()
            result = orch.closed_loop(self.ds, self.mmm, self.uplift, self.cfg, req.budget, req.roas_min,
                                      req.promo_budget, req.max_rounds)
            media = self._media_payload(result["media_problem"], result["media"])
            offers = self._offer_payload(result["offer_problem"], result["offers"])
            folder = output_dir("deliverables")
            files = orch.deliverables(self.ds, self.mmm, result, self.cfg, folder)
            rows = orch.benchmark(result["media_problem"], result["offer_problem"], self.cfg)
            speed = orch.speedup(rows, result["media_problem"].n_variables, int(result["offer_problem"].keep.size))
            kpis = {"incremental_room_revenue": result["media"].revenue,
                    "incremental_net_contribution": result["media"].revenue
                    - float((result["media"].y * self.ds.grid("marginal_cost")).sum()) - result["media"].spend,
                    "media_spend": result["media"].spend, "blended_roas": result["media"].roas,
                    "offer_margin_lift": result["offers"].objective,
                    "cannibalization_savings": offers["audit"]["cannibalization_savings"],
                    "gpu_speedup": speed["overall"], "gpu_speedup_nlp": speed["nlp"], "gpu_speedup_lp": speed["lp"]}
            out = {"kpis": kpis, "converged": result["converged"], "rounds": result["rounds"],
                   "benchmark": rows, "files": files, "media": media, "offers": offers,
                   "training": self._training_report(), "scale": self._scale()}
            out["flow"] = flow_mod.build_flow(self.ds, self.mmm, self.uplift, self.cfg, result, media, offers, kpis)
            (folder / "e2e_flow.json").write_text(json.dumps(out["flow"], indent=2, ensure_ascii=False),
                                                  encoding="utf-8")
            (folder / "kpi_summary.json").write_text(json.dumps(jsonable(
                {k: out[k] for k in ("kpis", "converged", "rounds", "benchmark", "scale")}), indent=2))
            self.last.update(media=media, offers=offers, loop=out)
            get_logger("api").info("closed loop complete", extra={"data": {"kpis": jsonable(kpis)}})
            return jsonable(out)
