"""End-to-end orchestration shared by the CLI runner, the Flask API and the tests."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.synthetic_generator import LEAD_SHARE, generate
from src.flow import build_flow
from src.models.elasticity_forecaster import ElasticityForecaster
from src.optimization import dynamic_pricing as dp
from src.optimization.network_rm import NetworkRM
from src.utils import gpu_manager as gm
from src.utils.artifact_exporter import ArtifactExporter
from src.utils.logger import ROOT, get_logger


def load_config(path: str | Path | None = None) -> dict:
    return yaml.safe_load(Path(path or ROOT / "config" / "default_config.yaml").read_text())


class StageError(RuntimeError):
    """A stage was requested before the stages it depends on."""


class RMSPipeline:
    def __init__(self, cfg: dict | None = None, exporter: ArtifactExporter | None = None):
        self.cfg = cfg or load_config()
        self.exporter = exporter or ArtifactExporter()
        self.log = get_logger()
        self.data = self.forecaster = self.forecast = None
        self.net = self.dlp = self.rlp = self.milp = self.qp = self.nlp = self.problem = self.kpis = None
        self.timings: dict[str, float] = {}
        self.ledger: np.ndarray | None = None       # rooms still sellable per (night, room)

    def _require(self, attr: str, stage: str):
        if getattr(self, attr) is None:
            raise StageError(f"run the '{stage}' stage first")

    def _timed(self, name: str, fn):
        t0 = time.perf_counter()
        self.log.info("stage %s: start (GPU %s)", name, gm.gpu_memory())
        out = fn()
        self.timings[name] = round(time.perf_counter() - t0, 2)
        self.log.info("stage %s: done in %.2fs", name, self.timings[name])
        return out

    # ------------------------------------------------------------------ stages
    def generate_data(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.cfg["seed"] = seed
        self.data = self._timed("data", lambda: generate(self.cfg))
        self.forecaster = self.forecast = self.net = self.dlp = self.rlp = self.nlp = self.qp = None
        self.problem = self.kpis = self.ledger = None
        return {"demand_rows": len(self.data.demand), "reservations": len(self.data.reservations),
                "rate_shop_rows": len(self.data.rate_shop),
                "horizon_days": int(self.data.future.day_index.max()) + 1}

    def train(self, demand_model: str = "pytorch_monotonic_nn") -> dict:
        self._require("data", "data/generate")

        def run():
            forecaster = ElasticityForecaster(self.cfg)
            report = forecaster.fit(self.data.demand, self.data.truth)
            forecaster.save(self.exporter.models)
            self.forecaster = forecaster
            self.forecast = forecaster.forecast(self.data.future, demand_model)
            return report

        report = self._timed("forecast", run)
        self.net = self.dlp = self.rlp = self.nlp = self.qp = self.problem = self.kpis = self.ledger = None
        return report

    def optimize_network(self, n_scenarios: int | None = None, overbooking_max_pct: float | None = None,
                         milp: bool = True, sandbox: bool = False) -> dict:
        """sandbox=True returns results without replacing the pipeline state."""
        self._require("forecast", "forecast/train")
        cfg = self.cfg
        if overbooking_max_pct is not None:
            cfg = {**cfg, "network": {**cfg["network"], "overbooking_max_pct": overbooking_max_pct}}

        def run():
            net = NetworkRM(cfg, self.forecast)
            dlp = net.solve_dlp()
            rlp = net.solve_rlp(n_scenarios)
            mip = net.solve_milp() if milp else None
            return net, dlp, rlp, mip

        net, dlp, rlp, mip = self._timed("network", run)
        if not sandbox:
            self.net, self.dlp, self.rlp, self.milp = net, dlp, rlp, mip
            self.nlp = self.qp = self.problem = self.kpis = self.ledger = None
        out = {"dlp": {k: dlp[k] for k in ("objective", "seconds", "backend")},
               "rlp": {k: rlp[k] for k in ("objective", "objective_std", "scenarios", "seconds", "backend")},
               "bid_prices": net.bid_price_table(rlp, dlp), "los_controls": net.los_controls(rlp["bid_prices"])}
        if mip:
            out["milp"] = {k: v for k, v in mip.items() if k != "allocation"}
        return out

    def optimize_pricing(self, models: tuple[str, ...] = ("qp", "nlp"), overrides: dict | None = None,
                         sandbox: bool = False) -> dict:
        self._require("rlp", "optimize/network-rm")

        def run():
            problem = dp.PricingProblem(self.cfg, self.forecast, self.rlp["bid_prices"], self.net.booking_limit,
                                        overrides)
            return problem, {m: dp.solve(problem, m) for m in models}

        problem, results = self._timed("pricing", run)
        if not sandbox:
            self.problem = problem
            self.qp, self.nlp = results.get("qp", self.qp), results.get("nlp", self.nlp)
            self.ledger = None
            if self.nlp:
                self.kpis = self.compute_kpis(self.nlp["prices"])
        out = {m: {k: v for k, v in r.items() if k not in ("prices", "history")} for m, r in results.items()}
        out["rates"] = self.rate_table(problem, results)
        primary = results.get("nlp") or results["qp"]
        out["kpis"] = self.compute_kpis(primary["prices"], problem)
        return out

    # ------------------------------------------------------------------ reporting
    def _true_demand(self) -> tuple[np.ndarray, np.ndarray]:
        """Ground-truth demand at the reference rate and true elasticity, per (t, r, s)."""
        f = self.data.future
        d0 = (f.groupby(["day_index", "room_idx", "segment_idx"]).true_demand_at_ref.sum().to_numpy())
        truth = self.data.truth.set_index(["room_type", "segment"]).true_elasticity
        eps = np.array([[truth[(r, s)] for s in self.cfg["segments"]] for r in self.cfg["room_types"]])
        return d0.reshape(self.problem_shape()), eps[None]

    def problem_shape(self) -> tuple[int, int, int]:
        return (int(self.data.future.day_index.max()) + 1, len(self.cfg["room_types"]), len(self.cfg["segments"]))

    def evaluate(self, prices: np.ndarray, d0: np.ndarray, eps, p0: np.ndarray) -> dict:
        """Revenue KPIs when demand D = d0 (p/p0)^-eps is sold up to the booking limit."""
        demand = d0 * (prices / p0) ** (-np.asarray(eps))
        limit = self.net.booking_limit
        fill = np.minimum(1.0, limit / np.maximum(demand.sum(2), 1e-9))
        booked = demand * fill[..., None]
        cancel = np.array([self.cfg["demand"]["cancel_rate"][s] for s in self.cfg["segments"]])
        stayed = booked * (1 - cancel)
        show = np.minimum(1.0, self.net.capacity / np.maximum(stayed.sum(2), 1e-9))     # walked guests
        stayed = stayed * show[..., None]
        revenue = (stayed * prices).sum()
        available = self.net.capacity.sum() * prices.shape[0]
        daily = (stayed * prices).sum((1, 2))
        return {"revenue": float(revenue), "room_nights": float(stayed.sum()),
                "adr": float(revenue / stayed.sum()), "occupancy": float(stayed.sum() / available),
                "revpar": float(revenue / available), "daily_revenue": daily.round(2).tolist()}

    def compute_kpis(self, prices: np.ndarray, problem: dp.PricingProblem | None = None) -> dict:
        """Baseline = static reference rate card (p0). Scored under the model and under the true demand."""
        pb = problem or self.problem
        true_d0, true_eps = self._true_demand()
        baseline = np.clip(pb.p0, pb.lo, pb.hi)
        out = {}
        for basis, (d0, eps) in {"model_demand": (pb.d0, pb.eps), "true_demand": (true_d0, true_eps)}.items():
            base, opt = self.evaluate(baseline, d0, eps, pb.p0), self.evaluate(prices, d0, eps, pb.p0)
            lift = {f"{k}_lift_pct": 100 * (opt[k] / base[k] - 1) for k in ("revpar", "adr", "revenue")}
            lift["occupancy_change_pts"] = 100 * (opt["occupancy"] - base["occupancy"])
            out[basis] = {"baseline": base, "optimized": opt, "lift": lift}
        return out

    def rate_table(self, problem: dp.PricingProblem, results: dict) -> pd.DataFrame:
        T, R, S = problem.shape
        t, r, s = (g.ravel() for g in np.meshgrid(np.arange(T), np.arange(R), np.arange(S), indexing="ij"))
        primary = "nlp" if "nlp" in results else "qp"
        prices = results[primary]["prices"]
        demand = problem.demand(prices, primary)
        out = pd.DataFrame({"date": problem.dates[t], "room_type": np.asarray(problem.rooms)[r],
                            "segment": np.asarray(problem.segments)[s], "recommended_rate": prices.ravel()})
        for m, res in results.items():
            out[f"rate_{m}"] = res["prices"].ravel()
        out["reference_rate"] = problem.p0.ravel().round(2)
        out["competitor_rate"] = problem.comp.ravel().round(2)
        out["bid_price"] = problem.pi.ravel().round(2)
        out["forecast_room_nights"] = demand.ravel().round(2)
        out["elasticity"] = problem.eps.ravel().round(3)
        return out

    # ------------------------------------------------------------------ booking simulator
    def _init_ledger(self):
        T, R, _ = self.problem.shape
        sold = self.problem.demand(self.nlp["prices"], "nlp")
        booked_share = np.empty((T, len(self.cfg["segments"])))
        for s, seg in enumerate(self.cfg["segments"]):
            edges = [b[0] for b in self.cfg["demand"]["lead_buckets"]] + [self.cfg["demand"]["lead_buckets"][-1][1] + 1]
            cum = np.concatenate([[0], np.cumsum(LEAD_SHARE[seg])])
            booked_share[:, s] = 1 - np.interp(np.arange(T), edges, cum / cum[-1])   # share already on the books
        on_books = (sold * booked_share[:, None, :]).sum(2)
        self.ledger = np.floor(np.maximum(self.net.booking_limit - on_books, 0))

    def simulate_booking(self, arrival_date: str, los: int, room_type: str, segment: str, rooms: int = 1,
                         offered_rate: float | None = None, commit: bool = False) -> dict:
        self._require("nlp", "optimize/dynamic-pricing")
        if self.ledger is None:
            self._init_ledger()
        pb = self.problem
        names = [str(pd.Timestamp(d).date()) for d in pb.dates]
        if arrival_date not in names:
            raise ValueError(f"arrival_date must lie between {names[0]} and {names[-1]}")
        a = names.index(arrival_date)
        if a + los > len(names):
            raise ValueError("stay extends beyond the optimisation horizon")
        nights = slice(a, a + los)
        r0, s = pb.rooms.index(room_type), pb.segments.index(segment)
        trace = []

        def check(r: int, rate_override: float | None):
            quote = self.nlp["prices"][nights, r, s]
            rate = rate_override if rate_override is not None else float(quote.mean())
            hurdle = float(self.rlp["bid_prices"][nights, r].sum())
            free = int(self.ledger[nights, r].min())
            step = {"room_type": pb.rooms[r], "average_rate": round(rate, 2), "stay_value": round(rate * los, 2),
                    "hurdle": round(hurdle, 2), "rooms_available": free,
                    "rate_passes": bool(rate * los >= hurdle - 0.01), "inventory_passes": free >= rooms}
            trace.append(step)
            return step["rate_passes"] and step["inventory_passes"], step

        ok, step = check(r0, offered_rate)
        decision, chosen, r_chosen = ("ACCEPT", step, r0) if ok else ("FENCE", step, None)
        if not ok:
            for r in range(r0 + 1, len(pb.rooms)):
                up_ok, up = check(r, None)
                if up_ok:
                    decision, chosen, r_chosen = "UPSELL", up, r
                    break
        if commit and decision == "ACCEPT":
            self.ledger[nights, r_chosen] -= rooms
        return {"decision": decision, "room_type": chosen["room_type"], "average_rate": chosen["average_rate"],
                "total_value": round(chosen["stay_value"] * rooms, 2), "hurdle": chosen["hurdle"],
                "committed": bool(commit and decision == "ACCEPT"),
                "nightly_quotes": {names[t]: float(self.nlp["prices"][t, pb.rooms.index(chosen["room_type"]), s])
                                   for t in range(a, a + los)},
                "trace": trace}

    # ------------------------------------------------------------------ export
    def export_deliverables(self) -> list[str]:
        self._require("nlp", "optimize/dynamic-pricing")
        ex = self.exporter
        results = {m: r for m, r in (("qp", self.qp), ("nlp", self.nlp)) if r}
        paths = [
            ex.csv(self.rate_table(self.problem, results), "optimal_daily_rates_90d.csv"),
            ex.csv(self.net.bid_price_table(self.rlp, self.dlp), "network_bid_prices_90d.csv"),
            ex.csv(self.net.los_controls(self.rlp["bid_prices"]), "los_inventory_controls.csv"),
            ex.json(self.summary(), "executive_kpi_summary.json"),
            ex.json(build_flow(self), "e2e_flow.json"),
        ]
        return [str(p) for p in paths]

    def summary(self) -> dict:
        self._require("kpis", "optimize/dynamic-pricing")
        solver = {m: {k: r[k] for k in ("profit", "seconds", "iterations", "converged", "backend", "diagnostics")}
                  for m, r in (("qp", self.qp), ("nlp", self.nlp)) if r}
        network = {"dlp_objective": self.dlp["objective"], "rlp_objective": self.rlp["objective"],
                   "rlp_scenarios": self.rlp["scenarios"], "dlp_backend": self.dlp["backend"],
                   "rlp_backend": self.rlp["backend"]}
        if self.milp:
            network["milp_objective"] = self.milp["objective"]
        return {"horizon_days": self.problem.shape[0], "start_date": str(pd.Timestamp(self.problem.dates[0]).date()),
                "kpis": self.kpis, "network": network, "pricing": solver,
                "models": self.forecaster.leaderboard,
                "elasticity": self.forecaster.elasticity_table.round(3).to_dict("records"),
                "stage_seconds": self.timings, "backends_used": gm.backends_used(), "fallbacks": gm.fallbacks(),
                "note": "Synthetic data. 'true_demand' scores rates against the generator's known demand curve."}

    def run_all(self, progress=None, plots: bool = True) -> dict:
        step = progress or (lambda *_: None)
        step("data")
        self.generate_data()
        step("forecast")
        self.train()
        step("network")
        self.optimize_network()
        step("pricing")
        self.optimize_pricing()
        step("export")
        files = self.export_deliverables()
        if plots:
            from src.visualization.plot_generator import generate_all

            files += self._timed("plots", lambda: generate_all(self))
        return {"summary": self.summary(), "files": files}
