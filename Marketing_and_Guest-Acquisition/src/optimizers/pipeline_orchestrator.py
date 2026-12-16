"""Closed loop between the macro (media) and micro (offer) optimizers, plus solver benchmarks.

Macro -> micro: ad-driven room-nights raise occupancy and take some premium rooms, shrinking upgrade inventory.
Micro -> macro: upgrade shadow prices lower the value of a new booking that would take a scarce premium room.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from src.core import device as dev
from src.core.logger import get_logger
from src.optimizers import gpu_lp_uplift as lp_mod
from src.optimizers import gpu_nlp_mmm as nlp_mod


def closed_loop(ds, mmm, uplift, cfg: dict, budget=None, roas_min=None, promo_budget=None, max_rounds=None) -> dict:
    loop = cfg["loop"]
    share_d, share_s = loop["premium_share"]["deluxe"], loop["premium_share"]["suite"]
    adr, deluxe, suite = ds.grid("net_adr"), ds.grid("deluxe_avail"), ds.grid("suite_avail")
    mu = np.zeros((2,) + adr.shape)
    previous_x, rounds, converged = None, [], False
    for k in range(1, (max_rounds or loop["max_rounds"]) + 1):
        value = adr - share_d * mu[0] - share_s * mu[1]
        problem = nlp_mod.build_problem(ds, mmm, cfg, value=value, budget=budget, roas_min=roas_min)
        media = nlp_mod.solve(problem, cfg)
        cap_d = np.clip(deluxe - share_d * media.y, 0, None)
        cap_s = np.clip(suite - share_s * media.y, 0, None)
        offers_p = lp_mod.build_problem(ds.guests, uplift.p_offer, uplift.tau, cap_d, cap_s, cfg, promo_budget)
        offers = lp_mod.solve(offers_p, cfg)
        change = np.inf if previous_x is None else float(np.abs(media.x - previous_x).sum() / max(media.x.sum(), 1))
        price_change = float(np.abs(offers.mu - mu).max())
        rounds.append({"round": k, "media_revenue": media.revenue, "spend": media.spend,
                       "new_room_nights": float(media.y.sum()), "offer_margin": offers.objective,
                       "mean_upgrade_price": float(offers.mu.mean()), "max_single_cell_price_change": price_change,
                       "spend_change": None if previous_x is None else change})
        previous_x = media.x
        if change < loop["tol"]:
            converged = True
            break
        mu = (1 - loop["damping"]) * mu + loop["damping"] * offers.mu if k > 1 else offers.mu.copy()
    get_logger().info("closed loop finished after %d rounds (converged=%s)", len(rounds), converged)
    return {"media_problem": problem, "media": media, "offer_problem": offers_p, "offers": offers,
            "value": value, "rounds": rounds, "converged": converged}


# ------------------------------------------------------------------ benchmarks
def tile_nlp(p: nlp_mod.NLPProblem, factor: int) -> nlp_mod.NLPProblem:
    """`factor` copies of the portfolio (more properties), with the budget scaled to match."""
    t = lambda a, axis: np.concatenate([a] * factor, axis=axis)
    return replace(p, alpha=t(p.alpha, 1), a_init=t(p.a_init, 1), value=t(p.value, 0), slack=t(p.slack, 0),
                   lower=t(p.lower, 1), upper=t(p.upper, 1), budget=p.budget * factor)


def scale_lp(p: lp_mod.LPProblem, factor: float, seed: int = 0) -> lp_mod.LPProblem:
    """Resample guests to `factor` times as many, scaling rooms and budget with them."""
    rng = np.random.default_rng(seed)
    N, J = p.shape
    M = int(N * factor)
    pick = rng.choice(N, M, replace=M > N)
    jitter = rng.uniform(0.97, 1.03, (M, J))             # avoid exact duplicates
    start = np.searchsorted(p.room_guest, np.arange(N + 1))
    lengths = (start[1:] - start[:-1])[pick]
    guest = np.repeat(np.arange(M), lengths)
    offset = np.arange(guest.size) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    row = p.room_row[start[pick][guest] + offset]
    w = p.w[pick] * jitter
    return replace(p, w=w, cost=p.cost[pick], p_offer=p.p_offer[pick], capacity=np.floor(p.capacity * factor),
                   budget=p.budget * factor, room_guest=guest, room_row=row, keep=np.flatnonzero(w.ravel() > 0))


def _nlp_row(problem, cfg, backend, **options) -> dict:
    s = nlp_mod.solve(problem, cfg, backend, **options)
    return {"problem": "Marketing NLP", "size": problem.n_variables, "backend": s.backend, "seconds": s.seconds,
            "objective": s.revenue, "status": s.status, "max_violation": s.max_violation()}


def _lp_row(problem, cfg, backend) -> dict:
    s = lp_mod.solve(problem, cfg, backend, milp_time_limit=0)
    return {"problem": "Offer LP", "size": int(problem.keep.size), "backend": s.backend, "seconds": s.seconds,
            "objective": s.objective, "lp_objective": s.lp_objective, "status": s.status,
            "max_violation": s.max_violation()}


def benchmark(media_problem, offer_problem, cfg: dict, nlp_factors=(1,), lp_factors=(1,), scipy_max_size=0,
              scipy_time_limit=300.0) -> list[dict]:
    """Same instances on every available backend. SciPy trust-constr is run up to scipy_max_size variables."""
    gpu = dev.cuda_available()
    rows = []
    if gpu:                                      # one throwaway solve so CUDA start-up is not timed
        small = nlp_mod.subset(media_problem, 1, min(14, media_problem.value.shape[1]))
        nlp_mod.solve(small, cfg, "cuda")
    for factor in nlp_factors:
        problem = media_problem if factor == 1 else (
            tile_nlp(media_problem, int(factor)) if factor > 1 else
            nlp_mod.subset(media_problem, 1, max(7, int(media_problem.value.shape[1] * factor * media_problem.value.shape[0]))))
        for backend in (["cuda"] if gpu else []) + ["cpu"]:
            rows.append(_nlp_row(problem, cfg, backend))
        if problem.n_variables <= scipy_max_size:
            rows.append(_nlp_row(problem, cfg, "scipy", time_limit=scipy_time_limit))
    for factor in lp_factors:
        problem = offer_problem if factor == 1 else scale_lp(offer_problem, factor)
        for backend in (["pdhg", "cuopt"] if gpu else []) + ["highs"]:
            if backend == "cuopt" and not dev.cuopt_available():
                continue
            rows.append(_lp_row(problem, cfg, backend))
    return rows


def speedup(rows: list[dict], media_size: int, offer_size: int) -> dict:
    """CPU reference time over GPU time on the current instance (torch CPU for the NLP, HiGHS for the LP)."""
    def seconds(problem, size, key):
        for r in rows:
            if r["problem"] == problem and r["size"] == size and key in r["backend"]:
                return r["seconds"]
        return None

    nlp_gpu, nlp_cpu = seconds("Marketing NLP", media_size, "torch-cuda"), seconds("Marketing NLP", media_size, "torch-cpu")
    lp_gpu, lp_cpu = seconds("Offer LP", offer_size, "torch-cuda"), seconds("Offer LP", offer_size, "highs")
    ratio = lambda c, g: None if not (c and g) else c / g
    return {"nlp": ratio(nlp_cpu, nlp_gpu), "lp": ratio(lp_cpu, lp_gpu),
            "overall": None if not (nlp_gpu and lp_gpu) else (nlp_cpu + lp_cpu) / (nlp_gpu + lp_gpu)}


def deliverables(ds, mmm, result: dict, cfg: dict, folder) -> dict[str, str]:
    """CSV bid sheet, CRM offer payload and shadow-price table."""
    problem, media, offers_p, offers = (result[k] for k in ("media_problem", "media", "offer_problem", "offers"))
    paths = {}
    bids = nlp_mod.bid_plan(problem, media, ds, mmm, cfg)
    paths["bid_sheet"] = str(folder / "meta_search_bid_sheet.csv")
    bids.to_csv(paths["bid_sheet"], index=False)

    paths["crm_offers"] = str(folder / "crm_offer_assignments.csv")
    crm_payload(ds, offers_p, offers, cfg).to_csv(paths["crm_offers"], index=False)

    P, T = media.y.shape
    tier, prop, night = (a.ravel() for a in np.meshgrid(range(2), range(P), range(T), indexing="ij"))
    paths["shadow_prices"] = str(folder / "shadow_prices.csv")
    pd.DataFrame({
        "property": np.array(ds.meta["properties"])[prop], "stay_day": night,
        "room_tier": np.array(lp_mod.ROOM_TIERS)[tier], "upgrade_capacity": offers_p.capacity.ravel(),
        "upgrade_shadow_price": offers.mu.ravel().round(3),
        "occupancy_shadow_price": np.tile(media.lambda_occ.ravel(), 2).round(3)}).to_csv(paths["shadow_prices"], index=False)
    return paths


def crm_payload(ds, problem, sol, cfg: dict) -> pd.DataFrame:
    on = np.flatnonzero(sol.assignment >= 0)
    j = sol.assignment[on]
    g = ds.guests.iloc[on]
    offers = cfg["offers"]
    return pd.DataFrame({
        "guest_id": g["guest_id"].to_numpy(), "property": np.array(ds.meta["properties"])[g["property_id"]],
        "arrival_day": g["arrival_day"].to_numpy(), "nights": g["los"].to_numpy().astype(int),
        "offer_code": np.array([o["key"] for o in offers])[j], "offer_name": np.array([o["name"] for o in offers])[j],
        "upgrade_to": np.where(np.array([o["uses_room"] for o in offers])[j],
                               np.array(lp_mod.ROOM_TIERS)[g["room_type"]], ""),
        "acceptance_probability": problem.p_offer[on, j].round(4),
        "expected_cost": problem.cost[on, j].round(2), "expected_net_margin": problem.w[on, j].round(2)})
