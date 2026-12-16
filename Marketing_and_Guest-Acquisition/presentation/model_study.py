"""Measure every model, solver, policy and scenario comparison used in the deck and README.

Writes presentation/model_study.json. Each decision is scored on the synthetic ground truth,
so models can be compared on what their decisions would really earn in that world.
Run from the project root:  python presentation/model_study.py   (about 5 minutes on the GPU)
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
from dataclasses import replace
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ["HMO_OUTPUT_DIR"] = tempfile.mkdtemp()      # leave outputs/ untouched

import numpy as np                                                    # noqa: E402
import xgboost as xgb                                                 # noqa: E402

from src.api.service import Service, jsonable                         # noqa: E402
from src.core import device as dev                                    # noqa: E402
from src.core.schemas import ClosedLoopRequest, DataRequest, LPRequest, NLPRequest, TrainRequest  # noqa: E402
from src.data.synthetic_generator import FEATURES, adstock, hill      # noqa: E402
from src.ml import mmm_saturation as mmm_mod                          # noqa: E402
from src.ml import uplift_cate as uplift_mod                          # noqa: E402
from src.optimizers import gpu_lp_uplift as lp_mod                    # noqa: E402
from src.optimizers import gpu_nlp_mmm as nlp_mod                     # noqa: E402
from src.optimizers import pipeline_orchestrator as orch              # noqa: E402

service = Service()
service.generate(DataRequest())
service.train(TrainRequest())
ds, cfg, mmm, uplift = service.ds, service.cfg, service.mmm, service.uplift
channels = cfg["channels"]
C, P = len(channels), ds.meta["n_properties"]


# ------------------------------------------------------------------ ground truth
def true_fit() -> mmm_mod.MMMFit:
    lam, gam, kap = (np.array([c[k] for c in channels], float) for k in ("adstock", "gamma", "kappa"))
    alpha = ds.cube("true_alpha")[:, :, 0]
    spend = ds.cube("spend")
    a_init = np.stack([adstock(spend[i], lam[i], channels[i]["daily_spend"] / (1 - lam[i]))[:, -1] for i in range(C)])
    return mmm_mod.MMMFit(lam, gam, kap, alpha, a_init, mmm.base_spend, np.ones(C), 0.0, "truth", [])


truth = true_fit()
true_problem = nlp_mod.build_problem(ds, truth, cfg)
adr = ds.grid("net_adr")
history = np.broadcast_to(mmm.base_spend[:, :, None], true_problem.shape)


def response(problem, spend):
    return np.stack([problem.alpha[i] * hill(np.maximum(adstock(spend[i], problem.lam[i], problem.a_init[i]), 1e-9),
                                             problem.gamma[i], problem.kappa[i]) for i in range(C)])


def true_media(spend) -> dict:
    served = np.minimum(response(true_problem, spend).sum(0), true_problem.slack)
    revenue, cost = float((adr * served).sum()), float(spend.sum())
    net = revenue - float((served * ds.grid("marginal_cost")).sum()) - cost
    return {"spend": cost, "true_revenue": revenue, "true_roas": revenue / cost, "true_net": net,
            "true_room_nights": float(served.sum())}


# ------------------------------------------------------------------ media response models
variants = {"Adstock + Hill (used)": {}, "Hill, no carry-over": {"fixed_adstock": 0.0},
            "Adstock + simple saturation (γ = 1)": {"fixed_gamma": 1.0}}
fits = {}
for name, extra in variants.items():
    local = copy.deepcopy(cfg)
    local["mmm"].update(extra)
    fits[name] = mmm if not extra else mmm_mod.fit(ds, local)

true_at_history = response(true_problem, history).sum(0)
media_rows = []
for name, fit in {**fits, "True curves (upper bound)": truth}.items():
    problem = nlp_mod.build_problem(ds, fit, cfg)
    sol = nlp_mod.solve(problem, cfg)
    predicted = response(problem, history).sum(0)
    media_rows.append({"model": name, "history_r2": float(fit.r2.mean()),
                       "response_error": float(np.abs(predicted - true_at_history).sum() / true_at_history.sum()),
                       "predicted_revenue": sol.revenue, "status": sol.status, "seconds": sol.seconds,
                       **true_media(sol.x)})
    print(media_rows[-1], flush=True)
budget = cfg["nlp"]["budget"]
for name, plan in (("Historical mix at the same budget (no model)", history * (budget / history.sum())),
                   ("Even split (no model)", np.full(history.shape, budget / history.size))):
    media_rows.append({"model": name, **true_media(plan)})

# ------------------------------------------------------------------ uplift models
camp = ds.campaign
X, arm, y = camp[FEATURES].to_numpy(np.float32), camp["arm"].to_numpy(), camp["outcome"].to_numpy(np.float32)
hold = np.random.default_rng(cfg["seed"]).random(len(camp)) < 0.2
X_new = ds.guests[FEATURES].to_numpy(np.float32)
J = len(cfg["offers"])
u = cfg["uplift"]
params = dict(device=dev.torch_device(), tree_method="hist", max_depth=u["max_depth"], eta=u["learning_rate"],
              min_child_weight=u["min_child_weight"], reg_lambda=u["reg_lambda"], seed=cfg["seed"],
              objective="binary:logistic")


def with_arm(matrix, k):
    onehot = np.zeros((len(matrix), J), np.float32)
    if np.ndim(k):
        onehot[np.arange(len(matrix))[k > 0], k[k > 0] - 1] = 1
    elif k:
        onehot[:, k - 1] = 1
    return np.column_stack([matrix, onehot])


s_model = xgb.train(params, xgb.DMatrix(with_arm(X[~hold], arm[~hold]), y[~hold]), u["n_estimators"])
plain = lambda m, data: m.predict(xgb.DMatrix(data, feature_names=FEATURES))
s_predict = lambda data, k: s_model.predict(xgb.DMatrix(with_arm(data, k)))


def x_tau(data, offer, j):
    treated, control = (arm == j) & ~hold, (arm == 0) & ~hold
    e = treated.sum() / (treated.sum() + control.sum())
    key = offer["key"]
    return e * plain(uplift.models[f"tau0_{key}"], data) + (1 - e) * plain(uplift.models[f"tau1_{key}"], data)


learners = {
    "X-learner (used)": x_tau,
    "T-learner": lambda data, offer, j: plain(uplift.models[f"mu_{offer['key']}"], data) - plain(uplift.models["mu0"], data),
    "S-learner": lambda data, offer, j: s_predict(data, j) - s_predict(data, 0),
}
true_tau = ds.guests[[f"true_tau_{o['key']}" for o in cfg["offers"]]].to_numpy()
taus = {name: np.column_stack([fn(X_new, o, j) for j, o in enumerate(cfg["offers"], 1)]).astype(float)
        for name, fn in learners.items()}
taus["True uplift (upper bound)"] = true_tau
caps = (ds.grid("deluxe_avail"), ds.grid("suite_avail"))


def offer_decision(tau):
    p_offer = np.clip(uplift.p0[:, None] + tau, 0, 1)
    problem = lp_mod.build_problem(ds.guests, p_offer, tau, *caps, cfg, None)
    sol = lp_mod.solve(problem, cfg)
    return problem, sol, lp_mod.audit(problem, sol, ds.guests, cfg, uplift.p0, cfg["seed"])


uplift_rows = []
for name, tau in taus.items():
    problem, sol, audit = offer_decision(tau)
    row = {"model": name, "pehe": float(np.sqrt(np.mean((tau - true_tau) ** 2))),
           "correlation": float(np.mean([np.corrcoef(tau[:, k], true_tau[:, k])[0, 1] for k in range(J)])),
           "model_margin": sol.objective, **{k: audit["optimised"][k] for k in (
               "true_incremental_margin", "offers", "sure_things_targeted", "subsidy_on_sure_things")}}
    qinis = []
    for j, offer in enumerate(cfg["offers"], 1):
        rows = hold & np.isin(arm, [0, j])
        score = (camp[f"true_tau_{offer['key']}"].to_numpy()[rows] if name.startswith("True")
                 else learners[name](X[rows], offer, j))
        qinis.append(uplift_mod.qini(score, (arm[rows] == j).astype(float), y[rows]))
    row["qini"] = float(np.mean(qinis))
    uplift_rows.append(row)
    print(row, flush=True)
    if name == "X-learner (used)":
        naive = audit["naive_propensity"]
uplift_rows.append({"model": "Propensity targeting (no uplift model)",
                    **{k: naive[k] for k in ("true_incremental_margin", "offers", "sure_things_targeted",
                                             "subsidy_on_sure_things")}})


# ------------------------------------------------------------------ whole flow: media model x uplift model
def score_loop(result):
    media = true_media(result["media"].x)
    audit = lp_mod.audit(result["offer_problem"], result["offers"], ds.guests, cfg, uplift.p0, cfg["seed"])
    offer = audit["optimised"]["true_incremental_margin"]
    return {**media, "offer_true_margin": offer, "total_true_value": media["true_net"] + offer}


combos = []
for media_name, fit in fits.items():
    for uplift_name in ("X-learner (used)", "T-learner", "S-learner"):
        tau = taus[uplift_name]
        u_model = replace(uplift, tau=tau)
        result = orch.closed_loop(ds, fit, u_model, cfg)
        combos.append({"media_model": media_name, "uplift_model": uplift_name, "rounds": len(result["rounds"]),
                       "converged": result["converged"], **score_loop(result)})
        print(combos[-1], flush=True)

def excess_upgrades(media_sol, offer_problem, offer_sol) -> float:
    """Expected upgrade room-nights promised beyond the rooms left once ad-driven bookings take theirs."""
    share = cfg["loop"]["premium_share"]
    left = np.stack([np.clip(caps[0] - share["deluxe"] * media_sol.y, 0, None),
                     np.clip(caps[1] - share["suite"] * media_sol.y, 0, None)])
    load = lp_mod.evaluate(offer_problem, offer_sol.assignment)[2]
    return float(np.clip(load - np.floor(left), 0, None).sum())


loop_on = orch.closed_loop(ds, mmm, uplift, cfg)
loop_off = orch.closed_loop(ds, mmm, uplift, cfg, max_rounds=1)
# one round still shrinks upgrade rooms; the fully separate policy also ignores that
alone_media = nlp_mod.solve(nlp_mod.build_problem(ds, mmm, cfg), cfg)
alone_problem, alone_sol, alone_audit = offer_decision(uplift.tau)
alone = true_media(alone_media.x)
alone |= {"offer_true_margin": alone_audit["optimised"]["true_incremental_margin"]}
alone["total_true_value"] = alone["true_net"] + alone["offer_true_margin"]
alone["excess_upgrades"] = excess_upgrades(alone_media, alone_problem, alone_sol)
loop_rows = [{"policy": "Separate solves (no feedback)", **alone},
             *({"policy": label, **score_loop(r),
                "excess_upgrades": excess_upgrades(r["media"], r["offer_problem"], r["offers"])}
               for label, r in (("One pass: media then offers", loop_off), ("Closed loop (used)", loop_on)))]

# ------------------------------------------------------------------ closed loop, frontier, solvers
closed = service.closed_loop(ClosedLoopRequest())
frontier = []
for b in (200e3, 350e3, 500e3, 650e3, 900e3, 1200e3, 1600e3):
    s = nlp_mod.solve(nlp_mod.build_problem(ds, mmm, cfg, budget=b), cfg)
    frontier.append({"budget": b, "revenue": s.revenue, "roas": s.roas, "lambda_budget": s.lambda_budget,
                     "status": s.status, "true_revenue": true_media(s.x)["true_revenue"]})
print("scaling benchmark (several minutes)", flush=True)
bench = orch.benchmark(nlp_mod.build_problem(ds, mmm, cfg), service._offer_problem(None), cfg,
                       nlp_factors=(0.04, 0.2, 1, 4, 16, 64), lp_factors=(0.2, 1, 4),
                       scipy_max_size=2500, scipy_time_limit=600)


# ------------------------------------------------------------------ scenarios (the same calls the UI makes)
def media_case(**kw):
    r = service.marketing_nlp(NLPRequest(**kw))
    return {**kw, "status": r["status"], "spend": r["spend"], "revenue": r["revenue"], "roas": r["roas"],
            "lambda_budget": r["shadow_prices"]["budget"]}


def offer_case(**kw):
    r = service.offers_lp(LPRequest(**kw))
    counts = {o["offer"]: o["guests"] for o in r["offers"]}
    return {**kw, "margin_lift": r["margin_lift"], "subsidy": r["expected_cost"],
            "true_margin": r["audit"]["optimised"]["true_incremental_margin"],
            "lambda_budget": r["shadow_prices"]["budget"], "offers": counts}


scenarios = {
    "budget": [media_case(budget=b, roas_min=3.5) for b in (300000, 650000, 1200000)],
    "roas": [media_case(budget=1200000, roas_min=r) for r in (3.5, 6.0)],
    "promo": [offer_case(promo_budget=b) for b in (50000, 200000, 400000)],
    "suite": [offer_case(promo_budget=200000, suite_cap_scale=s) for s in (0.0, 1.0, 3.0)],
}

out = {"generated": date.today().isoformat(), "hardware": dev.hardware_report(), "scale": closed["scale"],
       "training": closed["training"], "kpis": closed["kpis"], "rounds": closed["rounds"],
       "converged": closed["converged"],
       "solve": {"nlp": {k: closed["media"][k] for k in ("backend", "iterations", "solve_seconds", "kkt_residual",
                                                         "violation", "n_variables", "status")},
                 "lp": {k: closed["offers"][k] for k in ("backend", "iterations", "solve_seconds",
                                                         "rounding_seconds", "integrality_gap", "violation",
                                                         "n_variables", "n_positive_margin", "status", "lp_bound",
                                                         "margin_lift")}},
       "audit": closed["offers"]["audit"], "media_models": media_rows, "uplift_models": uplift_rows,
       "combinations": combos, "loop_policies": loop_rows, "frontier": frontier, "benchmark": bench,
       "scenarios": scenarios, "fallbacks": dev.hardware_report().get("fallbacks")}
(HERE / "model_study.json").write_text(json.dumps(jsonable(out), indent=2), encoding="utf-8")
print("wrote", HERE / "model_study.json")
