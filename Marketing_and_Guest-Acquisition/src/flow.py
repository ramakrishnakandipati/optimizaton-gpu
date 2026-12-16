"""End-to-end walkthrough: the same worked examples followed through every stage of both flows.

The result is display-ready (strings only) and is shared by the Streamlit tab,
outputs/deliverables/e2e_flow.json and the README, so all three show the same numbers.
"""
from __future__ import annotations

import numpy as np

from src.data.synthetic_generator import TIERS, adstock, hill
from src.optimizers import gpu_lp_uplift as lp_mod
from src.optimizers import gpu_nlp_mmm as nlp_mod

STEP = 100.0   # extra dollars used to show what the next spend on a channel is worth


def _usd(v, digits=0) -> str:
    return f"{'-' if v < 0 else ''}${abs(float(v)):,.{digits}f}"


def _short(v) -> str:
    """Millions or thousands, so two amounts fit in one metric tile."""
    body = f"${abs(v) / 1e6:.2f}M" if abs(v) >= 1e6 else f"${abs(v) / 1e3:,.0f}k"
    return f"-{body}" if v < 0 else body


def _stage(key, title, what, metrics, examples) -> dict:
    return {"key": key, "title": title, "what": what,
            "metrics": [{"label": k, "value": str(v)} for k, v in metrics],
            "examples": [{"name": n, "values": {k: str(v) for k, v in vals.items()}} for n, vals in examples]}


def _response(problem, spend: np.ndarray) -> np.ndarray:
    """Model room-nights per (channel, property, night) for any spend plan."""
    return np.stack([problem.alpha[c] * hill(np.maximum(adstock(spend[c], problem.lam[c], problem.a_init[c]), 1e-9),
                                              problem.gamma[c], problem.kappa[c])
                     for c in range(len(problem.lam))])


def pick_nights(ds) -> list[dict]:
    """A sold-out night and the emptiest night, chosen from the data."""
    occ = ds.grid("base_occ")
    out = []
    for label, flat in (("A: sold-out night", int(occ.argmax())), ("B: quiet night", int(occ.argmin()))):
        p, t = np.unravel_index(flat, occ.shape)
        out.append({"name": label, "p": int(p), "t": int(t), "property": ds.meta["properties"][p]})
    return out


def pick_guests(ds, offers_p, offers, cfg) -> list[dict]:
    """A typical upgrade winner, a typical winner of another offer and a typical untouched Sure Thing."""
    segment = ds.guests["true_segment"].to_numpy()
    propensity = ds.guests["propensity"].to_numpy()
    a = offers.assignment
    room = [j for j, o in enumerate(cfg["offers"]) if o["uses_room"]]
    chosen_value = np.where(a >= 0, offers_p.w[np.arange(a.size), np.maximum(a, 0)], 0.0)
    wanted = [("upgrade winner", np.isin(a, room) & (segment == "Persuadable"), chosen_value),
              ("other-offer winner", (a >= 0) & ~np.isin(a, room) & (segment == "Persuadable"), chosen_value),
              ("Sure Thing, no offer", (a < 0) & (segment == "Sure Thing"), propensity)]
    picked = []
    for label, mask, key in wanted:
        idx = np.flatnonzero(mask)
        if idx.size == 0:                     # small datasets may have no such guest
            idx = np.setdiff1d(np.arange(a.size), [g["i"] for g in picked])
            label = "typical guest"
        i = int(idx[np.argsort(key[idx], kind="stable")[idx.size // 2]])
        picked.append({"i": i, "name": f"{'CDE'[len(picked)]}: {label}"})
    return picked


# ------------------------------------------------------------------ media flow
def _media_flow(ds, mmm, cfg, result, media, nights) -> dict:
    problem, sol = result["media_problem"], result["media"]
    channels, occ, adr = ds.meta["channels"], ds.grid("base_occ"), ds.grid("net_adr")
    C, P, T = problem.shape
    hist = np.broadcast_to(mmm.base_spend[:, :, None], (C, P, T))
    r_hist = _response(problem, hist)
    plan = nlp_mod.bid_plan(problem, sol, ds, mmm, cfg)

    def per_night(build):
        return [(n["name"], build(n["p"], n["t"])) for n in nights]

    stages = [_stage(
        "media_data", "1 · Data", "Each example is one property on one future stay night.",
        [("Media history rows", f"{len(ds.media):,}"), ("Property-nights to plan", f"{P * T:,}"),
         ("Sold-out property-nights", f"{int((occ >= 0.99).sum())}"), ("Mean base occupancy", f"{occ.mean():.0%}")],
        per_night(lambda p, t: {
            "Property": ds.meta["properties"][p], "Stay night": t, "Base occupancy": f"{occ[p, t]:.0%}",
            "Empty rooms": f"{problem.slack[p, t]:.0f}", "Net rate": _usd(adr[p, t]),
            "Demand index": f"{ds.grid('demand_index')[p, t]:.2f}",
            "Historical daily spend (all channels)": _usd(hist[:, p, t].sum())}))]

    def curve(p, t):
        a = [adstock(hist[c], problem.lam[c], problem.a_init[c])[p, t] for c in range(C)]
        values = {"Room-nights from historical spend": f"{r_hist[:, p, t].sum():.1f}"}
        for c, name in enumerate(channels):
            gain = problem.alpha[c, p, t] * (hill(a[c] + STEP, problem.gamma[c], problem.kappa[c])
                                             - hill(a[c], problem.gamma[c], problem.kappa[c]))
            values[f"Extra room-nights from +{_usd(STEP)} on {name}"] = f"{gain:.2f}"
        return values

    params = mmm.parameters(channels, cfg["channels"])
    worst = max(params, key=lambda r: abs(r["kappa"] / r["true_kappa"] - 1))
    stages.append(_stage(
        "media_curves", "2 · Saturation curves", "Adstock + Hill fit per channel turns spend into room-nights.",
        [("Mean fit R²", f"{mmm.r2.mean():.2f}"), ("Lowest channel R²", f"{mmm.r2.min():.2f}"),
         (f"Largest half-saturation error ({worst['channel']})", f"{worst['kappa'] / worst['true_kappa'] - 1:+.0%}"),
         ("Fitted on", mmm.device)],
        per_night(curve)))

    def optimise(p, t):
        values = {f"{name} spend: historical → optimal": f"{_usd(hist[c, p, t])} → {_usd(sol.x[c, p, t])}"
                  for c, name in enumerate(channels)}
        served = float(sol.y[p, t])
        return values | {
            "Total spend: historical → optimal": f"{_usd(hist[:, p, t].sum())} → {_usd(sol.x[:, p, t].sum())}",
            "Room-nights served": f"{served:.1f} of {problem.slack[p, t]:.0f} empty rooms",
            "Occupancy after": f"{occ[p, t] + served / ds.grid('rooms')[p, t]:.0%}",
            "Incremental revenue": _usd(problem.value[p, t] * served),
            "Value of one more empty room": _usd(sol.lambda_occ[p, t])}

    stages.append(_stage(
        "media_optimise", "3 · Spend optimisation (NLP)",
        "Maximises booking value subject to budget, minimum ROAS, empty rooms and pacing limits.",
        [("Total spend", _usd(media["spend"])), ("Incremental revenue", _usd(media["revenue"])),
         ("ROAS", f"{media['roas']:.2f}×"), ("Iterations", f"{media['iterations']:,}"),
         ("KKT residual", f"{media['kkt_residual']:.1e}"),
         ("Largest violation", f"{max(media['violation'].values()):.1e}")],
        per_night(optimise)))

    def bids(p, t):
        cell = plan[(plan["property"] == ds.meta["properties"][p]) & (plan["stay_day"] == t)].set_index("channel")
        values = {}
        for name in channels:
            row = cell.loc[name]
            values[f"{name}: bid multiplier / max CPC"] = (
                f"{row['bid_multiplier']:.2f}× / {_usd(row['max_cpc'], 2)}" + (" (floor)" if row["at_floor"] else ""))
        values["Expected clicks"] = f"{cell['expected_clicks'].sum():,.0f}"
        return values

    stages.append(_stage(
        "media_bids", "4 · Bid sheet", "Optimal spend becomes a bid multiplier and maximum CPC per channel.",
        [("Bid rows", f"{len(plan):,}"), ("Cells at pacing floor", f"{plan['at_floor'].mean():.0%}"),
         ("Median bid multiplier", f"{plan['bid_multiplier'].median():.2f}×")],
        per_night(bids)))
    return {"key": "media", "title": "Flow 1 · Media spend (property-night)", "stages": stages}


# ------------------------------------------------------------------ offer flow
def _offer_flow(ds, uplift, cfg, result, payload, guests) -> dict:
    offers_p, sol = result["offer_problem"], result["offers"]
    offers = cfg["offers"]
    g = ds.guests
    mu = sol.mu.ravel()
    audit = payload["audit"]

    def per_guest(build):
        return [(x["name"], build(x["i"])) for x in guests]

    def nights_price(i, j):
        """Upgrade shadow price charged to guest i for offer j, over the nights of the stay."""
        if not offers[j]["uses_room"]:
            return 0.0
        return float(offers_p.p_offer[i, j] * mu[offers_p.room_row[offers_p.room_guest == i]].sum())

    stages = [_stage(
        "offer_data", "1 · Data", "Each example is one upcoming reservation.",
        [("Guests to decide", f"{len(g):,}"), ("Randomized campaign rows", f"{len(ds.campaign):,}"),
         ("Upgrade room-nights held", f"{offers_p.capacity.sum():,.0f}"), ("Promo budget", _usd(offers_p.budget))],
        per_guest(lambda i: {
            "Guest id": int(g["guest_id"].iat[i]), "Property": ds.meta["properties"][int(g["property_id"].iat[i])],
            "Arrival night / nights": f"{int(g['arrival_day'].iat[i])} / {int(g['los'].iat[i])}",
            "Loyalty tier": TIERS[int(g["loyalty_tier"].iat[i])],
            "Booked room": "Deluxe" if int(g["room_type"].iat[i]) else "Standard",
            "Spa affinity / price sensitivity":
                f"{g['spa_affinity'].iat[i]:.2f} / {g['price_sensitivity'].iat[i]:.2f}",
            "Margin at stake": _usd(g["margin_at_stake"].iat[i]),
            "True segment (hidden from models)": g["true_segment"].iat[i]}))]

    def predict(i):
        values = {"Acceptance with no offer": f"{uplift.p0[i]:.0%}"}
        for j, o in enumerate(offers):
            values[f"Uplift, {o['name']}: predicted (true)"] = (
                f"{uplift.tau[i, j]:+.1%} ({g['true_tau_' + o['key']].iat[i]:+.1%})")
        return values

    stages.append(_stage(
        "offer_uplift", "2 · Uplift model", "An X-learner predicts how much each offer changes acceptance.",
        [(f"{m['offer']}: correlation with truth", f"{m['corr_with_truth']:.2f}") for m in uplift.metrics]
        + [("Mean error (PEHE)", f"{np.mean([m['pehe'] for m in uplift.metrics]):.3f}"), ("Fitted on", uplift.device)],
        per_guest(predict)))

    def value(i):
        values = {}
        for j, o in enumerate(offers):
            net = offers_p.w[i, j]
            adjusted = net - nights_price(i, j) - sol.lambda_budget * offers_p.cost[i, j]
            values[f"{o['name']}: net value → after shadow prices"] = f"{_usd(net, 2)} → {_usd(adjusted, 2)}"
        return values

    stages.append(_stage(
        "offer_value", "3 · Offer value",
        "Net value = uplift × margin at stake − expected subsidy. Shadow prices then charge each offer for "
        "the scarce upgrade rooms and budget it uses.",
        [("Guest × offer variables", f"{offers_p.w.size:,}"), ("With positive value", f"{offers_p.keep.size:,}"),
         ("Budget shadow price", f"{sol.lambda_budget:.2f}"),
         ("Mean upgrade shadow price", _usd(mu.mean(), 2))],
        per_guest(value)))

    def decide(i):
        j = int(sol.assignment[i])
        if j < 0:
            return {"Decision": "No Offer", "Acceptance probability": f"{uplift.p0[i]:.0%}",
                    "Expected subsidy": _usd(0, 2), "Expected net margin": _usd(0, 2), "CRM payload": "not sent"}
        return {"Decision": offers[j]["name"], "Acceptance probability": f"{offers_p.p_offer[i, j]:.0%}",
                "Expected subsidy": _usd(offers_p.cost[i, j], 2), "Expected net margin": _usd(offers_p.w[i, j], 2),
                "CRM payload": "row sent"}

    stages.append(_stage(
        "offer_allocate", "4 · Allocation (LP + rounding)",
        "At most one offer per guest, within upgrade rooms and the promo budget.",
        [(o["offer"], f"{o['guests']:,}") for o in payload["offers"]]
        + [("Expected margin lift", _usd(payload["margin_lift"])), ("Expected subsidy", _usd(payload["expected_cost"])),
           ("Gap to LP bound", f"{payload['integrality_gap']:.2%}"), ("Iterations", f"{payload['iterations']:,}"),
           ("Largest violation", f"{max(payload['violation'].values()):.1e}")],
        per_guest(decide)))

    def truth(i):
        j = int(sol.assignment[i])
        naive = int(np.argmax(offers_p.p_offer[i]))
        def true_margin(k):
            tau = g["true_tau_" + offers[k]["key"]].iat[i]
            accept = np.clip(g["true_p0"].iat[i] + tau, 0, 1)
            face = offers_p.cost[i, k] / max(offers_p.p_offer[i, k], 1e-12)
            return float(tau * g["margin_at_stake"].iat[i] - accept * face)
        return {"True margin of the decision": _usd(0 if j < 0 else true_margin(j), 2),
                "Naive rule would pick (most likely accepted)": offers[naive]["name"],
                "True margin of that offer, if sent": _usd(true_margin(naive), 2)}

    best, base = audit["optimised"], audit["naive_propensity"]
    stages.append(_stage(
        "offer_truth", "5 · Scored on ground truth",
        "The synthetic truth grades the decision against targeting the most likely bookers.",
        [("Sure Things targeted: optimised / naive",
          f"{best['sure_things_targeted']:,} / {base['sure_things_targeted']:,}"),
         ("Subsidy on Sure Things: optimised / naive",
          f"{_usd(best['subsidy_on_sure_things'])} / {_usd(base['subsidy_on_sure_things'])}"),
         ("True incremental margin: optimised / naive",
          f"{_usd(best['true_incremental_margin'])} / {_usd(base['true_incremental_margin'])}"),
         ("Upgrade overbooking probability", f"{audit['upgrade_overbooking_probability']:.0%}")],
        per_guest(truth)))
    return {"key": "offers", "title": "Flow 2 · Pre-arrival offer (guest)", "stages": stages}


# ------------------------------------------------------------------ closed loop and totals
def _overall_flow(ds, mmm, cfg, result, media, payload, kpis, nights, guests) -> dict:
    problem, sol, offers_p, offers = (result[k] for k in ("media_problem", "media", "offer_problem", "offers"))
    adr = ds.grid("net_adr")
    C, P, T = problem.shape
    hist = np.broadcast_to(mmm.base_spend[:, :, None], (C, P, T))
    hist_served = np.minimum(_response(problem, hist).sum(0), problem.slack)
    hist_revenue, hist_spend = float((problem.value * hist_served).sum()), float(hist.sum())
    # the historical channel mix spending what the optimised plan spends, for a like-for-like comparison
    same = hist * (media["spend"] / hist_spend)
    same_served = np.minimum(_response(problem, same).sum(0), problem.slack)
    same_revenue = float((problem.value * same_served).sum())
    avail = [ds.grid("deluxe_avail"), ds.grid("suite_avail")]
    rounds = result["rounds"]

    def link(p, t):
        values = {"Net rate → value of a new booking": f"{_usd(adr[p, t], 2)} → {_usd(problem.value[p, t], 2)}"}
        for k, tier in enumerate(lp_mod.ROOM_TIERS):
            values[f"{tier} upgrade rooms: before → after ad bookings"] = (
                f"{avail[k][p, t]:.0f} → {offers_p.capacity[k, p, t]:.1f}")
            values[f"{tier} upgrade shadow price"] = _usd(offers.mu[k, p, t], 2)
        return values

    loop_stage = _stage(
        "loop", "Closed loop",
        "Ad-driven bookings remove upgrade rooms; upgrade shadow prices lower the value of a new booking.",
        [("Rounds", f"{len(rounds)}"), ("Converged", "yes" if result["converged"] else "no"),
         ("Spend change in last round", "n/a" if rounds[-1]["spend_change"] is None
          else f"{rounds[-1]['spend_change']:.2%}"),
         ("New room-nights", f"{rounds[-1]['new_room_nights']:,.0f}")],
        [(n["name"], link(n["p"], n["t"])) for n in nights])

    def night_result(p, t):
        return {"Spend: historical → optimised": f"{_usd(hist[:, p, t].sum())} → {_usd(sol.x[:, p, t].sum())}",
                "Revenue: historical mix at the optimised budget": _usd(problem.value[p, t] * same_served[p, t]),
                "Revenue: historical → optimised":
                    f"{_usd(problem.value[p, t] * hist_served[p, t])} → {_usd(problem.value[p, t] * sol.y[p, t])}"}

    def guest_result(i):
        j = int(offers.assignment[i])
        return {"Offer": "No Offer" if j < 0 else cfg["offers"][j]["name"],
                "Expected net margin": _usd(0 if j < 0 else offers_p.w[i, j], 2)}

    audit = payload["audit"]
    totals = _stage(
        "overall", "Overall results",
        "Whole horizon, model estimates on synthetic data. The historical plan is scored on the same fitted curves. "
        "It spends more than the optimised plan, so compare revenue at equal spend too.",
        [("Media spend: historical → optimised", f"{_short(hist_spend)} → {_short(media['spend'])}"),
         ("Revenue: historical plan → optimised", f"{_short(hist_revenue)} → {_short(media['revenue'])}"),
         ("Revenue at equal spend: historical mix → optimised",
          f"{_short(same_revenue)} → {_short(media['revenue'])}"),
         ("ROAS: historical → optimised", f"{hist_revenue / hist_spend:.2f}× → {media['roas']:.2f}×"),
         ("Net contribution after marginal cost and spend", _usd(kpis["incremental_net_contribution"])),
         ("Offer margin lift (model)", _usd(kpis["offer_margin_lift"])),
         ("Offer margin (ground truth): optimised / naive",
          f"{_short(audit['optimised']['true_incremental_margin'])} / "
          f"{_short(audit['naive_propensity']['true_incremental_margin'])}"),
         ("Largest constraint violation",
          f"{max(*media['violation'].values(), *payload['violation'].values()):.1e}"),
         ("Solve time: NLP / offer LP", f"{media['solve_seconds']:.2f} s / {payload['solve_seconds']:.2f} s"),
         ("GPU speedup at this size: NLP / LP",
          " / ".join("n/a" if v is None else f"{v:.2f}×" for v in (kpis["gpu_speedup_nlp"], kpis["gpu_speedup_lp"])))],
        [(n["name"], night_result(n["p"], n["t"])) for n in nights]
        + [(x["name"], guest_result(x["i"])) for x in guests])
    return {"key": "overall", "title": "Flow 3 · Closed loop and overall results", "stages": [loop_stage, totals]}


def build_flow(ds, mmm, uplift, cfg: dict, result: dict, media: dict, offers: dict, kpis: dict) -> dict:
    """`result` is the closed-loop output; `media` and `offers` are the API payloads built from it."""
    nights = pick_nights(ds)
    guests = pick_guests(ds, result["offer_problem"], result["offers"], cfg)
    return {"flows": [_media_flow(ds, mmm, cfg, result, media, nights),
                      _offer_flow(ds, uplift, cfg, result, offers, guests),
                      _overall_flow(ds, mmm, cfg, result, media, offers, kpis, nights, guests)]}
