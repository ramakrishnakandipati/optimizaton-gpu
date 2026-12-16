"""End-to-end walkthrough: the same worked examples followed through every pipeline stage.

The result is display-ready (strings only) and is shared by the Streamlit tab, the API,
outputs/deliverables/e2e_flow.json and the README, so all four show the same numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _money(x) -> str:
    return f"{float(x):,.2f}"


def _int(x) -> str:
    return f"{int(round(float(x))):,}"


def _stage(key, title, what, metrics, examples) -> dict:
    return {"key": key, "title": title, "what": what,
            "metrics": [{"label": k, "value": str(v)} for k, v in metrics],
            "examples": [{"name": n, "values": {k: str(v) for k, v in vals.items()}} for n, vals in examples]}


def pick_examples(p) -> list[dict]:
    """Two stay nights chosen from the results: the least and the most compressed (by bid price)."""
    pb, bid = p.problem, p.rlp["bid_prices"]
    horizon = pb.shape[0]
    first, last = min(14, horizon // 3), horizon - 2          # leave unsold inventory and a 2-night stay
    level = bid[first:last].mean(1)
    quiet, busy = first + int(level.argmin()), first + int(level.argmax())
    dates = [str(pd.Timestamp(d).date()) for d in pb.dates]
    return [
        {"name": "A: quiet night", "t": quiet, "date": dates[quiet], "room": "STD", "segment": "Transient_BAR", "los": 2},
        {"name": "B: compression night", "t": busy, "date": dates[busy], "room": "STD",
         "segment": "Corporate_Negotiated", "los": 1},
    ]


def _data_stage(p, examples):
    h, res = p.data.demand, p.data.reservations
    nightly = h.groupby("day_index").demand.sum()
    capacity = sum(r["capacity"] for r in p.cfg["room_types"].values())
    metrics = [("History rows", _int(len(h))), ("Reservations", _int(len(res))),
               ("Cancellation rate", f"{res.cancelled.mean():.1%}"),
               ("Unconstrained demand / capacity", f"{nightly.mean() / capacity:.0%}")]
    rows = []
    for ex in examples:
        f = p.data.future
        night = f[(f.day_index == ex["t"]) & (f.room_type == ex["room"]) & (f.segment == ex["segment"])].iloc[0]
        same = h[(h.room_type == ex["room"]) & (h.segment == ex["segment"]) & (h.dow == night.dow)]
        similar = same[(same.event - night.event).abs() <= 0.25]
        if similar.empty:
            similar = same
        daily = similar.groupby("date").agg(demand=("demand", "sum"), price=("price", "mean"))
        rows.append((ex["name"], {
            "Stay date": ex["date"], "Weekday": pd.Timestamp(ex["date"]).day_name(),
            "Room / segment": f"{ex['room']} / {ex['segment']}", "Event intensity (0-1)": f"{night.event:.2f}",
            "Competitor rate": _money(night.comp_price), "Comparable past nights": _int(len(daily)),
            "Their mean room-nights sold": f"{daily.demand.mean():.1f}",
            "Their mean rate": _money(daily.price.mean())}))
    return _stage("data", "1 · Data", "Synthetic PMS, OTA and rate-shopper records. Each example is a future night, "
                  "shown with the past nights that resemble it (same room, segment, weekday, similar event level).",
                  metrics, rows)


def _forecast_stage(p, examples):
    best = min(p.forecaster.leaderboard, key=lambda m: m["wape"])
    t = p.forecaster.elasticity_table

    def error(column):
        return f"{np.abs(t[column] - t.true_elasticity).mean():.3f}"

    metrics = [(f"Best hold-out WAPE ({best['model'].replace('_', ' ')})", f"{best['wape']:.3f}"),
               ("Neural net elasticity error", error("nn_elasticity")),
               ("DML elasticity error", error("dml_elasticity")),
               ("Naive regression error", error("naive_elasticity"))]
    pb, rows = p.problem, []
    for ex in examples:
        r, s = pb.rooms.index(ex["room"]), pb.segments.index(ex["segment"])
        d0, p0, eps = (float(a[ex["t"], r, s]) for a in (pb.d0, pb.p0, pb.eps))
        rows.append((ex["name"], {
            "Reference rate": _money(p0), "Forecast room-nights at that rate": f"{d0:.1f}",
            "Elasticity": f"{eps:.2f}", "Room-nights if rate +10%": f"{d0 * 1.1 ** -eps:.1f}",
            "Revenue change if rate +10%": f"{1.1 ** (1 - eps) - 1:+.1%}"}))
    return _stage("forecast", "2 · Demand forecast", "Each night gets a demand curve D(p) = d0 (p/p0)^-elasticity.",
                  metrics, rows)


def _network_stage(p, examples):
    net, bid = p.net, p.rlp["bid_prices"]
    controls = net.los_controls(bid)
    closed = int((controls.filter(like="open_") == 0).to_numpy().sum())
    total = controls.filter(like="open_").size
    metrics = [("Expected revenue (500-scenario LP)", _int(p.rlp["objective"])),
               ("Mean bid price per room-night", _money(bid.mean())),
               ("Highest bid price", _money(bid.max())),
               ("LOS controls closed", f"{closed} of {total:,}")]
    hurdle, revenue, rows = net.hurdle_rates(bid), net.stay_revenue(), []
    for ex in examples:
        t, r, los = ex["t"], net.rooms.index(ex["room"]), ex["los"]
        opened = {seg: revenue[t, los - 1, r, i] >= hurdle[t, los - 1, r] - 0.01 for i, seg in enumerate(net.segments)}
        rows.append((ex["name"], {
            "Capacity + overbooking": f"{int(net.capacity[r])} + {int(net.overbooking[t, r])}",
            "Bid price (displacement cost)": _money(bid[t, r]), "Stay length": f"{los} night(s)",
            "Hurdle for the stay": _money(hurdle[t, los - 1, r]),
            **{f"{seg} at reference rate": "OPEN" if ok else "CLOSED" for seg, ok in opened.items()}}))
    return _stage("network", "3 · Network RM", "Shared capacity across overlapping stays sets a bid price per night "
                  "and room; a stay must earn at least the sum of its bid prices.", metrics, rows)


def _pricing_stage(p, examples):
    pb, nlp = p.problem, p.nlp
    soft = nlp["diagnostics"]["soft_violations"]
    hard = max(nlp["diagnostics"]["hard_violations"].values())
    metrics = [("Solver converged", f"{'yes' if nlp['converged'] else 'NO'} ({nlp['iterations']:,} iterations)"),
               ("Hard-rule violation", f"{max(hard, 0):.2f}"),
               ("Capacity cells exceeded", f"{soft['capacity_cells']} of {pb.cap.size}"),
               ("Smoothing cells exceeded", str(soft["smoothing_cells"]))]
    rows = []
    for ex in examples:
        t, r, s = ex["t"], pb.rooms.index(ex["room"]), pb.segments.index(ex["segment"])
        rate, ref, pi = float(nlp["prices"][t, r, s]), float(pb.p0[t, r, s]), float(pb.pi[t, r, s])

        def demand(price):
            return float(pb.d0[t, r, s] * (price / pb.p0[t, r, s]) ** (-pb.eps[t, r, s]))

        values = {"Reference rate": _money(ref), "Optimised rate (NLP)": _money(rate)}
        if p.qp:
            values["Optimised rate (QP)"] = _money(p.qp["prices"][t, r, s])
        values |= {"Direct rate, same room": _money(nlp["prices"][t, r, pb.bar]),
                   "Room-nights: reference → optimised": f"{demand(ref):.1f} → {demand(rate):.1f}",
                   "Margin over bid price: reference → optimised":
                       f"{_money((ref - pi) * demand(ref))} → {_money((rate - pi) * demand(rate))}"}
        rows.append((ex["name"], values))
    return _stage("pricing", "4 · Dynamic pricing", "Maximises (rate − bid price) × demand subject to the guardrails. "
                  "One segment's margin can fall where a guardrail or the joint optimum requires it.", metrics, rows)


def _booking_stage(p, examples):
    a, b = examples
    hurdle = p.net.hurdle_rates(p.rlp["bid_prices"])
    top = p.net.rooms[-1]

    def below_hurdle(ex, room):
        value = hurdle[ex["t"], ex["los"] - 1, p.net.rooms.index(room)]
        return max(round(float(0.8 * value / ex["los"]), 2), 0.01)

    requests = [
        (f"{a['name']}: takes our quote", a, a["room"], None),
        (f"{b['name']}: offers below the hurdle", b, b["room"], below_hurdle(b, b["room"])),
        (f"{b['name']}: top room, offers below the hurdle", b, top, below_hurdle(b, top)),
    ]
    rows, decisions = [], []
    for name, ex, room, offer in requests:
        out = p.simulate_booking(ex["date"], ex["los"], room, ex["segment"], 1, offer, commit=False)
        asked = out["trace"][0]
        decisions.append(out["decision"])
        rows.append((name, {
            "Request": f"{room}, {ex['los']} night(s) from {ex['date']}",
            "Nightly rate offered": "our quote" if offer is None else _money(offer),
            "Stay value vs hurdle": f"{_money(asked['stay_value'])} vs {_money(asked['hurdle'])}",
            "Rooms still available": str(asked["rooms_available"]), "Decision": out["decision"],
            "Result": f"{out['room_type']} at {_money(out['average_rate'])} per night"
                      if out["decision"] != "FENCE" else "request declined"}))
    metrics = [(d.title() + " decisions", str(decisions.count(d))) for d in ("ACCEPT", "UPSELL", "FENCE")]
    return _stage("booking", "5 · Booking decision", "Live requests are checked against inventory and the hurdle. "
                  "A failed request is offered a higher room type if one qualifies.", metrics, rows)


def _overall_stage(p, examples):
    true, model = p.kpis["true_demand"], p.kpis["model_demand"]
    opt, lift = true["optimized"], true["lift"]
    metrics = [("RevPAR (true demand)", f"{_money(opt['revpar'])} ({lift['revpar_lift_pct']:+.1f}%)"),
               ("ADR (true demand)", f"{_money(opt['adr'])} ({lift['adr_lift_pct']:+.1f}%)"),
               ("Occupancy (true demand)",
                f"{opt['occupancy']:.1%} ({lift['occupancy_change_pts']:+.1f} pts)"),
               ("RevPAR lift on forecast demand", f"{model['lift']['revpar_lift_pct']:+.1f}%"),
               ("Stage run time", f"{sum(v for k, v in p.timings.items() if k != 'plots'):.1f} s")]
    rows = []
    for ex in examples:
        base = true["baseline"]["daily_revenue"][ex["t"]]
        best = opt["daily_revenue"][ex["t"]]
        rows.append((ex["name"], {"Stay date": ex["date"], "Hotel room revenue, static rate card": _money(base),
                                  "Hotel room revenue, optimised": _money(best),
                                  "Change": f"{best / base - 1:+.1%}"}))
    return _stage("overall", "Overall results", "Whole horizon, optimised rates against a static rate card with no "
                  "booking controls. Synthetic data.", metrics, rows)


def build_flow(p) -> dict:
    p._require("nlp", "optimize/dynamic-pricing")
    examples = pick_examples(p)
    builders = (_data_stage, _forecast_stage, _network_stage, _pricing_stage, _booking_stage, _overall_stage)
    return {"stages": [build(p, examples) for build in builders]}
