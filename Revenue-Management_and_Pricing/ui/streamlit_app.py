"""5-tab Streamlit Revenue Command Center. All computation happens behind the Flask API."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402

from ui.components import charts, flow_view  # noqa: E402
from ui.components.kpi_cards import kpi_row, telemetry_row  # noqa: E402

API = os.environ.get("RMS_API_URL", "http://127.0.0.1:5000/api/v1")
DELIVERABLES = ROOT / "outputs" / "deliverables"

st.set_page_config(page_title="Revenue Command Center", layout="wide")


def call(method: str, path: str, quiet: bool = False, **body):
    try:
        r = requests.request(method, f"{API}{path}", json=body if method == "POST" else None, timeout=900)
    except requests.ConnectionError:
        st.error(f"Cannot reach the API at {API}. Start it with: python api/app.py")
        st.stop()
    if r.ok:
        return r.json()
    if not quiet:
        st.error(r.json().get("error", r.text) if "json" in r.headers.get("content-type", "") else r.text)
    return None


st.title("Revenue Command Center")
st.caption("GPU-native hospitality revenue management on synthetic data")
health = call("GET", "/health")
ready = health["stages"]["pricing"]

tabs = st.tabs(["1 · Executive", "2 · Elasticity Lab", "3 · Network RM", "4 · Dynamic Pricing",
                "5 · Booking Simulator", "6 · End-to-End Flow"])

with tabs[0]:
    if st.button("Run full pipeline", type="primary"):
        with st.spinner("Data → forecasts → network RM → pricing → exports (about a minute)"):
            if call("POST", "/pipeline/run-all"):
                st.rerun()
    bench_file = DELIVERABLES / "benchmark_results.json"
    bench = json.loads(bench_file.read_text()) if bench_file.exists() else None
    summary = call("GET", "/results/summary", quiet=True) if ready else None
    telemetry_row(call("GET", "/system/hardware"), summary["stage_seconds"] if summary else {}, bench)

if not ready:
    for tab in (*tabs[:4], tabs[5]):
        with tab:
            st.info("No results yet. Press **Run full pipeline** on the Executive tab.")
    summary = None

if summary:
    rates = pd.DataFrame(summary["rates"])
    rates["date"] = rates.date.str[:10]
    network = call("GET", "/results/network")
    bids, controls = pd.DataFrame(network["bid_prices"]), pd.DataFrame(network["los_controls"])
    bids["date"], controls["arrival_date"] = bids.date.str[:10], controls.arrival_date.str[:10]

    with tabs[0]:
        basis = st.radio("Score optimised rates against", ["true_demand", "model_demand"], horizontal=True,
                         format_func={"true_demand": "true demand (synthetic ground truth)",
                                      "model_demand": "forecast model demand"}.get)
        kpi_row(summary["kpis"], basis)
        k = summary["kpis"][basis]
        st.plotly_chart(charts.revenue_timeline(k["baseline"]["daily_revenue"], k["optimized"]["daily_revenue"],
                                                sorted(rates.date.unique())), width="stretch")
        if summary["fallbacks"]:
            st.warning(f"CPU fallbacks occurred: {summary['fallbacks']}")
        with st.expander("Backends that actually ran"):
            st.json(summary["backends_used"])

    with tabs[1]:
        a, b, c = st.columns(3)
        room = a.selectbox("Room type", charts.ROOMS)
        segment = b.selectbox("Segment", charts.SEGMENTS)
        day = c.selectbox("Stay date", ["horizon average"] + sorted(rates.date.unique()))
        curve = call("POST", "/forecast/predict", room_type=room, segment=segment,
                     date=None if day == "horizon average" else day)
        if curve:
            st.caption(f"Elasticity {curve['elasticity']}, reference rate {curve['reference_price']} (dotted line)")
            st.plotly_chart(charts.demand_curves(curve), width="stretch")
        st.subheader("Model leaderboard (60-day hold-out)")
        st.dataframe(pd.DataFrame(summary["models"]), hide_index=True)
        table = pd.DataFrame(summary["elasticity"])
        estimate = st.selectbox("Elasticity estimate", ["nn_elasticity", "dml_elasticity", "true_elasticity",
                                                        "naive_elasticity"])
        st.plotly_chart(charts.elasticity_heatmap(table, estimate), width="stretch")

    with tabs[2]:
        st.plotly_chart(charts.bid_heatmap(bids), width="stretch")
        a, b = st.columns(2)
        room3 = a.selectbox("Room type ", charts.ROOMS)
        seg3 = b.selectbox("Segment ", charts.SEGMENTS, index=2)
        st.plotly_chart(charts.los_matrix(controls, room3, seg3), width="stretch")
        st.subheader("Overbooking buffer simulator")
        pct = st.slider("Maximum overbooking (% of capacity)", 0, 25, 10)
        if st.button("Re-solve network with this buffer"):
            with st.spinner("Solving DLP and randomized LP"):
                sim = call("POST", "/optimize/network-rm", overbooking_max_pct=pct / 100, milp=False, sandbox=True)
            if sim:
                sb = pd.DataFrame(sim["bid_prices"])
                x, y, z = st.columns(3)
                x.metric("Expected network revenue", f"{sim['rlp']['objective']:,.0f}",
                         f"{sim['rlp']['objective'] - summary['network']['rlp_objective']:+,.0f}")
                y.metric("Mean bid price", f"{sb.bid_price.mean():.2f}",
                         f"{sb.bid_price.mean() - bids.bid_price.mean():+.2f}", delta_color="off")
                z.metric("Overbooked rooms per night", f"{sb.groupby('date').overbooking_limit.sum().mean():.0f}")
                st.caption("Sandbox only: deliverables are unchanged. Walk costs are not part of this objective.")

    with tabs[3]:
        st.subheader("Guardrail sandbox")
        pc = st.columns(3)
        g1 = pc[0].slider("DLX − STD minimum gap", 0, 80, 30)
        g2 = pc[1].slider("STE − DLX minimum gap", 0, 120, 60)
        g3 = pc[2].slider("EXEC − STE minimum gap", 0, 120, 45)
        qc = st.columns(3)
        band = qc[0].slider("Competitor index band", 0.60, 1.60, (0.85, 1.25), 0.01)
        smooth = qc[1].slider("Max day-over-day change", 5, 150, 40)
        adr_pen = qc[2].slider("Competitor band penalty", 0, 500, 150)
        st.caption("OTA ≥ direct, the negotiated-rate ceiling, ADR limits and the tier ladder are hard. Capacity, competitor band and "
                   "smoothing are soft and their violations are listed below.")
        if st.button("Re-price with these guardrails", type="primary"):
            with st.spinner("Solving QP and NLP on the GPU"):
                st.session_state.sandbox = call(
                    "POST", "/optimize/dynamic-pricing", ladder_gaps=[g1, g2, g3], competitor_band=list(band),
                    smoothing_delta=smooth, penalty_competitor=adr_pen, sandbox=True)
        sandbox = st.session_state.get("sandbox")
        view = rates
        diag = {m: summary["pricing"][m] for m in summary["pricing"]}
        if sandbox:
            view = pd.DataFrame(sandbox["rates"])
            view["date"] = view.date.str[:10]
            diag = {m: sandbox[m] for m in ("qp", "nlp")}
            st.success("Showing sandbox rates (deliverables are unchanged).")
        a, b = st.columns(2)
        room4 = a.selectbox("Room type  ", charts.ROOMS)
        seg4 = b.selectbox("Segment  ", charts.SEGMENTS)
        st.plotly_chart(charts.qp_vs_nlp(view, room4, seg4), width="stretch")
        st.plotly_chart(charts.rate_lines(view, seg4), width="stretch")
        st.subheader("Constraint diagnostics")
        for name, result in diag.items():
            st.markdown(f"**{name.upper()}** · profit after bid price {result['profit']:,.0f} · "
                        f"{result['seconds']:.1f} s · converged: {result['converged']}")
            d = result["diagnostics"]
            x, y, z = st.columns(3)
            for col, key, title in ((x, "binding", "Binding cells"), (y, "hard_violations", "Hard violations"),
                                    (z, "soft_violations", "Soft violations")):
                col.caption(title)
                col.dataframe(pd.Series(d[key], name="value").round(3))

with tabs[5]:
    if ready:
        flow = call("GET", "/results/flow")
        if flow:
            st.caption("Two stay nights picked from the results (least and most compressed) are followed through "
                       "every stage. Booking requests here never commit inventory.")
            flow_view.render(flow)

with tabs[4]:
    if not ready:
        st.info("No results yet. Press **Run full pipeline** on the Executive tab.")
    else:
        dates = sorted(rates.date.unique())
        with st.form("booking"):
            a, b, c = st.columns(3)
            arrival = a.selectbox("Arrival date", dates[:-7], index=14)
            los = b.number_input("Nights", 1, 7, 2)
            n_rooms = c.number_input("Rooms", 1, 50, 1)
            d, e, f = st.columns(3)
            room5 = d.selectbox("Requested room", charts.ROOMS)
            seg5 = e.selectbox("Guest segment", charts.SEGMENTS)
            offer = f.number_input("Offered nightly rate (0 = use our quote)", 0.0, 5000.0, 0.0)
            commit = st.checkbox("Commit inventory if accepted")
            sent = st.form_submit_button("Evaluate request", type="primary")
        if sent:
            res = call("POST", "/simulate/booking-request", arrival_date=arrival, los=int(los), room_type=room5,
                       segment=seg5, rooms=int(n_rooms), offered_rate=offer or None, commit=commit)
            if res:
                box = {"ACCEPT": st.success, "UPSELL": st.warning, "FENCE": st.error}[res["decision"]]
                box(f"{res['decision']} · {res['room_type']} at {res['average_rate']:.2f} per night · "
                    f"stay value {res['total_value']:.2f} vs hurdle {res['hurdle']:.2f} per room")
                st.caption("Decision trace")
                st.dataframe(pd.DataFrame(res["trace"]), hide_index=True)
    st.subheader("Deliverable download center")
    files = sorted(p for p in DELIVERABLES.rglob("*") if p.is_file())
    if not files:
        st.info("No deliverables yet.")
    for path in files:
        st.download_button(f"Download {path.relative_to(DELIVERABLES)}", path.read_bytes(), file_name=path.name,
                           key=str(path))
