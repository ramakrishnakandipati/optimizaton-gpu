"""Streamlit command center. Talks to the Flask API, or runs the same app in-process if it is not up."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402

from src.viz import figures  # noqa: E402

API_URL = os.environ.get("HMO_API_URL", f"http://127.0.0.1:{os.environ.get('HMO_PORT', '5000')}")
ENDPOINTS = {
    "/api/v1/health": ("GET", None),
    "/api/v1/data/generate": ("POST", {"n_properties": 5, "horizon_days": 90, "n_guests": 50000}),
    "/api/v1/ml/train": ("POST", {}),
    "/api/v1/optimize/marketing-nlp": ("POST", {"budget": 650000, "roas_min": 3.5}),
    "/api/v1/optimize/offers-lp": ("POST", {"promo_budget": 200000}),
    "/api/v1/optimize/closed-loop": ("POST", {"budget": 650000, "promo_budget": 200000}),
}
NEED_RUN = "Run the pipeline from the sidebar to fill this tab."


@st.cache_resource
def local_app():
    from src.api.app import create_app

    return create_app()


def api_up() -> bool:
    try:
        return requests.get(f"{API_URL}/api/v1/health", timeout=3).ok
    except requests.RequestException:
        return False


def call(path: str, body: dict | None = None, method: str = "POST", raw: bool = False):
    """JSON from the API, or from the same Flask app in-process."""
    body = body if method == "POST" else None
    if st.session_state.live_api:
        r = requests.request(method, API_URL + path, json=body, timeout=1800)
        status, payload = r.status_code, r.json()
    else:
        r = local_app().test_client().open(path, method=method, json=body)
        status, payload = r.status_code, r.get_json()
    if raw:
        return status, payload
    if status != 200:
        st.error(f"{path}: {payload.get('error', payload)}")
        st.stop()
    return payload


def money(v) -> str:
    """Compact currency. The dollar sign is escaped so Streamlit does not read it as maths."""
    if v is None:
        return "n/a"
    sign, v = ("-" if v < 0 else ""), abs(v)
    body = f"{v / 1e6:.2f}M" if v >= 1e6 else f"{v / 1e3:.0f}k" if v >= 1e4 else f"{v:,.0f}"
    return f"{sign}\\${body}"


def chart(fig, key):
    st.plotly_chart(fig, width="stretch", theme=None, key=key)


def render_flow(flow: dict):
    esc = lambda s: s.replace("$", "\\$")
    for f in flow["flows"]:
        # the key gives each flow a stable CSS class, used for the per-flow screenshots
        with st.container(key=f"flow_{f['key']}"):
            st.header(f["title"])
            st.markdown(" → ".join(f"**{s['title']}**" for s in f["stages"]))
            for stage in f["stages"]:
                with st.container(border=True):
                    st.subheader(stage["title"])
                    st.caption(esc(stage["what"]))
                    for start in range(0, len(stage["metrics"]), 3):
                        for col, m in zip(st.columns(3), stage["metrics"][start:start + 3]):
                            col.metric(esc(m["label"]), esc(m["value"]))
                    groups: dict = {}       # the overall stage mixes property-nights and guests
                    for e in stage["examples"]:
                        groups.setdefault(tuple(e["values"]), []).append(e)
                    for group in groups.values():
                        table = pd.DataFrame({e["name"]: {k: esc(v) for k, v in e["values"].items()} for e in group})
                        table.index.name = "Example"
                        st.table(table)


def run_pipeline(scale: dict):
    with st.status("Running the end-to-end pipeline…", expanded=True) as status:
        st.write("Generating data")
        call("/api/v1/data/generate", scale)
        st.write("Training saturation curves and uplift models")
        call("/api/v1/ml/train", {})
        st.write("Closed-loop optimisation and benchmarks")
        loop = call("/api/v1/optimize/closed-loop", {})
        st.session_state.update(loop=loop, media=loop["media"], offers=loop["offers"])
        status.update(label="Pipeline complete", state="complete", expanded=False)


st.set_page_config(page_title="Guest Acquisition Command Center", layout="wide")
st.session_state.setdefault("live_api", api_up())
hw = call("/api/v1/health", method="GET")["hardware"]

with st.sidebar:
    st.header("Hardware")
    if hw["cuda_available"]:
        st.success(f"CUDA {hw['cuda_version']} · {hw['gpu_name']}", icon=":material/memory:")
        st.caption(f"VRAM free {hw['vram_free_gb']} of {hw['vram_total_gb']} GB · "
                   f"cuOpt {hw['libraries']['cuopt']} · CuPy {hw['libraries']['cupy']}")
    else:
        st.warning("No CUDA device: running on CPU", icon=":material/warning:")
    st.caption(f"Backend: {'Flask API at ' + API_URL if st.session_state.live_api else 'in-process (API not running)'}")
    st.header("Dataset scale")
    scale = {"n_properties": st.slider("Properties", 1, 10, 5),
             "horizon_days": st.slider("Stay nights", 14, 120, 90),
             "n_guests": st.select_slider("Guests", [5000, 10000, 25000, 50000, 100000, 200000], 50000)}
    if st.button("Run End-to-End GPU Pipeline", type="primary", width="stretch"):
        run_pipeline(scale)

st.title("Hospitality Marketing & Guest Acquisition")
tabs = st.tabs(["1 · Executive Overview", "2 · Media & Meta-Search", "3 · Offers & Loyalty",
                "4 · Solver Diagnostics", "5 · API Inspector",
                "6 · End-to-End Flow"])
loop = st.session_state.get("loop")
media = st.session_state.get("media")
offers = st.session_state.get("offers")

with tabs[0]:
    if not loop:
        st.info(NEED_RUN)
    else:
        k = loop["kpis"]
        cols = st.columns(4)
        cols[0].metric("Incremental room revenue", money(k["incremental_room_revenue"]))
        cols[1].metric("Blended ROAS", f"{k['blended_roas']:.2f}×")
        cols[2].metric("Offer margin lift", money(k["offer_margin_lift"]))
        cols[3].metric("GPU speedup vs CPU", "n/a" if k["gpu_speedup"] is None else f"{k['gpu_speedup']:.2f}×")
        if k["gpu_speedup_nlp"] is not None:
            st.caption(f"Speedup at this problem size: marketing NLP {k['gpu_speedup_nlp']:.2f}×, offer LP "
                       f"{k['gpu_speedup_lp']:.2f}× (below 1× means the CPU was faster). Revenue and margin are "
                       "model estimates on synthetic data.")
        st.subheader("Closed-loop architecture")
        st.graphviz_chart("""digraph { rankdir=LR; node [shape=box, style=rounded, fontname="sans-serif", fontsize=11];
            edge [fontname="sans-serif", fontsize=10];
            data [label="PMS, media,\\nCRM data"]; mmm [label="Adstock + Hill fit\\n(PyTorch)"];
            cate [label="Uplift X-learner\\n(XGBoost)"]; nlp [label="Macro: convex NLP\\nspend and bids"];
            lp [label="Micro: offer LP\\nguest assignments"]; out [label="Bid sheet, CRM payload,\\nshadow prices"];
            data -> mmm -> nlp; data -> cate -> lp; nlp -> lp [label="occupancy"];
            lp -> nlp [label="upgrade price"]; nlp -> out; lp -> out; }""")
        st.subheader("Loop rounds")
        st.dataframe(pd.DataFrame(loop["rounds"]), hide_index=True)
        st.caption("Converged" if loop["converged"] else "Round limit reached")
        st.subheader("Deliverables")
        for col, (name, path) in zip(st.columns(3), loop["files"].items()):
            if Path(path).exists():
                col.download_button(f"Download {Path(path).name}", Path(path).read_bytes(), Path(path).name,
                                    "text/csv", key=f"dl_{name}")

with tabs[1]:
    c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
    budget = c1.slider("Total marketing budget ($)", 150_000, 2_000_000, 650_000, 25_000)
    roas = c2.slider("Minimum blended ROAS", 0.0, 12.0, 3.5, 0.25)
    if c3.button("Re-optimise media", width="stretch"):
        with st.spinner("Solving the NLP…"):
            media = st.session_state.media = call("/api/v1/optimize/marketing-nlp",
                                                  {"budget": budget, "roas_min": roas})
    if not media:
        st.info(NEED_RUN)
    else:
        st.caption("The closed loop (tab 1) also lowers the value of bookings that would take a scarce premium room, "
                   "so its totals differ slightly from a media-only solve here.")
        if media["status"] != "optimal":
            st.warning(f"Solver status: {media['status']}. The ROAS floor or pacing limits may be unattainable.")
        cols = st.columns(5)
        cols[0].metric("Spend", money(media["spend"]))
        cols[1].metric("Incremental revenue", money(media["revenue"]))
        cols[2].metric("ROAS", f"{media['roas']:.2f}×")
        cols[3].metric("Budget shadow price", f"{media['shadow_prices']['budget']:.2f}")
        cols[4].metric("Solve time", f"{media['solve_seconds']:.2f} s")
        st.subheader("Saturation curves and optimal operating points")
        chart(figures.hill_curves(media), "hill")
        st.subheader("Spend moves away from sold-out nights")
        chart(figures.spend_heatmap(media), "heat")
        s = media["sellout"]
        if s["nights"]:
            st.caption(f"{s['nights']} sold-out property-nights: {s['share_at_floor_sellout']:.0%} of channel cells "
                       f"sit at the pacing floor (elsewhere {s['share_at_floor_other']:.0%}). Mean spend "
                       f"{money(s['mean_spend_sellout'])} per sold-out night vs {money(s['mean_spend_distressed'])} "
                       "on nights below 65% occupancy.")
        st.subheader("Meta-search bid multipliers (largest 25 cells)")
        st.dataframe(pd.DataFrame(media["bid_multipliers"]), hide_index=True, height=300)
        if st.button("Prepare full bid table (CSV)"):
            full = call("/api/v1/optimize/marketing-nlp",
                        {"budget": budget, "roas_min": roas, "include_plan": True})
            st.download_button("Download bid multipliers", pd.DataFrame(full["plan"]).to_csv(index=False),
                               "meta_search_bid_multipliers.csv", "text/csv")

with tabs[2]:
    c1, c2, c3, c4 = st.columns([2, 2, 2, 1], vertical_alignment="bottom")
    promo = c1.slider("Promotional budget ($)", 0, 600_000, 200_000, 10_000)
    suite = c2.slider("Oceanfront Suite upgrade cap (× available)", 0.0, 3.0, 1.0, 0.1)
    deluxe = c3.slider("Deluxe upgrade cap (× available)", 0.0, 3.0, 1.0, 0.1)
    body = {"promo_budget": promo, "suite_cap_scale": suite, "deluxe_cap_scale": deluxe}
    if c4.button("Re-allocate offers", width="stretch"):
        with st.spinner("Solving the offer LP…"):
            offers = st.session_state.offers = call("/api/v1/optimize/offers-lp", body)
    if not offers:
        st.info(NEED_RUN)
    else:
        st.caption("The closed loop (tab 1) also removes upgrade rooms taken by ad-driven bookings, "
                   "so its margin lift is lower than an offer-only solve here.")
        a = offers["audit"]
        cols = st.columns(5)
        cols[0].metric("Expected margin lift", money(offers["margin_lift"]))
        cols[1].metric("Expected subsidy", money(offers["expected_cost"]))
        cols[2].metric("Budget shadow price", f"{offers['shadow_prices']['budget']:.2f}")
        cols[3].metric("Sure Things excluded", f"{a['sure_things_excluded_vs_naive']:,}")
        cols[4].metric("Sure Thing subsidy saved", money(a["cannibalization_savings"]))
        st.subheader("Predicted uplift against baseline propensity")
        chart(figures.uplift_scatter(offers), "scatter")
        st.caption("Colour shows the synthetic ground-truth segment, which the model never sees.")
        st.subheader("Cannibalisation audit (scored on ground truth)")
        st.dataframe(pd.DataFrame({"Optimised": a["optimised"], "Naive propensity": a["naive_propensity"]}))
        st.caption("Offers are planned on expected acceptances: the simulated chance that a night's actual "
                   f"upgrades exceed the rooms held back is {a['upgrade_overbooking_probability']:.0%}.")
        st.subheader("Upgrade shadow prices by room tier")
        st.dataframe(pd.DataFrame(offers["shadow_prices"]["tiers"]), hide_index=True)
        chart(figures.shadow_price_heatmap(offers), "shadow")
        if st.button("Prepare CRM offer payload (CSV)"):
            full = call("/api/v1/optimize/offers-lp", {**body, "include_assignments": True})
            st.download_button("Download CRM payload", pd.DataFrame(full["assignments"]).to_csv(index=False),
                               "crm_offer_payload.csv", "text/csv")

with tabs[3]:
    if not (loop and media and offers):
        st.info(NEED_RUN)
    else:
        st.subheader("Convergence")
        chart(figures.convergence(media, offers), "conv")
        st.subheader("Constraint audit")
        audit_rows = [{"constraint": f"NLP {k} violation", "value": v} for k, v in media["violation"].items()]
        audit_rows += [{"constraint": f"Offer {k} violation", "value": v} for k, v in offers["violation"].items()]
        audit_rows += [{"constraint": "Media budget slack ($)", "value": media["budget"] - media["spend"]},
                       {"constraint": "Promo budget slack ($)",
                        "value": offers["promo_budget"] - offers["expected_cost"]}]
        st.dataframe(pd.DataFrame(audit_rows), hide_index=True)
        st.subheader("GPU and CPU run time on the same instances")
        chart(figures.benchmark_bars(loop["benchmark"]), "bench")
        st.dataframe(pd.DataFrame(loop["benchmark"]), hide_index=True)

with tabs[4]:
    path = st.selectbox("Endpoint", list(ENDPOINTS))
    method, example = ENDPOINTS[path]
    text = st.text_area("JSON payload", json.dumps(example or {}, indent=2), height=160, key=f"payload_{path}",
                        disabled=method == "GET")
    if st.button(f"Send {method}"):
        try:
            payload_in = json.loads(text or "{}")
        except json.JSONDecodeError as exc:
            st.error(f"Invalid JSON: {exc}")
        else:
            with st.spinner("Waiting for the response…"):
                status, payload = call(path, payload_in, method, raw=True)
            st.write(f"HTTP {status}")

            def trim(o):  # long arrays are summarised so the viewer stays responsive
                if isinstance(o, dict):
                    return {k: trim(v) for k, v in o.items()}
                if isinstance(o, list):
                    return [trim(v) for v in o[:5]] + ([f"… {len(o) - 5} more"] if len(o) > 5 else [])
                return o

            st.json(trim(payload), expanded=2)

with tabs[5]:
    if not loop:
        st.info(NEED_RUN)
    else:
        st.caption("Worked examples followed through each stage of the latest closed-loop run. "
                   "Sliders on tabs 2 and 3 do not change this tab. All data is synthetic.")
        render_flow(loop["flow"])
