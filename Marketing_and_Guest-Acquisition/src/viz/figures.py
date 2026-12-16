"""Plotly figures built from the API JSON payloads, used by the UI and the exported HTML.

Colours are the data-viz reference palette (light): fixed categorical order, one blue ramp for
magnitude, blue/red with a grey midpoint for signed change.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID = "#191919", "#666666", "#ececec"
BLUES = [[0, "#f2f7fd"], [0.5, "#6ba6ea"], [1, "#0d3f7a"]]
DIVERGING = [[0, "#c22f30"], [0.5, "#f0efec"], [1, "#1a5fb4"]]
SEGMENT_COLORS = {"Persuadable": SERIES[0], "Sure Thing": SERIES[1], "Lost Cause": SERIES[2]}
BACKEND_NAMES = {"torch-cuda PDHG": "PyTorch CUDA PDHG", "torch-cpu PDHG": "PyTorch CPU PDHG",  # before the NLP prefixes
                 "torch-cuda": "PyTorch CUDA", "torch-cpu": "PyTorch CPU", "cuopt": "cuOpt (GPU)",
                 "scipy-highs": "SciPy HiGHS (CPU)", "scipy-trust": "SciPy trust-constr (CPU)"}
BACKEND_COLORS = {"PyTorch CUDA": SERIES[0], "PyTorch CUDA PDHG": SERIES[0], "PyTorch CPU": SERIES[1],
                  "SciPy HiGHS (CPU)": SERIES[1], "cuOpt (GPU)": SERIES[2], "SciPy trust-constr (CPU)": SERIES[3]}


def backend_label(backend: str) -> str:
    return next((v for k, v in BACKEND_NAMES.items() if backend.startswith(k)), backend)


def _style(fig, height=420, **layout):
    fig.update_layout(height=height, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      font=dict(family="system-ui, sans-serif", color=INK, size=13),
                      margin=dict(l=60, r=20, t=60, b=50),
                      legend=dict(orientation="h", y=1.04, yanchor="bottom", x=0), **layout)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, automargin=True)
    return fig


def _short(names):
    return [n.replace(" Resort", "").replace(" Lodge", "") for n in names]


def hill_curves(media: dict):
    fig = go.Figure()
    for i, c in enumerate(media["curves"]):
        color = SERIES[i % 4]
        fig.add_scatter(x=c["spend"], y=c["revenue"], name=c["channel"], mode="lines", line=dict(color=color, width=2))
        fig.add_scatter(x=[c["point_spend"]], y=[c["point_revenue"]], mode="markers", showlegend=False,
                        name=f"{c['channel']} optimum",
                        marker=dict(color=color, size=11, line=dict(color="#fff", width=2)))
    return _style(fig, xaxis_title="Daily spend per property ($)",
                  yaxis_title="Incremental revenue per stay night ($)")


def spend_heatmap(media: dict):
    change = np.array(media["heatmap"]["change"])
    occ = np.array(media["heatmap"]["base_occupancy"]) * 100
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=("Base occupancy (%)", "Optimal minus historical daily spend ($)"))
    names = _short(media["properties"])
    fig.add_heatmap(z=occ, y=names, colorscale=BLUES, zmin=45, zmax=100, ygap=2, row=1, col=1,
                    colorbar=dict(len=0.42, y=0.79, title="%"))
    bound = float(np.percentile(np.abs(change), 98)) or 1.0
    fig.add_heatmap(z=change, y=names, colorscale=DIVERGING, zmin=-bound, zmax=bound, ygap=2, row=2, col=1,
                    colorbar=dict(len=0.42, y=0.21, title="$"))
    _style(fig, height=520)
    fig.update_xaxes(title_text="Stay night", row=2, col=1)
    return fig


def frontier(points: list[dict]):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Incremental revenue ($)", "Shadow price of budget ($ per $)"))
    x = [p["budget"] for p in points]
    for col, key in ((1, "revenue"), (2, "lambda_budget")):
        fig.add_scatter(x=x, y=[p[key] for p in points], mode="lines+markers", line=dict(color=SERIES[0], width=2),
                        marker=dict(size=8), name=key, row=1, col=col)
    _style(fig, height=360, showlegend=False)
    fig.update_xaxes(title_text="Total budget ($)")
    return fig


def uplift_scatter(offers: dict):
    s = offers["scatter"]
    seg, x, y = np.array(s["segment"]), np.array(s["baseline"]), np.array(s["uplift"])
    fig = go.Figure()
    for name, color in SEGMENT_COLORS.items():
        m = seg == name
        fig.add_scattergl(x=x[m], y=y[m], mode="markers", name=name, marker=dict(color=color, size=6, opacity=0.65))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    return _style(fig, xaxis_title="Predicted acceptance with no offer", yaxis_title="Predicted uplift of best offer")


def shadow_price_heatmap(offers: dict):
    sp = offers["shadow_prices"]
    tiers = list(sp["upgrade"])
    fig = make_subplots(rows=len(tiers), cols=1, shared_xaxes=True,
                        subplot_titles=[f"{t} ($ per room)" for t in tiers])
    top = max(float(np.max(sp["upgrade"][t])) for t in tiers) or 1.0
    for i, t in enumerate(tiers, 1):
        fig.add_heatmap(z=sp["upgrade"][t], y=_short(sp["properties"]), colorscale=BLUES, zmin=0, zmax=top, ygap=2,
                        row=i, col=1, showscale=i == 1, colorbar=dict(title="$"))
    _style(fig, height=480)
    fig.update_xaxes(title_text="Stay night", row=len(tiers), col=1)
    return fig


def convergence(media: dict, offers: dict):
    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=("NLP residuals", "NLP augmented Lagrangian", "Offer LP (PDHG)"))
    h = media["history"]
    it = [r.get("inner_iterations", r["outer"]) for r in h]
    floor = lambda values: [max(v or 0, 1e-9) for v in values]

    def line(x, y, col, name, color, legend=False, dash=None):
        fig.add_scatter(x=x, y=y, name=name, showlegend=legend, line=dict(color=color, width=2, dash=dash),
                        row=1, col=col)

    line(it, floor([r["primal_residual"] for r in h]), 1, "primal", SERIES[0], True)
    line(it, floor([r["dual_residual"] for r in h]), 1, "dual", SERIES[1], True)
    if h and "al_loss" in h[0]:
        line(it, [r["al_loss"] for r in h], 2, "loss", SERIES[0])
    lp = offers["history"]
    if lp:
        x = [r["iteration"] for r in lp]
        line(x, floor([r["primal_residual"] for r in lp]), 3, "primal", SERIES[0])
        line(x, floor([r["dual_gap"] for r in lp]), 3, "dual", SERIES[1])
    _style(fig, height=360)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(type="log", row=1, col=3)
    fig.update_xaxes(title_text="Iteration")
    fig.update_layout(legend=dict(y=1.12))
    return fig


def benchmark_bars(rows: list[dict]):
    problems = list(dict.fromkeys(r["problem"] for r in rows))
    fig = make_subplots(rows=1, cols=len(problems), subplot_titles=[f"{p}: seconds (log)" for p in problems])
    seen = set()
    for i, prob in enumerate(problems, 1):
        sub = [r for r in rows if r["problem"] == prob]
        for name, color in BACKEND_COLORS.items():
            pts = [r for r in sub if backend_label(r["backend"]) == name]
            if pts:
                fig.add_bar(x=[f"{r['size']:,} variables" for r in pts], y=[r["seconds"] for r in pts], name=name,
                            marker_color=color, showlegend=name not in seen, legendgroup=name,
                            text=[f"{r['seconds']:.2g}" for r in pts], textposition="outside", row=1, col=i)
                seen.add(name)
    _style(fig, height=420, barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_yaxes(type="log")
    fig.update_xaxes(type="category")
    fig.update_layout(legend=dict(y=-0.14, yanchor="top"), margin=dict(b=90))
    return fig
