"""Interactive Plotly charts for the Streamlit command center."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
RAMP = ["#e8f1fd", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]
ROOMS = ["STD", "DLX", "STE", "EXEC"]
SEGMENTS = ["Transient_BAR", "OTA_Retail", "Corporate_Negotiated"]


def _style(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), colorway=SERIES,
                      legend=dict(orientation="h", y=-0.22, yanchor="top"), hovermode="x unified")
    return fig


def revenue_timeline(baseline: list, optimized: list, dates: list):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=baseline, name="static rate card", line=dict(color=SERIES[1], width=2)))
    fig.add_trace(go.Scatter(x=dates, y=optimized, name="optimised", line=dict(color=SERIES[0], width=2)))
    fig.update_layout(title="Daily room revenue over the horizon")
    return _style(fig)


def demand_curves(curve: dict):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Demand D(p): room-nights per day", "Revenue p·D(p)"))
    for key, name, color in (("demand_constant_elasticity", "constant elasticity", SERIES[0]),
                             ("demand_linear", "linearised", SERIES[1])):
        fig.add_trace(go.Scatter(x=curve["price"], y=curve[key], name=name, line=dict(color=color, width=2)),
                      row=1, col=1)
    fig.add_trace(go.Scatter(x=curve["price"], y=curve["revenue"], name="revenue (const. elasticity)",
                             line=dict(color=SERIES[2], width=2)), row=1, col=2)
    fig.add_vline(x=curve["reference_price"], line_dash="dot", line_color="#666666")
    return _style(fig)


def elasticity_heatmap(table: pd.DataFrame, column: str):
    m = table.pivot(index="room_type", columns="segment", values=column).loc[ROOMS, SEGMENTS]
    fig = px.imshow(m, text_auto=".2f", color_continuous_scale=RAMP[:4], aspect="auto")
    fig.update_layout(title="Price elasticity by room type and segment", height=330,
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig


def bid_heatmap(bids: pd.DataFrame):
    m = bids.pivot(index="room_type", columns="date", values="bid_price").loc[ROOMS]
    fig = px.imshow(m, color_continuous_scale=RAMP, aspect="auto", labels=dict(color="bid price"))
    fig.update_layout(title="Nightly shadow price per room type", height=300, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def los_matrix(controls: pd.DataFrame, room: str, segment: str):
    d = controls[controls.room_type == room]
    opened = d.pivot(index="los", columns="arrival_date", values=f"open_{segment}")
    hurdle = d.pivot(index="los", columns="arrival_date", values="hurdle_rate")
    fig = go.Figure(go.Heatmap(z=opened.values, x=opened.columns, y=opened.index, zmin=0, zmax=1,
                               customdata=hurdle.values, showscale=False, xgap=1, ygap=1,
                               colorscale=[[0, "#0e3d7e"], [1, "#b6d5f8"]],
                               hovertemplate="arrival %{x}<br>LOS %{y}<br>hurdle %{customdata:.2f}<extra></extra>"))
    fig.update_layout(title=f"{room} / {segment}: dark = CLOSED, light = OPEN", height=330,
                      margin=dict(l=10, r=10, t=40, b=10), yaxis=dict(title="Length of stay", autorange="reversed"))
    return fig


def rate_lines(rates: pd.DataFrame, segment: str, column: str = "recommended_rate"):
    fig = go.Figure()
    for i, room in enumerate(ROOMS):
        d = rates[(rates.room_type == room) & (rates.segment == segment)]
        fig.add_trace(go.Scatter(x=d.date, y=d[column], name=room, line=dict(color=SERIES[i], width=2)))
    fig.update_layout(title=f"{segment}: nightly rate by room type")
    return _style(fig, 400)


def qp_vs_nlp(rates: pd.DataFrame, room: str, segment: str):
    d = rates[(rates.room_type == room) & (rates.segment == segment)]
    fig = go.Figure()
    for i, (col, name) in enumerate((("rate_nlp", "NLP"), ("rate_qp", "QP"), ("competitor_rate", "competitor"))):
        if col in d:
            fig.add_trace(go.Scatter(x=d.date, y=d[col], name=name, line=dict(color=SERIES[i], width=2)))
    fig.update_layout(title=f"{room} / {segment}: QP vs NLP vs competitor")
    return _style(fig)
