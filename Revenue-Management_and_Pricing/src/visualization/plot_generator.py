"""Static 300 DPI PNGs (Matplotlib) and standalone interactive HTML (Plotly)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

# categorical hues are assigned in this fixed order and follow the entity
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
RAMP = ["#e8f1fd", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("blue_seq", RAMP)

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.8,
    "legend.frameon": False, "axes.titlesize": 10, "axes.titlelocation": "left",
})


def _date_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))


def plot_elasticity_curves(p):
    pb = p.problem
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for r, (ax, room) in enumerate(zip(axes.flat, pb.rooms)):
        room_cfg = p.cfg["room_types"][room]
        prices = np.linspace(room_cfg["min_rate"], room_cfg["max_rate"], 80)
        for s, seg in enumerate(pb.segments):
            d0, p0, eps = pb.d0[:, r, s].mean(), pb.p0[:, r, s].mean(), pb.eps[:, r, s].mean()
            ax.plot(prices, d0 * (prices / p0) ** (-eps), color=SERIES[s], label=f"{seg} (ε≈{eps:.2f})")
        ax.set_title(f"{room}: forecast room-nights per day")
        ax.set_xlabel("Nightly rate")
        ax.legend(fontsize=7)
    fig.tight_layout()
    return p.exporter.figure(fig, "01_demand_elasticity_curves.png")


def plot_model_benchmark(p):
    board = pd.DataFrame(p.forecaster.leaderboard)
    table = p.forecaster.elasticity_table
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 2]})
    bars = a.barh(board.model.str.replace("_", " "), board.wape, color=BLUE, height=0.55)
    a.bar_label(bars, fmt="%.3f", padding=3)
    a.set_xlim(0, board.wape.max() * 1.2)
    a.invert_yaxis()
    a.set_title("Hold-out WAPE (lower is better)")
    y = np.arange(len(table))
    b.scatter(table.true_elasticity, y, marker="|", s=220, color=INK, label="true")
    for col, label, color, marker in (("naive_elasticity", "naive regression", ORANGE, "X"),
                                      ("dml_elasticity", "causal DML", BLUE, "o"),
                                      ("nn_elasticity", "neural net", AQUA, "D")):
        b.scatter(table[col], y, s=30, color=color, marker=marker, label=label, edgecolor="white", linewidth=0.6)
    b.set_yticks(y, [f"{r} · {s}" for r, s in zip(table.room_type, table.segment)], fontsize=7)
    b.invert_yaxis()
    b.axvline(0, color="#c2c2c2")
    b.set_title("Price elasticity: estimates vs ground truth")
    b.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    return p.exporter.figure(fig, "02_model_benchmark_comparison.png")


def plot_bid_heatmap(p):
    bid, dates = p.rlp["bid_prices"], pd.to_datetime(p.net.dates)
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.grid(False)
    x = mdates.date2num(dates)
    im = ax.imshow(bid.T, aspect="auto", cmap=CMAP, extent=[x[0], x[-1] + 1, len(p.net.rooms) - 0.5, -0.5])
    ax.xaxis_date()
    _date_axis(ax)
    ax.set_yticks(range(len(p.net.rooms)), p.net.rooms)
    ax.set_title(f"Network bid price per room-night (mean of {p.rlp['scenarios']} scenarios)")
    fig.colorbar(im, ax=ax, label="Bid price", pad=0.01)
    return p.exporter.figure(fig, "03_network_bid_prices_heatmap.png")


def plot_los_matrix(p):
    controls = p.net.los_controls(p.rlp["bid_prices"])
    seg_cols = [f"open_{s}" for s in p.net.segments]
    controls["segments_open"] = controls[seg_cols].sum(axis=1)
    n = len(seg_cols)
    cmap = ListedColormap([RAMP[5], RAMP[3], RAMP[1], "#f4f8fe"][-(n + 1):])
    fig, axes = plt.subplots(len(p.net.rooms), 1, figsize=(11, 8), sharex=True)
    x = mdates.date2num(pd.to_datetime(p.net.dates))
    for ax, room in zip(axes, p.net.rooms):
        m = controls[controls.room_type == room].pivot(index="los", columns="arrival_date", values="segments_open")
        ax.grid(False)
        im = ax.imshow(m.values, aspect="auto", cmap=cmap, vmin=-0.5, vmax=n + 0.5,
                       extent=[x[0], x[-1] + 1, p.net.Lmax + 0.5, 0.5])
        ax.set_yticks(range(1, p.net.Lmax + 1))
        ax.set_ylabel("LOS")
        ax.set_title(room)
        ax.xaxis_date()
    _date_axis(axes[-1])
    fig.colorbar(im, ax=axes, ticks=range(n + 1), label="Segments open (0 = closed to all)", shrink=0.6)
    fig.suptitle("Length-of-stay controls by arrival date: darker = more segments closed by the hurdle")
    return p.exporter.figure(fig, "04_los_hurdle_control_matrix.png")


def plot_rate_ladder(p):
    pb, prices = p.problem, p.nlp["prices"]
    dates = pd.to_datetime(pb.dates)
    s = pb.bar
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    for r, room in enumerate(pb.rooms):
        axes[0].plot(dates, prices[:, r, s], color=SERIES[r], label=room)
        axes[0].annotate(room, (dates[-1], prices[-1, r, s]), xytext=(4, 0), textcoords="offset points",
                         fontsize=8, va="center")
    axes[0].set_title("Optimised direct rate (Transient_BAR): the room-tier ladder")
    axes[0].legend(ncol=4, fontsize=7)
    axes[1].fill_between(dates, pb.band[0] * pb.comp[:, 0, s], pb.band[1] * pb.comp[:, 0, s], color="#e7e7e7",
                         label="competitor band")
    axes[1].plot(dates, prices[:, 0, s], color=BLUE, label="optimised")
    axes[1].plot(dates, pb.p0[:, 0, s], color=ORANGE, linestyle="--", label="reference")
    axes[1].set_title(f"{pb.rooms[0]} direct rate vs competitor band and reference rate card")
    axes[1].legend(ncol=3, fontsize=7)
    _date_axis(axes[1])
    fig.tight_layout()
    return p.exporter.figure(fig, "05_dynamic_pricing_rate_ladder.png")


def plot_revpar_lift(p):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    basis = ["model_demand", "true_demand"]
    labels = ["model demand", "true demand"]
    for ax, key, title, fmt in zip(axes, ("revpar", "adr", "occupancy"), ("RevPAR", "ADR", "Occupancy"),
                                   ("{:.0f}", "{:.0f}", "{:.1%}")):
        x = np.arange(2)
        for i, (which, color) in enumerate((("baseline", ORANGE), ("optimized", BLUE))):
            vals = [p.kpis[b][which][key] for b in basis]
            bars = ax.bar(x + (i - 0.5) * 0.36, vals, 0.33, color=color, label=which)
            ax.bar_label(bars, labels=[fmt.format(v) for v in vals], fontsize=7, padding=2)
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.margins(y=0.15)
    axes[0].legend(fontsize=7)
    lift = p.kpis["true_demand"]["lift"]["revpar_lift_pct"]
    model_lift = p.kpis["model_demand"]["lift"]["revpar_lift_pct"]
    fig.suptitle(f"Optimised vs static rate card: RevPAR {model_lift:+.1f}% on model demand, "
                 f"{lift:+.1f}% on true demand (synthetic)")
    fig.tight_layout()
    return p.exporter.figure(fig, "06_revpar_lift_vs_baseline.png")


def plot_convergence(p):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, res, title in zip(axes, (p.qp, p.nlp), ("QP (linearised demand)", "NLP (constant elasticity)")):
        h = pd.DataFrame(res["history"])
        for col, color in (("hard_violation", BLUE), ("multiplier_drift", ORANGE), ("stationarity", AQUA)):
            ax.semilogy(h.iteration, h[col].clip(lower=1e-8), color=color, label=col.replace("_", " "))
        ax.axhline(p.problem.pc["tolerance"], color=MUTED, linestyle=":", label="tolerance")
        ax.set_title(title)
        ax.set_xlabel("Inner iterations")
    axes[0].set_ylabel("Currency units (1e-8 = zero)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    return p.exporter.figure(fig, "07_solver_convergence_curves.png")


def plot_benchmark(result: dict, exporter):
    df = pd.DataFrame(result["results"])
    tasks = list(df.task.unique())
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.1 * len(tasks), 4), sharey=True)
    for ax, task in zip(np.atleast_1d(axes), tasks):
        d = df[df.task == task]
        x = np.arange(len(d))
        ax.bar(x - 0.19, d.cpu_seconds, 0.35, color=ORANGE, label="CPU")
        ax.bar(x + 0.19, d.gpu_seconds, 0.35, color=BLUE, label="GPU")
        for i, row in enumerate(d.itertuples()):
            ax.annotate(f"{row.speedup:.1f}×", (i, max(row.cpu_seconds, row.gpu_seconds)), ha="center",
                        xytext=(0, 3), textcoords="offset points", fontsize=8)
        ax.set_yscale("log")
        ax.set_xticks(x, [f"{h}d" for h in d.horizon_days])
        ax.set_title(task.replace("_", " "))
        ax.margins(y=0.2)
    np.atleast_1d(axes)[0].set_ylabel("Seconds (log scale)")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle(f"CPU time / GPU time (below 1× means the CPU is faster) — {result['gpu']}")
    fig.tight_layout()
    return exporter.figure(fig, "08_gpu_vs_cpu_speedup_benchmark.png")


# ---------------------------------------------------------------------------- interactive
def _layout(fig, title, height=650):
    fig.update_layout(title=title, template="plotly_white", height=height, colorway=SERIES,
                      font=dict(color=INK), hovermode="x unified")
    return fig


def forecast_explorer(p):
    pb = p.problem
    dates = pd.to_datetime(pb.dates)
    demand = pb.demand(p.nlp["prices"], "nlp")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Forecast room-nights at optimised rates", "Forecast revenue"))
    for r, room in enumerate(pb.rooms):
        for row, values in ((1, demand[:, r].sum(1)), (2, (demand[:, r] * p.nlp["prices"][:, r]).sum(1))):
            fig.add_trace(go.Scatter(x=dates, y=values.round(1), name=room, legendgroup=room, showlegend=row == 1,
                                     line=dict(color=SERIES[r], width=2)), row=row, col=1)
    return p.exporter.html(_layout(fig, "Revenue forecast explorer"), "revenue_forecast_explorer.html")


def bid_surface(p):
    fig = go.Figure(go.Surface(z=p.rlp["bid_prices"].T, x=pd.to_datetime(p.net.dates), y=p.net.rooms,
                               colorscale=[[i / 5, c] for i, c in enumerate(RAMP)],
                               colorbar=dict(title="Bid price")))
    fig.update_layout(title="Network bid-price surface", height=700,
                      scene=dict(xaxis_title="Night", yaxis_title="Room type", zaxis_title="Bid price"))
    return p.exporter.html(fig, "bid_price_surface_3d.html")


def guardrail_diagnostics(p):
    pb, prices = p.problem, p.nlp["prices"]
    dates = pd.to_datetime(pb.dates)
    fig = make_subplots(rows=len(pb.rooms), cols=1, shared_xaxes=True, subplot_titles=pb.rooms,
                        vertical_spacing=0.04)
    for r in range(len(pb.rooms)):
        show = r == 0
        for factor, fill in ((pb.band[0], None), (pb.band[1], "tonexty")):
            fig.add_trace(go.Scatter(x=dates, y=(factor * pb.comp[:, r, 0]).round(2), line=dict(width=0), fill=fill,
                                     fillcolor="rgba(150,150,150,0.18)", name="competitor band",
                                     showlegend=show and fill is not None, legendgroup="band",
                                     hoverinfo="skip"), row=r + 1, col=1)
        for s, seg in enumerate(pb.segments):
            fig.add_trace(go.Scatter(x=dates, y=prices[:, r, s], name=seg, legendgroup=seg, showlegend=show,
                                     line=dict(color=SERIES[s], width=2)), row=r + 1, col=1)
    violations = json.dumps(p.nlp["diagnostics"]["soft_violations"])
    fig.add_annotation(text=f"Soft-constraint violations: {violations}", xref="paper", yref="paper", x=0, y=-0.05,
                       showarrow=False, font=dict(size=11, color=MUTED))
    return p.exporter.html(_layout(fig, "Pricing guardrail diagnostics (NLP rates)", 1000),
                           "pricing_guardrail_diagnostics.html")


def generate_all(p) -> list[str]:
    paths = [f(p) for f in (plot_elasticity_curves, plot_model_benchmark, plot_bid_heatmap, plot_los_matrix,
                            plot_rate_ladder, plot_revpar_lift, plot_convergence)]
    bench_file = p.exporter.deliverables / "benchmark_results.json"
    if bench_file.exists():
        bench = json.loads(bench_file.read_text())
    else:  # quick 30-day run; scripts/benchmark_gpu_vs_cpu.py does the full scaling study
        from scripts.benchmark_gpu_vs_cpu import run_benchmark

        bench = run_benchmark((30,), p.cfg, p.exporter) if p.nlp["backend"] == "torch-cuda" else None
    if bench:
        paths.append(plot_benchmark(bench, p.exporter))
    paths += [f(p) for f in (forecast_explorer, bid_surface, guardrail_diagnostics)]
    return [str(x) for x in paths]
