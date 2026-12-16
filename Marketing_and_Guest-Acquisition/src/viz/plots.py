"""Static PNG charts (matplotlib) and standalone Plotly HTML, written to outputs/."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.viz import figures  # noqa: E402

BLUE = LinearSegmentedColormap.from_list("blue", [c for _, c in figures.BLUES])
DIV = LinearSegmentedColormap.from_list("div", [c for _, c in figures.DIVERGING])
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#cccccc", "axes.grid": True, "axes.axisbelow": True, "grid.color": figures.GRID,
                     "savefig.dpi": 170, "legend.frameon": False})


def _save(fig, path) -> str:
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def static_plots(media: dict, offers: dict, points: list[dict], rows: list[dict], folder) -> list[str]:
    out = []
    first, second = figures.SERIES[0], figures.SERIES[1]

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, c in enumerate(media["curves"]):
        color = figures.SERIES[i % 4]
        ax.plot(c["spend"], c["revenue"], color=color, lw=2, label=c["channel"])
        ax.plot(c["point_spend"], c["point_revenue"], "o", ms=9, color=color, mec="white", mew=1.5)
    ax.set(xlabel="Daily spend per property ($)", ylabel="Incremental revenue per stay night ($)",
           title="Fitted Hill curves with optimal operating points")
    ax.legend()
    out.append(_save(fig, folder / "01_hill_curves.png"))

    x = [p["budget"] / 1e3 for p in points]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.plot(x, [p["revenue"] / 1e6 for p in points], "o-", color=first, lw=2)
    a.set(xlabel="Budget ($k)", ylabel="$M", title="Incremental revenue")
    b.plot(x, [p["lambda_budget"] for p in points], "o-", color=first, lw=2)
    b.set(xlabel="Budget ($k)", ylabel="$ revenue per $", title="Shadow price of budget")
    out.append(_save(fig, folder / "02_budget_frontier.png"))

    change = np.array(media["heatmap"]["change"])
    occ = np.array(media["heatmap"]["base_occupancy"]) * 100
    names = media["properties"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    bound = np.percentile(np.abs(change), 98) or 1
    for ax, data, cmap, lim, title in ((a, occ, BLUE, (45, 100), "Base occupancy (%)"),
                                       (b, change, DIV, (-bound, bound), "Optimal minus historical daily spend ($)")):
        im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=lim[0], vmax=lim[1])
        ax.set_yticks(range(len(names)), names)
        ax.set_title(title)
        ax.grid(False)
        fig.colorbar(im, ax=ax, pad=0.01)
    b.set_xlabel("Stay night")
    out.append(_save(fig, folder / "03_spend_reallocation.png"))

    s = offers["scatter"]
    seg, sx, sy = np.array(s["segment"]), np.array(s["baseline"]), np.array(s["uplift"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [3, 2]})
    for name, color in figures.SEGMENT_COLORS.items():
        a.scatter(sx[seg == name], sy[seg == name], s=7, alpha=0.6, color=color, label=name)
    a.axhline(0, color="#666666", lw=0.8)
    a.set(xlabel="Predicted acceptance with no offer", ylabel="Predicted uplift of best offer",
          title="Who responds to an offer")
    a.legend(markerscale=2)
    counts = [o for o in offers["offers"] if o["offer"] != "No Offer"]
    b.barh([o["offer"].replace("$", r"\$") for o in counts], [o["guests"] for o in counts], color=first, height=0.6)
    b.bar_label(b.containers[0], labels=[f"{o['guests']:,}" for o in counts], padding=3)
    b.set_title("Offers allocated")
    b.margins(x=0.18)
    b.invert_yaxis()
    out.append(_save(fig, folder / "04_uplift_allocation.png"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    h, lp = media["history"], offers["history"]
    it = [r["inner_iterations"] for r in h]
    axes[0].semilogy(it, [max(r["primal_residual"], 1e-9) for r in h], color=first, lw=2, label="primal")
    axes[0].semilogy(it, [max(r["dual_residual"], 1e-9) for r in h], color=second, lw=2, label="dual")
    axes[0].set_title("Marketing NLP (augmented Lagrangian)")
    if lp:
        xs = [r["iteration"] for r in lp]
        axes[1].semilogy(xs, [max(r["primal_residual"], 1e-9) for r in lp], color=first, lw=2, label="primal")
        axes[1].semilogy(xs, [max(r["dual_gap"], 1e-9) for r in lp], color=second, lw=2, label="dual gap")
    axes[1].set_title("Offer LP (PDHG)")
    for ax in axes:
        ax.set_xlabel("Iteration")
        ax.legend()
    out.append(_save(fig, folder / "05_solver_convergence.png"))

    problems = list(dict.fromkeys(r["problem"] for r in rows))
    fig, axes = plt.subplots(1, len(problems), figsize=(12, 4.6), squeeze=False)
    for ax, prob in zip(axes[0], problems):
        sub = [r for r in rows if r["problem"] == prob]
        for name, color in figures.BACKEND_COLORS.items():
            pts = sorted((r["size"], r["seconds"]) for r in sub if figures.backend_label(r["backend"]) == name)
            if pts:
                ax.loglog(*zip(*pts), "o-", lw=2, ms=7, color=color, label=name)
        ax.set(xlabel="Variables", ylabel="Seconds", title=f"{prob}: solve time")
        ax.legend()
    out.append(_save(fig, folder / "06_gpu_vs_cpu_benchmark.png"))
    return out


def interactive(media, offers, points, rows, folder) -> list[str]:
    charts = {"hill_curves": figures.hill_curves(media), "spend_reallocation": figures.spend_heatmap(media),
              "budget_frontier": figures.frontier(points), "uplift_scatter": figures.uplift_scatter(offers),
              "upgrade_shadow_prices": figures.shadow_price_heatmap(offers),
              "solver_convergence": figures.convergence(media, offers), "benchmark": figures.benchmark_bars(rows)}
    paths = []
    for name, fig in charts.items():
        paths.append(str(folder / f"{name}.html"))
        fig.write_html(paths[-1], include_plotlyjs="cdn")
    return paths
