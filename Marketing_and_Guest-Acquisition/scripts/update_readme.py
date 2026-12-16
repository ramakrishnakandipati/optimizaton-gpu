"""Rewrite the generated sections of README.md from e2e_flow.json and presentation/model_study.json."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- flow:start -->", "<!-- flow:end -->"


def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("$", "\\$")   # GitHub reads $...$ as maths


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(map(cell, header)) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(cell, r)) + " |" for r in rows])


def examples_table(examples: list[dict]) -> str:
    """One table per set of fields (the overall stage mixes property-nights and guests)."""
    groups: dict[tuple, list[dict]] = {}
    for e in examples:
        groups.setdefault(tuple(e["values"]), []).append(e)
    return "\n\n".join(table(["", *(e["name"] for e in group)],
                             [[f, *(e["values"][f] for e in group)] for f in fields])
                       for fields, group in groups.items())


def section(flow: dict) -> str:
    parts = []
    for n, f in enumerate(flow["flows"], 1):
        parts.append(f"### {f['title']}")
        for stage in f["stages"]:
            parts += [f"#### {stage['title']}", cell(stage["what"]),
                      table(["Stage metric", "Value"], [[m["label"], m["value"]] for m in stage["metrics"]]),
                      examples_table(stage["examples"])]
        parts.append(f"![{f['title']}](outputs/screenshots/flow_{n}_{f['key']}.png)")
    return "\n\n".join(parts)


def money(v: float) -> str:
    body = f"${abs(v) / 1e6:.2f}M" if abs(v) >= 1e6 else f"${abs(v) / 1e3:,.0f}k"
    return f"-{body}" if v < 0 else body


def results(s: dict) -> str:
    """Optimization results, all from one run of presentation/model_study.py."""
    num = lambda r, k, spec: format(r[k], spec) if k in r else "-"
    nlp, lp, k, audit = s["solve"]["nlp"], s["solve"]["lp"], s["kpis"], s["audit"]
    bench = s["benchmark"]

    def seconds(problem, size, key):
        r = next((r for r in bench if r["problem"] == problem and r["size"] == size and key in r["backend"]), None)
        return "-" if r is None else f"{r['seconds']:.2f}" + (" (failed)" if r["status"] == "not_converged" else "")

    sizes = lambda problem: list(dict.fromkeys(r["size"] for r in bench if r["problem"] == problem))
    parts = [
        f"Measured {s['generated']} on {s['hardware']['gpu_name']} by `python presentation/model_study.py`; "
        "raw numbers in [model_study.json](presentation/model_study.json). All data is synthetic.",
        "### Overall", table(["Metric", "Value"], [
            ["Media spend", money(k["media_spend"])],
            ["Incremental room revenue (closed loop)", money(k["incremental_room_revenue"])],
            ["Blended ROAS", f"{k['blended_roas']:.2f}x"],
            ["Net contribution after marginal cost and spend", money(k["incremental_net_contribution"])],
            ["Offer margin lift (model estimate)", money(k["offer_margin_lift"])],
            ["Offer margin, ground truth: optimised / propensity targeting",
             f"{money(audit['optimised']['true_incremental_margin'])} / "
             f"{money(audit['naive_propensity']['true_incremental_margin'])}"],
            ["Sure Things targeted: optimised / propensity targeting",
             f"{audit['optimised']['sure_things_targeted']:,} / {audit['naive_propensity']['sure_things_targeted']:,}"],
            ["Upgrade overbooking probability", f"{audit['upgrade_overbooking_probability']:.0%}"]]),
        "### Solver convergence", table(["Solver", "Variables", "Iterations", "Seconds", "Stopping measure",
                                         "Largest violation"], [
            ["Spend NLP", f"{nlp['n_variables']:,}", f"{nlp['iterations']:,}", f"{nlp['solve_seconds']:.2f}",
             f"KKT residual {nlp['kkt_residual']:.1e}", f"{max(nlp['violation'].values()):.1e}"],
            ["Offer LP", f"{lp['n_positive_margin']:,}", f"{lp['iterations']:,}", f"{lp['solve_seconds']:.2f}",
             f"gap to LP bound {lp['integrality_gap']:.2%}", f"{max(lp['violation'].values()):.1e}"]]),
        "### Media response models", table(
            ["Model", "Fit R2", "Curve error", "True revenue", "True ROAS"],
            [[r["model"], num(r, "history_r2", ".3f"), num(r, "response_error", ".2%"), money(r["true_revenue"]),
              f"{r['true_roas']:.2f}x"] for r in s["media_models"]]),
        "### Uplift models", table(
            ["Model", "PEHE", "Correlation", "Qini", "Sure Things targeted", "True margin"],
            [[r["model"], num(r, "pehe", ".3f"), num(r, "correlation", ".2f"), num(r, "qini", ".4f"),
              f"{r['sure_things_targeted']:,}", money(r["true_incremental_margin"])] for r in s["uplift_models"]]),
        "**The S-learner baseline beats the X-learner that the application uses** on every measure in this run. "
        "It has been compared on one data seed only.",
        "### Coordination policies", table(
            ["Policy", "True total value", "Upgrade room-nights over-promised"],
            [[r["policy"], money(r["total_true_value"]), f"{r['excess_upgrades']:,.0f}"] for r in s["loop_policies"]]),
        "Separate solves score higher only because they hand out rooms that ad-driven bookings will occupy.",
        "### GPU against CPU (seconds)",
        table(["Spend NLP variables", "PyTorch CUDA", "PyTorch CPU", "SciPy trust-constr"],
              [[f"{n:,}", seconds("Marketing NLP", n, "torch-cuda"), seconds("Marketing NLP", n, "torch-cpu"),
                seconds("Marketing NLP", n, "scipy")] for n in sizes("Marketing NLP")]),
        table(["Offer LP variables", "PDHG CUDA", "cuOpt", "SciPy HiGHS"],
              [[f"{n:,}", seconds("Offer LP", n, "PDHG"), seconds("Offer LP", n, "cuopt"),
                seconds("Offer LP", n, "highs")] for n in sizes("Offer LP")]),
    ]
    return "\n\n".join(parts)


def main() -> None:
    flow = json.loads((ROOT / "outputs" / "deliverables" / "e2e_flow.json").read_text(encoding="utf-8"))
    study = json.loads((ROOT / "presentation" / "model_study.json").read_text(encoding="utf-8"))
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit(f"README.md needs the {START} and {END} markers")
    block = f"{START}\n{section(flow)}\n{END}"
    text = re.sub(f"{START}.*?{END}", lambda _: block, text, flags=re.S)
    block = f"<!-- results:start -->\n{results(study)}\n<!-- results:end -->"
    text = re.sub("<!-- results:start -->.*?<!-- results:end -->", lambda _: block, text, flags=re.S)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write(text)
    print("README.md flow and results sections updated")


if __name__ == "__main__":
    main()
