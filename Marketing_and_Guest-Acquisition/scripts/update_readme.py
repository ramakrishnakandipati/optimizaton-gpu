"""Rewrite the end-to-end flow section of README.md from outputs/deliverables/e2e_flow.json."""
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


def main() -> None:
    flow = json.loads((ROOT / "outputs" / "deliverables" / "e2e_flow.json").read_text(encoding="utf-8"))
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit(f"README.md needs the {START} and {END} markers")
    block = f"{START}\n{section(flow)}\n{END}"
    path.write_text(re.sub(f"{START}.*?{END}", lambda _: block, text, flags=re.S), encoding="utf-8", newline="\n")
    print("README.md flow section updated")


if __name__ == "__main__":
    main()
