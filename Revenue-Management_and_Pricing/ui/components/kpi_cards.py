"""Executive KPI and GPU telemetry cards."""
from __future__ import annotations

import streamlit as st


def kpi_row(kpis: dict, basis: str):
    k = kpis[basis]
    opt, lift = k["optimized"], k["lift"]
    a, b, c, d = st.columns(4)
    a.metric("RevPAR", f"{opt['revpar']:,.2f}", f"{lift['revpar_lift_pct']:+.1f}%")
    b.metric("ADR", f"{opt['adr']:,.2f}", f"{lift['adr_lift_pct']:+.1f}%")
    c.metric("Occupancy", f"{opt['occupancy']:.1%}", f"{lift['occupancy_change_pts']:+.1f} pts")
    d.metric("Revenue (horizon)", f"{opt['revenue']:,.0f}", f"{lift['revenue_lift_pct']:+.1f}%")


def telemetry_row(hardware: dict, stage_seconds: dict, benchmark: dict | None):
    a, b, c, d = st.columns(4)
    a.metric("GPU", hardware.get("gpu_name", "CPU only").replace("NVIDIA GeForce ", ""))
    vram = hardware.get("vram") or {}
    b.metric("VRAM used", f"{vram.get('used_gb', 0):.1f} / {vram.get('total_gb', 0):.0f} GB")
    c.metric("Pipeline time", f"{sum(stage_seconds.values()):.1f} s" if stage_seconds else "not run")
    rlp = [r for r in (benchmark or {}).get("results", [])
           if r["task"] == "randomized_lp" and r["horizon_days"] == 90]
    d.metric("RLP speedup (90d, vs 1 CPU process)", f"{rlp[0]['speedup']:.1f}×" if rlp else "not benchmarked")
