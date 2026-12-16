"""Renders the end-to-end walkthrough produced by src/flow.py."""
from __future__ import annotations

import pandas as pd
import streamlit as st


def render(flow: dict):
    stages = flow["stages"]
    st.markdown(" → ".join(f"**{s['title']}**" for s in stages))
    for stage in stages:
        # the key gives each stage a stable CSS class, used for the per-stage screenshots
        with st.container(key=f"flow_{stage['key']}", border=True):
            st.subheader(stage["title"])
            st.caption(stage["what"])
            for start in range(0, len(stage["metrics"]), 3):
                for col, metric in zip(st.columns(3), stage["metrics"][start:start + 3]):
                    col.metric(metric["label"], metric["value"])
            table = pd.DataFrame({e["name"]: pd.Series(e["values"]) for e in stage["examples"]})
            table.index.name = "Example"
            st.table(table)
