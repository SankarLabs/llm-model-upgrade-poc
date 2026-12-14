"""Findings: observations computed from the loaded dataset."""

from __future__ import annotations

import streamlit as st

import dashboard_lib as dl
import ui

df = ui.get_df()

ui.page_header(
    "Findings",
    ":material/fact_check:",
    "Observations computed from the loaded dataset.",
)

if len(df) < 4:
    st.warning("Insufficient data for findings. Run `python experiment.py`.", icon=":material/warning:")
    st.stop()

measured, notes = dl.compute_findings(df)
left, right = st.columns([3, 2], gap="large")
with left:
    with st.container(border=True):
        st.subheader("Measured observations", anchor=False)
        for item in measured:
            st.markdown(f"- {item}")
with right:
    if notes:
        with st.container(border=True):
            st.subheader("Notes and caveats", anchor=False)
            for item in notes:
                st.markdown(f"- {item}")
    st.info(
        "These are observations from this specific experiment "
        f"({len(df)} executions, {df['combination'].nunique()} combinations, "
        f"{len(df)//max(df['combination'].nunique(),1)} runs each). They are **not** "
        "universal guarantees about model upgrades: refusal behavior and tool use vary "
        "by model version, account, prompt wording and time. A `reasoning_extraction` "
        "refusal is an outcome to investigate, not a fixed rule.",
        icon=":material/info:",
    )
