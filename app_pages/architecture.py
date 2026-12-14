"""Architecture: end-to-end flow from the runner to traces."""

from __future__ import annotations

import streamlit as st

import ui

ui.page_header(
    "Architecture",
    ":material/account_tree:",
    "End-to-end flow from user to traces.",
)

with st.container(border=True):
    st.mermaid_chart(
        ui.MERMAID_DIAGRAM,
        alt="Architecture: dashboard, experiment runner, Anthropic API, tool loop, evaluator, storage and Langfuse tracing",
    )
st.caption(
    "Model generations and tool executions are nested under one Langfuse trace per "
    "execution: each model turn is a generation span, each tool call is a tool span."
)
with st.expander("Mermaid source", icon=":material/code:"):
    st.code(ui.MERMAID_DIAGRAM, language="text")
