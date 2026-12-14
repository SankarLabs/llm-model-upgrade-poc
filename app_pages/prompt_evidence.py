"""Prompts and requests: the exact inputs the experiment sent, read from source."""

from __future__ import annotations

import streamlit as st

import dashboard_lib as dl
import ui
from config import DEFAULT_MAX_TOKENS
from experiments import legacy_prompt, modern_prompt
from prompts import EXPECTED_ANSWER_PATTERNS, LEGACY_PROMPT, MODERN_PROMPT, TEST_QUESTION
from tools import CALCULATOR_TOOL

df = ui.get_df()
scenarios = dl.scenario_overview(df)

ui.page_header(
    "Prompts and requests",
    ":material/code:",
    "The exact prompts, question, tool schema and request payloads, imported from "
    "`prompts.py`, `tools.py` and `experiments/`. Nothing here is retyped.",
)

with st.container(border=True):
    st.markdown("**Test question** (identical in every run)")
    st.markdown(f"> {TEST_QUESTION}")
    st.caption(
        "Expected answer patterns used for the correctness check: "
        + ", ".join(f"`{p}`" for p in EXPECTED_ANSWER_PATTERNS)
    )

builders = {"legacy": legacy_prompt.build_request, "modern": modern_prompt.build_request}
for col, prompt in zip(st.columns(2, gap="large"), [LEGACY_PROMPT, MODERN_PROMPT]):
    with col:
        with st.container(border=True, height="stretch"):
            st.subheader(f"{prompt.prompt_type.capitalize()} prompt", anchor=False)
            st.markdown(f"**{prompt.name}** · version `{prompt.version}`")
            st.caption(prompt.description)
            if prompt.requests_visible_reasoning:
                st.markdown(":orange-badge[:material/visibility: Requests visible reasoning]")
            else:
                st.markdown(":blue-badge[:material/visibility_off: Reasoning stays internal]")
            st.markdown("**System prompt**")
            st.code(prompt.system, language="text", wrap_lines=True)
            st.markdown("**User message**")
            st.code(prompt.render_user_message(), language="text", wrap_lines=True)
            outcomes = [r for r in scenarios if r["prompt_type"] == prompt.prompt_type]
            if outcomes:
                st.markdown("**Measured outcome with this prompt**")
                for r in outcomes:
                    st.markdown(
                        f"{ui.STATUS_BADGE[r['status']]} `{r['model_id']}`: "
                        f"{r['app_ok']}/{r['runs']} usable answers, {r['refusals']} refusals"
                    )

st.subheader("Calculator tool", anchor=False)
st.caption("Advertised to the model in every request with `tool_choice: auto`; the model decides whether to use it.")
st.json(CALCULATOR_TOOL, expanded=2)

st.subheader("Request payloads", anchor=False)
st.caption(
    f"Built by each experiment's `build_request()` with the model ids from the loaded "
    f"results and the default `max_tokens` of {DEFAULT_MAX_TOKENS} (configurable in `.env`)."
)
tabs = st.tabs([f"{r['letter']} · {r['name']}" for r in scenarios])
for tab, r in zip(tabs, scenarios):
    with tab:
        builder = builders.get(r["prompt_type"])
        if builder is None:
            st.caption("No request builder for this prompt type.")
            continue
        st.json(builder(model_id=r["model_id"], max_tokens=DEFAULT_MAX_TOKENS), expanded=3)
