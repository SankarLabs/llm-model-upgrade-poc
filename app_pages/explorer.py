"""Run explorer: filter every execution and inspect its raw stored fields."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import ui

df = ui.get_df()

ui.page_header(
    "Run explorer",
    ":material/table_view:",
    "Filter all executions (no selection shows everything). Use View on a row to open "
    "its response, evaluation fields, stop details, usage and tool calls.",
)

with st.container(horizontal=True, vertical_alignment="bottom", gap="large"):
    combo_sel = st.pills(
        "Scenario",
        sorted(df["combination"].unique()),
        selection_mode="multi",
        format_func=lambda c: ui.axis_label(c).replace("\n", " · "),
        key="exp_combo",
    )
    outcome_sel = st.pills(
        "Outcome",
        sorted(df["response_category"].dropna().unique()),
        selection_mode="multi",
        key="exp_outcome",
    )
    search = st.text_input("Search response text", key="exp_search",
                           placeholder="e.g. 6:05", width=260)

filtered = df
if combo_sel:
    filtered = filtered[filtered["combination"].isin(combo_sel)]
if outcome_sel:
    filtered = filtered[filtered["response_category"].isin(outcome_sel)]
if search:
    filtered = filtered[filtered["response_text"].fillna("").str.contains(search, case=False, regex=False)]
filtered = filtered.sort_values(["combination", "run_index"]).reset_index(drop=True)

st.caption(f"{len(filtered)} of {len(df)} executions")

table_cols = [c for c in [
    "combination", "model_id", "prompt_type", "run_index", "http_status", "api_success",
    "first_response_app_success", "app_success", "response_category", "is_refusal",
    "refusal_category", "stop_reason", "tool_call_count", "tool_success", "turns",
    "input_tokens", "output_tokens", "latency_s", "error_type",
] if c in filtered.columns]
table = filtered[table_cols].copy()
table.insert(0, "action", ":material/visibility: View")


@st.dialog("Execution details", width="large", position="right", icon=":material/visibility:")
def show_record(record: dict) -> None:
    st.markdown(f"**{record['combination']} · run {record['run_index']}**")
    st.caption(f"`{record.get('model_id')}` · request `{record.get('request_id')}` · {record.get('timestamp')}")

    if record.get("is_refusal"):
        st.error(
            f"Refusal, category `{record.get('refusal_category')}` "
            f"(source: {record.get('refusal_category_source')})",
            icon=":material/block:",
        )
        if record.get("refusal_explanation"):
            st.markdown(f"> {record.get('refusal_explanation')}")
    elif record.get("app_success"):
        st.success("Usable final answer", icon=":material/check_circle:")
    else:
        st.warning(f"Not a usable answer: `{record.get('response_category')}`", icon=":material/warning:")

    response, evaluation, raw, tools = st.tabs(["Response", "Evaluation", "Raw API fields", "Tool calls"])
    with response:
        text = record.get("response_text")
        if text:
            st.markdown(text)
        else:
            st.caption("The response text is empty.")
    with evaluation:
        st.json({k: record.get(k) for k in [
            "http_status", "api_success", "first_stop_reason", "first_response_is_tool_use",
            "first_response_app_success", "stop_reason", "response_category", "app_success",
            "answer_correct", "is_refusal", "refusal_category", "refusal_category_source",
            "empty_response", "contains_thinking_tags", "turns", "tool_call_count",
            "tool_success", "tool_execution_error", "hit_max_iterations", "input_tokens",
            "output_tokens", "latency_s", "error_type", "error_message",
        ]})
    with raw:
        st.markdown("**`stop_details`**")
        st.json(record.get("raw_stop_details") or {})
        st.markdown("**`usage`**")
        st.json(record.get("raw_usage") or {})
        st.markdown("**Content block types**")
        st.write(record.get("content_block_types"))
    with tools:
        execs = record.get("tool_executions")
        if isinstance(execs, list) and execs:
            st.dataframe(pd.DataFrame(execs), hide_index=True,
                         alt="Tool executions for this run with inputs and outputs")
        else:
            st.caption("No tool calls in this run.")

    url = record.get("langfuse_trace_url")
    if isinstance(url, str) and url:
        st.link_button("Open Langfuse trace", url, icon=":material/open_in_new:")
        st.caption("Opens the local Langfuse instance, which must be running.")


st.dataframe(
    table,
    hide_index=True,
    height=520,
    column_config={
        "action": st.column_config.ButtonColumn("Details", key="exp_row_action", pinned=True),
        "combination": st.column_config.TextColumn("Scenario", pinned=True),
        "model_id": "Model",
        "prompt_type": "Prompt",
        "run_index": st.column_config.NumberColumn("Run", width="small"),
        "http_status": st.column_config.NumberColumn("HTTP", width="small"),
        "api_success": st.column_config.CheckboxColumn("API OK"),
        "first_response_app_success": st.column_config.CheckboxColumn("First OK"),
        "app_success": st.column_config.CheckboxColumn("Usable"),
        "response_category": "Outcome",
        "is_refusal": st.column_config.CheckboxColumn("Refusal"),
        "refusal_category": "Refusal category",
        "stop_reason": "stop_reason",
        "tool_call_count": st.column_config.NumberColumn("Tool calls", width="small"),
        "tool_success": st.column_config.CheckboxColumn("Tool OK"),
        "turns": st.column_config.NumberColumn("Turns", width="small"),
        "input_tokens": "Input tokens",
        "output_tokens": "Output tokens",
        "latency_s": st.column_config.NumberColumn("Latency", format="%.2f s"),
        "error_type": "Error",
    },
    alt="All executions matching the filters, with outcome, refusal, tool and token fields",
)

click = st.session_state.get("exp_row_action")
if click is not None:
    show_record(filtered.iloc[click.row].to_dict())

with st.container(horizontal=True):
    results_path = Path(st.session_state["results_path"])
    st.download_button(
        "Download raw results (JSONL)",
        data=results_path.read_bytes(),
        file_name=results_path.name,
        mime="application/jsonl",
        icon=":material/download:",
        on_click="ignore",
    )
    st.download_button(
        "Download filtered table (CSV)",
        data=filtered[table_cols].to_csv(index=False).encode("utf-8"),
        file_name="filtered_executions.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
    )

ui.measured_note()
