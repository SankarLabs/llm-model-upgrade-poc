"""Observability: how runs, responses, tool calls and outcomes map to Langfuse traces."""

from __future__ import annotations

import json

import streamlit as st

import dashboard_lib as dl
import ui

STEP_ICON = {
    "request": ":material/send:",
    "first_response": ":material/smart_toy:",
    "tool": ":material/calculate:",
    "final_response": ":material/chat:",
    "evaluation": ":material/rule:",
    "trace": ":material/timeline:",
}
STEP_STATUS = {
    "ok": ":green-badge[:material/check: OK]",
    "fail": ":red-badge[:material/close: Failed]",
    "info": ":blue-badge[:material/info: Step]",
}

TRACE_ANATOMY = """
flowchart TB
    R["Experiment run"] --> T["Langfuse trace<br/>scenario, prompt, outcome"]
    T --> G1["Generation span: turn 1<br/>tokens, latency, stop_reason"]
    G1 -->|tool_use| TS["Tool span<br/>calculator input / output"]
    G1 -->|refusal| X["No tool span<br/>empty response"]
    TS --> G2["Generation span: turn 2<br/>final answer"]
    G2 --> E["Evaluation<br/>app_success, answer_correct"]
    X --> E
"""

df = ui.get_df()
s = dl.executive_summary(df)

ui.page_header(
    "Observability",
    ":material/timeline:",
    "Every execution is recorded as one Langfuse trace. This page connects runs, model "
    "responses, tool calls and final outcomes.",
)

traced = df[df["langfuse_trace_id"].notna()]
if traced.empty:
    st.info(
        "No Langfuse traces are recorded in this dataset. Tracing is optional: set "
        "`LANGFUSE_SECRET_KEY`, `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_BASE_URL` in `.env` "
        "and re-run the experiment to capture traces.",
        icon=":material/info:",
    )
    st.stop()

multiturn = int((df["turns"] > 1).sum())
generations = int(df["turns"].sum())
with st.grid(5, min_column_width=150):
    st.metric("Traces", s["total_traces"], border=True)
    st.metric("Trace coverage", f"{s['trace_availability']:.0%}", border=True,
              help="Executions with a stored Langfuse trace reference.")
    st.metric("Generation spans", generations, border=True,
              help="One per model turn (sum of `turns`).")
    st.metric("Tool spans", int(df["tool_call_count"].sum()), border=True,
              help="One per tool execution.")
    st.metric("Multi-turn traces", multiturn, border=True,
              help="Runs where the model called a tool and then answered.")

anatomy_col, notes_col = st.columns([3, 2], gap="large")
with anatomy_col:
    st.subheader("Anatomy of a trace", anchor=False)
    st.mermaid_chart(
        TRACE_ANATOMY,
        alt="One run becomes one trace with a generation span per model turn, a tool span per calculator call, then evaluation",
    )
with notes_col:
    st.subheader("What is recorded", anchor=False)
    st.markdown(
        "- **Trace:** one per execution, with combination, prompt type and version, "
        "refusal category and first-vs-final success as metadata.\n"
        "- **Generation span:** one per model turn, with model id, token usage, latency and stop reason.\n"
        "- **Tool span:** one per calculator execution, with its input and output.\n"
        "- **Not recorded:** hidden model reasoning. Only visible prompt and response text "
        "is traced, and API keys are redacted."
    )
    st.caption(
        ":material/link: Trace links point to the local Langfuse instance "
        "(`langfuse.localhost`) and open only while it is running. This page reads trace "
        "references from the stored results and makes no Langfuse API calls."
    )

st.subheader("Trace explorer", anchor=False)
st.caption("Select a run to see its step-by-step timeline.")
scenario_filter = st.pills(
    "Scenario",
    sorted(traced["combination"].unique()),
    selection_mode="multi",
    format_func=lambda c: ui.axis_label(c).replace("\n", " · "),
    key="obs_scenarios",
)
view = traced if not scenario_filter else traced[traced["combination"].isin(scenario_filter)]
view = view.sort_values(["combination", "run_index"]).reset_index(drop=True)

table_col, timeline_col = st.columns([3, 2], gap="large")
with table_col:
    columns = ["combination", "run_index", "turns", "tool_call_count", "response_category",
               "app_success", "latency_s", "output_tokens", "langfuse_trace_url"]
    event = st.dataframe(
        view[columns],
        hide_index=True,
        height=460,
        on_select="rerun",
        selection_mode="single-row",
        key="obs_table",
        column_config={
            "combination": st.column_config.TextColumn("Scenario", pinned=True),
            "run_index": st.column_config.NumberColumn("Run", width="small"),
            "turns": st.column_config.NumberColumn("Turns", width="small"),
            "tool_call_count": st.column_config.NumberColumn("Tool calls", width="small"),
            "response_category": "Outcome",
            "app_success": st.column_config.CheckboxColumn("Usable"),
            "latency_s": st.column_config.NumberColumn("Latency", format="%.2f s"),
            "output_tokens": st.column_config.NumberColumn("Output tokens"),
            "langfuse_trace_url": st.column_config.LinkColumn(
                "Langfuse", display_text="Open trace"
            ),
        },
        alt="Runs with Langfuse traces; select a row to see its timeline",
    )

rows = event.selection.rows if event else []
record = view.iloc[rows[0]].to_dict() if rows else view.iloc[0].to_dict()
with timeline_col:
    st.markdown(
        f"**{record['combination']} · run {record['run_index']}**"
        + ("" if rows else "  \n:gray[Showing the first run. Select a row to change it.]")
    )
    with st.container(height=460, border=True):
        for step in dl.trace_steps(record):
            with st.container(border=True, gap="xsmall"):
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.markdown(f"{STEP_ICON.get(step['kind'], '')} **{step['title']}**")
                    st.space("stretch")
                    st.markdown(STEP_STATUS[step["status"]])
                st.markdown(step["summary"])
                if step["kind"] == "trace" and step["detail"].get("langfuse_trace_url"):
                    st.link_button("Open in Langfuse", step["detail"]["langfuse_trace_url"],
                                   icon=":material/open_in_new:")
                elif step["detail"]:
                    with st.expander("Stored fields"):
                        st.code(json.dumps(step["detail"], indent=2, default=str), language="json")

ui.measured_note()
