"""Executive overview: the question, the measured answer and the four scenarios."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import dashboard_lib as dl
import ui

df = ui.get_df()
s = dl.executive_summary(df)
scenarios = dl.scenario_overview(df)
impact = dl.upgrade_impact(df)

ui.page_header(
    "LLM Evaluation Lab",
    ":material/science:",
    "Model compatibility · Prompt evaluation · Agent execution · Observability",
)

broken = [r for r in scenarios if r["status"] != "pass"]
with st.container(border=True):
    st.markdown(
        "**The question.** If we upgrade the model behind an existing application "
        "without changing its prompts, does the application keep working?"
    )
    if broken:
        parts = [
            f"**{r['letter']} · {r['name']}** produced {r['app_ok']}/{r['runs']} usable answers "
            f"despite {r['api_ok']}/{r['runs']} HTTP 200 responses"
            + (
                f" ({r['refusals']} `{r['top_refusal_category']}` refusals)"
                if r["refusals"]
                else ""
            )
            for r in broken
        ]
        st.markdown(
            f"**The answer from this run.** {len(broken)} of {len(scenarios)} scenarios broke: "
            + "; ".join(parts)
            + "."
        )
    else:
        st.markdown(
            f"**The answer from this run.** All {len(scenarios)} scenarios produced usable "
            "answers in every run."
        )

with st.grid(6, min_column_width=150):
    st.metric("Executions", s["total_executions"], border=True,
              help=f"{s['total_experiments']} scenarios × {s['runs_per_combination']} runs.")
    st.metric("HTTP success", f"{s['api_success_rate']:.0%}", border=True,
              help="The API call returned a well-formed message.")
    st.metric("Application success", f"{s['app_success_rate']:.0%}", border=True,
              help="Non-empty, not refused, clean stop and no tool error.")
    st.metric("Refusal rate", f"{s['refusal_rate']:.0%}", border=True,
              help=f"{s['refusals']} refusals; {s['reasoning_extraction_refusals']} classified "
                   "`reasoning_extraction` by the API.")
    st.metric(
        "Tool runs OK",
        f"{s['tool_runs_ok']}/{s['runs_with_tools']}" if s["runs_with_tools"] else "n/a",
        border=True,
        help="Runs that called the calculator with no tool-execution error.",
    )
    st.metric("Langfuse traces", s["total_traces"], border=True,
              help=f"{s['trace_availability']:.0%} of executions have a trace reference.")

st.subheader("Four scenarios", anchor=False)
st.caption("Two models × two prompt styles, the same question in every run.")
with st.grid(2, gap="medium"):
    for row in scenarios:
        ui.scenario_card(row)

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("HTTP 200 is not application success", anchor=False)
    chart = pd.DataFrame(
        {
            "scenario": [ui.axis_label(r["combination"]) for r in scenarios],
            "http": [dl.rate(r["api_ok"], r["runs"]) for r in scenarios],
            "app": [r["app_success_rate"] for r in scenarios],
        }
    )
    st.echarts_chart(
        ui.bar_option(
            chart,
            "scenario",
            [("http", "HTTP 200", ui.ACCENT), ("app", "Usable answer", ui.GOOD)],
            percent=True,
        ),
        height=340,
        alt=(
            "HTTP success versus usable answers per scenario; every scenario returned "
            "HTTP 200, but the broken scenario produced no usable answers"
        ),
    )
with right:
    st.subheader("Impact of upgrading without changing prompts", anchor=False)
    for item in impact:
        changed = item["new_app_ok"] != item["old_app_ok"] or item["new_refusals"]
        icon = ":material/trending_down:" if changed else ":material/check_circle:"
        line = (
            f"{icon} **{item['prompt_type'].capitalize()} prompt:** "
            f"`{item['old_model_id']}` gave {item['old_app_ok']}/{item['old_runs']} usable "
            f"answers; `{item['new_model_id']}` gave {item['new_app_ok']}/{item['new_runs']}"
        )
        if item["new_refusals"]:
            line += (
                f", with {item['new_refusals']} `{item['new_top_refusal_category']}` refusals "
                f"while {item['new_api_ok']}/{item['new_runs']} calls still returned HTTP 200"
            )
        st.markdown(line + ".")
    st.markdown(
        ":material/lightbulb: An uptime or HTTP-status dashboard would have reported this "
        "upgrade as healthy. Only checking the response content reveals the failure."
    )

with st.expander("Scope and caveats", icon=":material/info:"):
    _, notes = dl.compute_findings(df)
    for note in notes:
        st.markdown(f"- {note}")
    st.markdown(
        f"- These results come from one controlled experiment ({len(df)} executions, "
        f"{df['combination'].nunique()} scenarios). They are not universal guarantees: "
        "refusal behavior and tool use vary by model version, account, prompt wording and time."
    )
    st.markdown(
        "- The legacy prompt intentionally asks for visible chain-of-thought to test "
        "compatibility. It is not a recommended production pattern."
    )

ui.measured_note()
