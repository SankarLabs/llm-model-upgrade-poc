"""Product demo: a guided, presentation-friendly walkthrough in five sections."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import dashboard_lib as dl
import ui

DEMO_CSS = """
<style>
.demo-hero {
  background: linear-gradient(135deg, #0b1020 0%, #121a33 60%, #1b2347 100%);
  border: 1px solid #2a3570; border-radius: 18px; padding: 2.2rem 2.6rem;
  margin-bottom: 1.4rem;
}
.demo-hero h1 { color:#eaf0ff; font-size: 2.9rem; font-weight: 800; margin:0; letter-spacing:-.5px; }
.demo-hero p.sub { color:#9fb2ff; font-size: 1.25rem; margin:.5rem 0 0 0; font-weight:600; }
.demo-hero p.intro { color:#c7d0ee; font-size: 1.05rem; line-height:1.55; margin:.9rem 0 0 0; max-width: 1050px; }
.demo-section-title { color:#eaf0ff; font-size: 2.1rem; font-weight:800; margin:.2rem 0 .2rem 0; }
.demo-section-kicker { color:#9fb2ff; font-size:1rem; font-weight:700; text-transform:uppercase; letter-spacing:2px; margin-bottom:.1rem;}
.demo-card {
  background:#111831; border:1px solid #273257; border-radius:16px;
  padding:1.6rem 1.4rem; text-align:center; height:100%;
}
.demo-card .val { color:#ffffff; font-size:2.8rem; font-weight:800; line-height:1.1; }
.demo-card .lbl { color:#9fb2ff; font-size:1.02rem; font-weight:600; margin-top:.4rem; }
.demo-card.warn { border-color:#7a2e3a; background:#1c1220; }
.demo-card.warn .val { color:#ff7a90; }
.demo-card.good { border-color:#2e5a3a; background:#101c16; }
.demo-card.good .val { color:#6fe29a; }
.demo-note { color:#c7d0ee; font-size:1.12rem; line-height:1.6; }
.demo-pill { display:inline-block; background:#1b2347; color:#9fb2ff; border:1px solid #2a3570;
  border-radius:999px; padding:.3rem .9rem; font-size:.95rem; font-weight:600; margin-bottom:.8rem;}
.demo-measured { color:#6fe29a; font-weight:700; }
.demo-interp { color:#ffd27a; font-weight:700; }
</style>
"""

DEMO_SECTIONS = [
    "Executive Overview",
    "Model Compatibility",
    "Agent Execution",
    "Observability",
    "Architecture",
]

FONT = 16


def _demo_card(value, label, kind="") -> str:
    return (
        f'<div class="demo-card {kind}"><div class="val">{value}</div>'
        f'<div class="lbl">{label}</div></div>'
    )


def _section_heading(idx: int, title: str) -> None:
    st.markdown(
        f'<div class="demo-section-kicker">Section {idx} of {len(DEMO_SECTIONS)}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="demo-section-title">{title}</div>', unsafe_allow_html=True)


def _demo_exec_overview(df, s):
    _section_heading(1, "Executive Overview")
    st.markdown(
        '<p class="demo-note">A single controlled study: two models, two prompt styles, '
        'repeated and fully instrumented. Every figure below is read live from the stored '
        'experiment results.</p>', unsafe_allow_html=True,
    )
    runs = s["runs_per_combination"]
    row1 = st.columns(3)
    row1[0].markdown(_demo_card(s["total_executions"], "Experiment executions"), unsafe_allow_html=True)
    row1[1].markdown(_demo_card(s["total_experiments"], "Experiment combinations"), unsafe_allow_html=True)
    row1[2].markdown(_demo_card(runs, "Runs per combination"), unsafe_allow_html=True)
    st.space("small")
    row2 = st.columns(3)
    row2[0].markdown(_demo_card(s["total_traces"], "Langfuse traces"), unsafe_allow_html=True)
    row2[1].markdown(_demo_card(f"{s['app_success_rate']:.0%}", "Application success", "good"), unsafe_allow_html=True)
    row2[2].markdown(_demo_card(s["reasoning_extraction_refusals"], "Reasoning-extraction refusals", "warn"), unsafe_allow_html=True)
    st.markdown(
        '<p class="demo-note" style="margin-top:1rem;">'
        '<span class="demo-measured">Measured:</span> application success is tracked '
        'separately from API success &mdash; a successful HTTP call is not a completed task.</p>',
        unsafe_allow_html=True,
    )


def _demo_compatibility(df):
    _section_heading(2, "Model Compatibility")
    combo = dl.group_summary(df, "combination").sort_values("combination")
    meta = df.groupby("combination")["prompt_type"].first()
    combo["scenario"] = combo["combination"].map(ui.axis_label)
    combo["legacy"] = combo["final_success_rate"].where(combo["combination"].map(meta) == "legacy")
    combo["modern"] = combo["final_success_rate"].where(combo["combination"].map(meta) == "modern")
    option = ui.bar_option(
        combo,
        "scenario",
        [("legacy", "Legacy prompt", ui.BAD), ("modern", "Modern prompt", ui.GOOD)],
        percent=True,
        stack=True,
        font_size=FONT,
    )
    for item in option["series"]:
        item["label"]["position"] = "top"
    option["title"] = {
        "text": "Application success by combination (same prompt, different model)",
        "left": "center",
        "bottom": 0,
        "textStyle": {"fontSize": 18},
    }
    option["grid"]["bottom"] = 40
    st.echarts_chart(
        option,
        height=480,
        alt="Application success by combination; only the new model with the legacy prompt fails",
    )
    tbl = dl.combination_table(df).set_index("Experiment")
    broke = tbl[(tbl["Final success"] == tbl["Final success"].min())]
    if len(broke):
        row = broke.iloc[0]
        st.markdown(
            f'<p class="demo-note"><span class="demo-interp">Observed issue:</span> '
            f'the <b>{row["Model"]} model + {row["Prompt"]} prompt</b> combination dropped to '
            f'<b>{row["Final success"]:.0%}</b> success with <b>{int(row["Refusals"])}</b> refusals, '
            f'while the identical prompt succeeded on the other model. The prompt text never '
            f'changed &mdash; only the model did.</p>',
            unsafe_allow_html=True,
        )


def _demo_agent(df, s):
    _section_heading(3, "Agent Execution")
    tool_runs = df[df["tool_call_count"] > 0]
    first_rate = dl.rate(int(tool_runs["first_response_app_success"].sum()), len(tool_runs)) if len(tool_runs) else 0.0
    final_rate = dl.rate(int(tool_runs["app_success"].sum()), len(tool_runs)) if len(tool_runs) else 0.0
    cols = st.columns(3)
    cols[0].markdown(_demo_card(int(df["tool_call_count"].sum()), "Model tool calls"), unsafe_allow_html=True)
    cols[1].markdown(_demo_card(f"{s['tool_success_rate']:.0%}", "Calculator executions OK", "good"), unsafe_allow_html=True)
    cols[2].markdown(_demo_card(f"{s['runs_with_tools']}", "Runs that used the tool"), unsafe_allow_html=True)
    st.space("small")
    stages = pd.DataFrame(
        {
            "stage": ["First response", "Final (after tool runs)"],
            "first": [first_rate, None],
            "final": [None, final_rate],
        }
    )
    option = ui.bar_option(
        stages,
        "stage",
        [("first", "First response", ui.BAD), ("final", "Final (after tool runs)", ui.GOOD)],
        percent=True,
        stack=True,
        font_size=FONT,
    )
    for item in option["series"]:
        item["label"]["position"] = "top"
    option["legend"]["show"] = False
    st.echarts_chart(
        option,
        height=420,
        alt="First-response success is 0% for tool-using runs and final success after the tool runs is 100%",
    )
    st.markdown(
        '<p class="demo-note"><span class="demo-interp">Why this matters:</span> when the model '
        'answers with a <b>tool call</b>, that first response is a request to run the calculator, '
        'not a finished answer &mdash; so first-response success is 0%. Only after the tool executes '
        'and the conversation continues does the model deliver the correct result. A tool call is '
        'not a completed task.</p>',
        unsafe_allow_html=True,
    )


def _demo_observability(df, s):
    _section_heading(4, "Observability")
    multiturn = int((df["turns"] > 1).sum())
    cols = st.columns(4)
    cols[0].markdown(_demo_card(s["total_traces"], "Langfuse traces"), unsafe_allow_html=True)
    cols[1].markdown(_demo_card(multiturn, "Generation-rich multi-turn traces"), unsafe_allow_html=True)
    cols[2].markdown(_demo_card(int(df["tool_call_count"].sum()), "Tool spans"), unsafe_allow_html=True)
    cols[3].markdown(_demo_card(f"{s['avg_latency_s']:.2f}s" if s["avg_latency_s"] else "n/a", "Avg latency"), unsafe_allow_html=True)
    st.space("small")
    left, right = st.columns([3, 2])
    with left:
        tokens = df[df["api_success"]].groupby("combination")[["input_tokens", "output_tokens"]].mean()
        if not tokens.empty:
            tokens = tokens.reset_index()
            tokens["scenario"] = tokens["combination"].map(ui.axis_label)
            option = ui.bar_option(
                tokens.round(0),
                "scenario",
                [("input_tokens", "Input tokens", ui.ACCENT), ("output_tokens", "Output tokens", ui.GOOD)],
                font_size=FONT,
            )
            st.echarts_chart(
                option,
                height=420,
                alt="Average input and output tokens per scenario; the refused scenario has zero output tokens",
            )
    with right:
        st.markdown(
            f'<div class="demo-pill">{s["total_tokens"]:,} total tokens</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="demo-note">Each execution is one trace: a <b>generation span</b> per model '
            'turn and a <b>tool span</b> per calculator call, with token usage and latency. '
            'Only visible inputs and outputs are traced &mdash; never hidden reasoning.</p>',
            unsafe_allow_html=True,
        )
        traced = df[df["langfuse_trace_url"].notna()]
        if len(traced):
            url = str(traced["langfuse_trace_url"].iloc[0])
            st.link_button("Open a real Langfuse trace", url, icon=":material/open_in_new:", width="stretch")
            st.caption(
                f"{len(traced)} executions have a linked trace. Links open your local "
                "Langfuse instance, which must be running."
            )


def _demo_architecture():
    _section_heading(5, "Architecture")
    st.mermaid_chart(
        ui.MERMAID_DIAGRAM,
        alt="Architecture: dashboard, experiment runner, Anthropic API, tool loop, evaluator, storage and Langfuse tracing",
    )
    st.markdown(
        '<p class="demo-note">User &rarr; dashboard &rarr; runner &rarr; Anthropic API &rarr; '
        'tool loop &rarr; evaluator &rarr; storage, with Langfuse tracing alongside. '
        'The API path and the observability path are kept separate.</p>',
        unsafe_allow_html=True,
    )


df = ui.get_df()
st.markdown(DEMO_CSS, unsafe_allow_html=True)
st.markdown(
    """
    <div class="demo-hero">
      <h1>LLM Evaluation Lab</h1>
      <p class="sub">A practical lab for testing model compatibility, agent execution and LLM observability.</p>
      <p class="intro">Upgrading the model behind a prompt can silently break it: a request an
      older model happily answered may be refused by a newer one. This lab runs the same task
      through old and new models with a legacy (visible chain-of-thought) prompt and a modern
      (concise) prompt, executes a real tool-using agent loop, and traces everything &mdash; so
      the compatibility risk becomes measurable instead of surprising.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "demo_section" not in st.session_state:
    st.session_state["demo_section"] = 0
idx = st.session_state["demo_section"]
total = len(DEMO_SECTIONS)

st.progress((idx + 1) / total, text=f"Section {idx + 1} of {total}: {DEMO_SECTIONS[idx]}")

s = dl.executive_summary(df)
if idx == 0:
    _demo_exec_overview(df, s)
elif idx == 1:
    _demo_compatibility(df)
elif idx == 2:
    _demo_agent(df, s)
elif idx == 3:
    _demo_observability(df, s)
else:
    _demo_architecture()

st.divider()
nav_prev, nav_mid, nav_next = st.columns([1, 2, 1], vertical_alignment="center")
with nav_prev:
    if st.button("Previous", icon=":material/arrow_back:", disabled=idx == 0, width="stretch"):
        st.session_state["demo_section"] = max(0, idx - 1)
        st.rerun()
with nav_mid:
    st.markdown(f"**{idx + 1} / {total}**", text_alignment="center")
with nav_next:
    if st.button("Next", icon=":material/arrow_forward:", disabled=idx == total - 1,
                 width="stretch", type="primary"):
        st.session_state["demo_section"] = min(total - 1, idx + 1)
        st.rerun()
st.caption(f"All figures are read live from the stored {len(df)}-run dataset — nothing is hardcoded.")
