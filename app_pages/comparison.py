"""Model and prompt comparison: old vs new model, legacy vs modern prompt."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import dashboard_lib as dl
import ui
from prompts import PROMPTS

df = ui.get_df()
scenarios = dl.scenario_overview(df)

ui.page_header(
    "Model and prompt comparison",
    ":material/compare_arrows:",
    "Four controlled combinations: {old, new} model × {legacy, modern} prompt, same question.",
)

# --------------------------------------------------------------------------- #
# Compare by model / prompt / scenario
# --------------------------------------------------------------------------- #
GROUPINGS = {
    "Model": ("model_role", "model"),
    "Prompt": ("prompt_type", "prompt"),
    "Scenario": ("combination", "scenario"),
}
view = st.segmented_control(
    "Compare by", list(GROUPINGS), default="Model", required=True, key="compare_by"
)
column, noun = GROUPINGS[view]
summary = dl.group_summary(df, column)
if column == "model_role":
    ids = df.groupby("model_role")["model_id"].first()
    summary = summary.set_index("model_role").loc[[r for r in ["old", "new"] if r in ids.index]].reset_index()

with st.grid(len(summary) if len(summary) <= 4 else 4, gap="medium"):
    for _, row in summary.iterrows():
        key = row[column]
        if column == "model_role":
            title = f"{str(key).capitalize()} model · `{ids[key]}`"
        elif column == "prompt_type":
            title = f"{str(key).capitalize()} prompt · {PROMPTS[key].name}" if key in PROMPTS else str(key)
        else:
            title = str(key)
        with st.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            with st.container(horizontal=True, gap="medium"):
                st.metric("Usable answers", f"{row['final_success_rate']:.0%}")
                st.metric("HTTP success", f"{row['api_success_rate']:.0%}")
                st.metric("Refusals", f"{row['refusal_rate']:.0%}")
                st.metric("Tool use", f"{row['tool_use_rate']:.0%}")
            st.caption(f"{int(row['requests'])} runs · average latency {row['avg_latency_s']:.2f} s")

# --------------------------------------------------------------------------- #
# Matrix + refusal spotlight
# --------------------------------------------------------------------------- #
matrix_col, spotlight_col = st.columns([2, 3], gap="large")
with matrix_col:
    st.subheader("Success matrix", anchor=False)
    st.caption("Share of runs with a usable final answer.")
    matrix = pd.DataFrame(
        {
            "prompt": [f"{r['prompt_type'].capitalize()} prompt" for r in scenarios],
            "model": [f"{r['model_role'].capitalize()} model" for r in scenarios],
            "success": [r["app_success_rate"] for r in scenarios],
        }
    )
    matrix = matrix.sort_values(["model", "prompt"], ascending=[False, True])
    st.echarts_chart(
        ui.heatmap_option(matrix, "prompt", "model", "success"),
        height=300,
        alt="Usable-answer rate for each model and prompt pairing; only new model with legacy prompt is 0%",
    )
    st.caption(
        " · ".join(
            f"{r['letter']}: {r['model_role']} + {r['prompt_type']} = "
            f"{r['app_ok']}/{r['runs']} ({ui.STATUS_TEXT[r['status']]})"
            for r in scenarios
        )
    )

failing = [r for r in scenarios if r["refusals"]]
with spotlight_col:
    st.subheader("Refusal spotlight", anchor=False)
    if not failing:
        st.success("No refusals in this run.", icon=":material/check_circle:")
    for r in failing:
        sample = df[(df["combination"] == r["combination"]) & df["is_refusal"]].iloc[0]
        with st.container(border=True):
            st.markdown(f"**{r['letter']} · {r['name']}** {ui.STATUS_BADGE[r['status']]}")
            st.table(
                {
                    "Model": f"`{r['model_id']}`",
                    "HTTP status": f"{int(sample['http_status'])} on {r['api_ok']}/{r['runs']} runs",
                    "stop_reason": f"`{sample['stop_reason']}`",
                    "Refusal category": f"`{sample['refusal_category']}` (source: {sample['refusal_category_source']})",
                    "Response": f"{'empty' if sample['empty_response'] else 'text'}, "
                                f"{sample['output_tokens']:.0f} output tokens",
                    "Usable answers": f"{r['app_ok']}/{r['runs']}",
                },
                border="horizontal",
                alt=f"Stored API outcome fields for scenario {r['letter']}",
            )
            if sample.get("refusal_explanation"):
                st.markdown("**Explanation returned by the API** (`stop_details.explanation`)")
                st.markdown(f"> {sample['refusal_explanation']}")
            prompt = PROMPTS.get(r["prompt_type"])
            if prompt:
                with st.expander(f"The {prompt.prompt_type} prompt that was sent", icon=":material/code:"):
                    st.markdown("**System**")
                    st.code(prompt.system, language="text", wrap_lines=True)
                    st.markdown("**User**")
                    st.code(prompt.render_user_message(), language="text", wrap_lines=True)

# --------------------------------------------------------------------------- #
# Why HTTP 200 is not success
# --------------------------------------------------------------------------- #
st.subheader("Why HTTP 200 does not mean success", anchor=False)
st.caption(
    "Runs remaining after each check the evaluator applies. A run counts as application "
    "success only if it passes all of them."
)
funnel = dl.outcome_funnel(df)
long = funnel.melt(id_vars=["combination", "runs"], value_vars=dl.FUNNEL_STAGES,
                   var_name="stage", value_name="remaining")
wide = long.pivot(index="stage", columns="combination", values="remaining").loc[dl.FUNNEL_STAGES]
wide.columns = [ui.axis_label(c).replace("\n", " · ") for c in wide.columns]
wide = wide.reset_index()
palette = {"A": ui.ACCENT, "B": ui.CYAN, "C": ui.BAD, "D": ui.GOOD}
st.echarts_chart(
    ui.bar_option(
        wide,
        "stage",
        [(c, c, palette.get(c[0])) for c in wide.columns[1:]],
        max_value=int(funnel["runs"].max()),
    ),
    height=360,
    alt="Runs remaining after each check; the new model with legacy prompt drops to zero at the refusal check",
)
with st.expander("Counts per check", icon=":material/table_rows:"):
    table = funnel.copy()
    table.insert(0, "Scenario", table.pop("combination"))
    st.dataframe(
        table.drop(columns=["runs"]),
        hide_index=True,
        column_config={
            stage: st.column_config.ProgressColumn(
                stage, min_value=0, max_value=int(funnel["runs"].max()), format="%d"
            )
            for stage in dl.FUNNEL_STAGES
        },
        alt="Runs remaining after each evaluation check, per scenario",
    )
    st.caption(
        "Application success requires a non-empty response, no refusal, a clean stop "
        "reason and no tool error (`evaluator.py`)."
    )

# --------------------------------------------------------------------------- #
# Detail tabs
# --------------------------------------------------------------------------- #
st.subheader("Details", anchor=False)
combo = dl.group_summary(df, "combination").sort_values("combination")
combo["scenario"] = combo["combination"].map(ui.axis_label)
tab_first, tab_latency, tab_tokens, tab_outcomes, tab_table = st.tabs(
    ["First vs final response", "Latency", "Tokens", "Outcome categories", "Summary table"]
)
with tab_first:
    st.echarts_chart(
        ui.bar_option(
            combo,
            "scenario",
            [("first_response_rate", "First response", ui.WARN),
             ("final_success_rate", "Final (after tools)", ui.GOOD)],
            percent=True,
        ),
        height=340,
        alt="First-response versus final success per scenario; tool-using runs succeed only after the tool runs",
    )
    st.info(
        "**Why first-response success can be 0% while final success is 100%:** when the "
        "model chooses to call the calculator tool, its *first* reply is a `tool_use` "
        "request, not a final answer, so it is correctly not counted as first-response "
        "success. After the tool runs and the conversation continues, the model returns "
        "a usable answer, which is the final success. This is expected agent behavior.",
        icon=":material/info:",
    )
with tab_latency:
    lat = df[df["api_success"] & df["latency_s"].notna()]
    if lat.empty:
        st.caption("No latency data available.")
    else:
        stats = (
            lat.groupby("combination")["latency_s"]
            .quantile([0, 0.25, 0.5, 0.75, 1])
            .unstack()
            .rename(columns={0: "min", 0.25: "q1", 0.5: "median", 0.75: "q3", 1: "max"})
            .reset_index()
        )
        stats["scenario"] = stats["combination"].map(ui.axis_label)
        st.echarts_chart(
            ui.boxplot_option(stats, "scenario"),
            height=340,
            alt="Latency distribution per scenario; the old model with the legacy prompt is the slowest",
        )
with tab_tokens:
    tokens = df[df["api_success"]].groupby("combination")[["input_tokens", "output_tokens"]].mean()
    tokens = tokens.reset_index()
    tokens["scenario"] = tokens["combination"].map(ui.axis_label)
    st.echarts_chart(
        ui.bar_option(
            tokens.round(0),
            "scenario",
            [("input_tokens", "Avg input tokens", ui.ACCENT),
             ("output_tokens", "Avg output tokens", ui.GOOD)],
        ),
        height=340,
        alt="Average input and output tokens per scenario; the refused scenario produced zero output tokens",
    )
with tab_outcomes:
    if ui.is_phase2():
        cat = dl.category_breakdown(df)
        wide_cat = cat.pivot(index="combination", columns="response_category", values="count")
        wide_cat = wide_cat.fillna(0).astype(int).reset_index()
        wide_cat["scenario"] = wide_cat["combination"].map(ui.axis_label)
        colors = {"tool_use_success": ui.GOOD, "text_success": ui.CYAN, "refusal": ui.BAD}
        cats = [c for c in wide_cat.columns if c not in ("combination", "scenario")]
        st.echarts_chart(
            ui.bar_option(wide_cat, "scenario", [(c, c, colors.get(c)) for c in cats], stack=True),
            height=340,
            alt="Outcome category counts per scenario; one scenario is entirely refusals",
        )
    else:
        st.caption("Outcome categories are only recorded in Phase 2 result files.")
with tab_table:
    st.dataframe(
        dl.group_summary(df, "combination"),
        hide_index=True,
        column_config={
            "combination": "Scenario",
            "requests": "Runs",
            "api_success_rate": st.column_config.NumberColumn("HTTP success", format="percent"),
            "first_response_rate": st.column_config.NumberColumn("First response", format="percent"),
            "final_success_rate": st.column_config.NumberColumn("Final success", format="percent"),
            "refusal_rate": st.column_config.NumberColumn("Refusal rate", format="percent"),
            "tool_use_rate": st.column_config.NumberColumn("Tool use", format="percent"),
            "avg_latency_s": st.column_config.NumberColumn("Avg latency (s)", format="%.2f"),
        },
        alt="Per-scenario rates for HTTP success, first and final success, refusals and tool use",
    )

ui.measured_note()
