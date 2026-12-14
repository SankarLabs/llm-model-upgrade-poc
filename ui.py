"""Shared Streamlit building blocks for the LLM Evaluation Lab pages.

Metric computation lives in ``dashboard_lib``; this module only arranges the
already-computed values on screen. Chart helpers build Apache ECharts options
that read from a dataframe in ``dataset.source``.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

import dashboard_lib as dl

GOOD = "#6FE29A"
BAD = "#FF7A90"
WARN = "#FFD27A"
ACCENT = "#7D8FF0"
NEUTRAL = "#93A0C4"
CYAN = "#5CC8E8"

STATUS_BADGE = {
    "pass": ":green-badge[:material/check_circle: Works]",
    "degraded": ":orange-badge[:material/warning: Degraded]",
    "broken": ":red-badge[:material/cancel: Broken]",
}
STATUS_TEXT = {"pass": "works", "degraded": "degraded", "broken": "broken"}

MERMAID_DIAGRAM = """
flowchart TD
    U["User"] --> D["Streamlit Dashboard<br/>(LLM Evaluation Lab)"]
    D --> R["Experiment Runner<br/>experiment.py"]
    R --> API["Anthropic Messages API"]
    API --> MR["Model Response<br/>(stop_reason, usage, stop_details)"]
    MR -->|stop_reason = tool_use| TL["Tool Execution Loop<br/>tools.run_tool_loop"]
    TL -->|tool_result| API
    MR -->|final / refusal| EV["Response Evaluator<br/>evaluator.py"]
    TL --> EV
    EV --> RS["Results Storage<br/>JSONL + CSV"]
    EV --> LF["Langfuse Tracing<br/>tracing.py"]
    RS --> D
    LF -.trace URL.-> D

    subgraph Trace["Langfuse trace (per execution)"]
      G1["generation span: model turn 1"]
      G2["generation span: model turn N"]
      T1["tool span: calculator"]
    end
    API -. generation .-> G1
    API -. generation .-> G2
    TL -. tool exec .-> T1
"""


# --------------------------------------------------------------------------- #
# Data access
# --------------------------------------------------------------------------- #
def get_df() -> pd.DataFrame:
    """The dataframe selected in the sidebar (set by ``app.py``)."""
    return st.session_state["df"]


def is_phase2() -> bool:
    return bool(st.session_state.get("phase2", True))


def axis_label(combination: str) -> str:
    """Two-line category label, e.g. ``"A\\nOld + Legacy"``."""
    name = dl.scenario_name(combination).replace(" model", "").replace(" prompt", "")
    return f"{dl.scenario_letter(combination)}\n{name}"


# --------------------------------------------------------------------------- #
# Page furniture
# --------------------------------------------------------------------------- #
def page_header(title: str, icon: str, subtitle: str) -> None:
    st.title(title, icon=icon, anchor=False)
    st.caption(subtitle)


def measured_note() -> None:
    st.caption(
        ":material/database: Every value on this page is computed from the loaded "
        "experiment results. Nothing is hardcoded."
    )


def scenario_card(row: dict[str, Any]) -> None:
    """Bordered card summarizing one model × prompt combination."""
    with st.container(border=True, height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.markdown(f"**{row['letter']} · {row['name']}**")
            st.space("stretch")
            st.markdown(STATUS_BADGE[row["status"]])
        st.caption(f"`{row['model_id']}` · {row['prompt_type']} prompt")
        with st.container(horizontal=True, gap="medium"):
            st.metric("Usable answers", f"{row['app_ok']}/{row['runs']}")
            st.metric("HTTP 200", f"{row['api_ok']}/{row['runs']}")
            st.metric("Refusals", row["refusals"])
        if row["refusals"]:
            st.markdown(
                f":red[:material/block: {row['refusals']} refusals, category "
                f"`{row['top_refusal_category']}` (source: {row['refusal_category_source']})]"
            )
        elif row["tool_runs"]:
            st.markdown(
                f":green[:material/calculate: Calculator used in {row['tool_runs']} runs, "
                f"{row['tool_runs_ok']} succeeded; {row['correct']} correct answers]"
            )


# --------------------------------------------------------------------------- #
# ECharts option builders
# --------------------------------------------------------------------------- #
def _value_axis(percent: bool, max_value: float | None = None) -> dict[str, Any]:
    axis: dict[str, Any] = {"type": "value"}
    if percent:
        axis.update({"min": 0, "max": 1, "axisLabel": {"formatter": "percent"}})
    elif max_value is not None:
        axis["max"] = max_value
    return axis


def bar_option(
    data: pd.DataFrame,
    category: str,
    series: list[tuple[str, str, str | None]],
    *,
    percent: bool = False,
    stack: bool = False,
    show_labels: bool = True,
    max_value: float | None = None,
    font_size: int | None = None,
) -> dict[str, Any]:
    """Grouped (or stacked) vertical bars.

    ``series`` is a list of ``(column, legend name, color or None)``.
    """
    columns = [category] + [col for col, _, _ in series]
    fmt = "percent" if percent else None
    option: dict[str, Any] = {
        "dataset": {"source": data[columns]},
        "legend": {"top": 0},
        "grid": {"top": 40, "left": 8, "right": 8, "bottom": 8, "containLabel": True},
        "tooltip": {"trigger": "axis", **({"valueFormatter": fmt} if fmt else {})},
        "xAxis": {"type": "category", "axisLabel": {"interval": 0}},
        "yAxis": _value_axis(percent, max_value),
        "series": [],
    }
    for col, name, color in series:
        item: dict[str, Any] = {
            "type": "bar",
            "name": name,
            "encode": {"x": category, "y": col},
            "barMaxWidth": 56,
        }
        if color:
            item["itemStyle"] = {"color": color}
        if stack:
            item["stack"] = "total"
        if show_labels:
            item["label"] = {
                "show": True,
                "position": "inside" if stack else "top",
                **({"formatter": fmt} if fmt else {}),
            }
        option["series"].append(item)
    if font_size:
        option["textStyle"] = {"fontSize": font_size}
        option["legend"]["textStyle"] = {"fontSize": font_size}
        option["xAxis"]["axisLabel"]["fontSize"] = font_size
        option["yAxis"].setdefault("axisLabel", {})["fontSize"] = font_size
        for item in option["series"]:
            if "label" in item:
                item["label"]["fontSize"] = font_size
    return option


def heatmap_option(data: pd.DataFrame, x: str, y: str, value: str) -> dict[str, Any]:
    """Model × prompt success matrix with the value printed in every cell."""
    return {
        "dataset": {"source": data[[x, y, value]]},
        "tooltip": {"valueFormatter": "percent"},
        "grid": {"top": 10, "left": 8, "right": 8, "bottom": 8, "containLabel": True},
        "xAxis": {"type": "category", "data": list(dict.fromkeys(data[x]))},
        "yAxis": {"type": "category", "data": list(dict.fromkeys(data[y]))},
        "visualMap": {
            "show": False,
            "min": 0,
            "max": 1,
            "dimension": 2,
            "inRange": {"color": ["#5A2433", "#6B5A2A", "#1F5A3C"]},
        },
        "series": [
            {
                "type": "heatmap",
                "encode": {"x": x, "y": y, "value": value},
                "label": {"show": True, "formatter": "percent", "fontSize": 22, "fontWeight": 700},
                "itemStyle": {"borderColor": "#0B1020", "borderWidth": 4},
            }
        ],
    }


def boxplot_option(stats: pd.DataFrame, category: str) -> dict[str, Any]:
    """Boxplot from precomputed ``min, q1, median, q3, max`` columns."""
    return {
        "tooltip": {"trigger": "item", "valueFormatter": "%.2f s"},
        "grid": {"top": 10, "left": 8, "right": 8, "bottom": 8, "containLabel": True},
        "xAxis": {"type": "category", "data": list(stats[category]), "axisLabel": {"interval": 0}},
        "yAxis": {"type": "value", "name": "seconds"},
        "series": [
            {
                "type": "boxplot",
                "name": "Latency",
                "data": [
                    [float(r["min"]), float(r["q1"]), float(r["median"]), float(r["q3"]), float(r["max"])]
                    for _, r in stats.iterrows()
                ],
                "itemStyle": {"color": "#1E2650", "borderColor": ACCENT},
            }
        ],
    }
