"""Shared, framework-agnostic helpers for the LLM Evaluation Lab dashboard.

These functions do the data loading and metric computation so the Streamlit app
stays thin and the numbers can be unit-tested. Nothing here imports Streamlit,
and nothing fabricates values: every metric is derived from the loaded records.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

# Default values for columns that may be absent in older (Phase 1) result files,
# so the dashboard renders historical data without crashing.
COLUMN_DEFAULTS: list[tuple[str, Any]] = [
    ("api_success", False),
    ("app_success", False),
    ("is_refusal", False),
    ("empty_response", False),
    ("latency_s", None),
    ("input_tokens", None),
    ("output_tokens", None),
    ("refusal_category", None),
    ("refusal_category_source", None),
    ("refusal_explanation", None),
    ("stop_reason", None),
    ("model_role", "unknown"),
    ("model_id", "unknown"),
    ("prompt_type", "unknown"),
    ("combination", "unknown"),
    ("response_text", None),
    # Phase 2+ columns.
    ("response_category", None),
    ("first_response_app_success", False),
    ("first_response_is_tool_use", False),
    ("tool_call_count", 0),
    ("tool_success", None),
    ("tool_execution_error", False),
    ("hit_max_iterations", False),
    ("turns", 1),
    ("tool_executions", None),
    ("langfuse_trace_id", None),
    ("langfuse_trace_url", None),
    ("error_type", None),
]

RATE_FORMAT = {
    "api_success_rate": "{:.0%}",
    "first_response_rate": "{:.0%}",
    "final_success_rate": "{:.0%}",
    "refusal_rate": "{:.0%}",
    "tool_use_rate": "{:.0%}",
    "avg_latency_s": "{:.2f}",
}


def rate(numerator: float, denominator: float) -> float:
    """Safe ratio that returns 0.0 for an empty denominator."""
    return (numerator / denominator) if denominator else 0.0


def list_result_files(results_dir: Path) -> list[Path]:
    """Return experiment JSONL files, newest first, with ``latest`` prioritized."""
    if not results_dir.exists():
        return []
    files = sorted(
        results_dir.glob("experiment_*.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    latest = results_dir / "latest.jsonl"
    if latest.exists():
        files = [latest] + files
    return files


def load_records(path: str | Path) -> pd.DataFrame:
    """Load a JSONL results file into a DataFrame (no Streamlit caching here)."""
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all expected columns exist and normalize numeric types."""
    df = df.copy()
    for col, default in COLUMN_DEFAULTS:
        if col not in df.columns:
            df[col] = default
    df["tool_call_count"] = (
        pd.to_numeric(df["tool_call_count"], errors="coerce").fillna(0).astype(int)
    )
    df["turns"] = pd.to_numeric(df["turns"], errors="coerce").fillna(1).astype(int)
    return df


def is_phase2(df: pd.DataFrame) -> bool:
    """True if the dataset carries Phase 2 fields (tool loop / categories)."""
    return bool(df["response_category"].notna().any())


def executive_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute the headline metrics for the Executive Summary page."""
    total = len(df)
    api_ok = int(df["api_success"].sum())
    app_ok = int(df["app_success"].sum())
    first_ok = int(df["first_response_app_success"].sum())
    refusals = int(df["is_refusal"].sum())
    empties = int(df["empty_response"].sum())
    runs_with_tools = int((df["tool_call_count"] > 0).sum())
    tool_runs_ok = int(((df["tool_call_count"] > 0) & (df["tool_success"] == True)).sum())  # noqa: E712
    tool_calls = int(df["tool_call_count"].sum())
    traces = int(df["langfuse_trace_id"].notna().sum())
    avg_latency = df.loc[df["api_success"], "latency_s"].dropna().mean()
    in_tok = int(pd.to_numeric(df["input_tokens"], errors="coerce").fillna(0).sum())
    out_tok = int(pd.to_numeric(df["output_tokens"], errors="coerce").fillna(0).sum())
    combos = int(df["combination"].nunique())
    re_refusals = int((df["refusal_category"] == "reasoning_extraction").sum())
    runs_per_combo = df.groupby("combination").size()
    return {
        "total_experiments": combos,
        "runs_per_combination": int(runs_per_combo.max()) if combos else 0,
        "runs_per_combination_uniform": bool(runs_per_combo.nunique() == 1) if combos else True,
        "reasoning_extraction_refusals": re_refusals,
        "total_executions": total,
        "api_success_rate": rate(api_ok, total),
        "app_success_rate": rate(app_ok, total),
        "first_response_rate": rate(first_ok, total),
        "refusal_rate": rate(refusals, total),
        "refusals": refusals,
        "empty_responses": empties,
        "runs_with_tools": runs_with_tools,
        "tool_calls": tool_calls,
        "tool_runs_ok": tool_runs_ok,
        "tool_success_rate": rate(tool_runs_ok, runs_with_tools),
        "total_traces": traces,
        "trace_availability": rate(traces, total),
        "avg_latency_s": float(avg_latency) if pd.notna(avg_latency) else None,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": in_tok + out_tok,
    }


def group_summary(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Summarize success/refusal/tool rates by a grouping column."""
    grouped = df.groupby(key).apply(
        lambda g: pd.Series(
            {
                "requests": len(g),
                "api_success_rate": rate(int(g["api_success"].sum()), len(g)),
                "first_response_rate": rate(int(g["first_response_app_success"].sum()), len(g)),
                "final_success_rate": rate(int(g["app_success"].sum()), len(g)),
                "refusal_rate": rate(int(g["is_refusal"].sum()), len(g)),
                "tool_use_rate": rate(int((g["tool_call_count"] > 0).sum()), len(g)),
                "avg_latency_s": g.loc[g["api_success"], "latency_s"].dropna().mean(),
            }
        ),
        include_groups=False,
    )
    return grouped.reset_index()


def combination_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build the A/B/C/D model-compatibility comparison table from real data."""
    rows: list[dict[str, Any]] = []
    for combination, g in df.groupby("combination"):
        n = len(g)
        refusals = int(g["is_refusal"].sum())
        rows.append(
            {
                "Experiment": str(combination).split(".")[0].strip(),
                "Combination": combination,
                "Model": str(g["model_role"].iloc[0]).capitalize(),
                "Prompt": str(g["prompt_type"].iloc[0]).capitalize(),
                "Runs": n,
                "Final success": rate(int(g["app_success"].sum()), n),
                "Refusals": refusals,
                "Refusal rate": rate(refusals, n),
                "reasoning_extraction": int((g["refusal_category"] == "reasoning_extraction").sum()),
                "Tool runs": int((g["tool_call_count"] > 0).sum()),
            }
        )
    out = pd.DataFrame(rows).sort_values("Experiment").reset_index(drop=True)
    return out


def token_means(df: pd.DataFrame) -> pd.DataFrame:
    """Average input/output tokens per combination (API-successful rows)."""
    return (
        df[df["api_success"]]
        .groupby("combination")[["input_tokens", "output_tokens"]]
        .mean()
        .reset_index()
        .melt(id_vars="combination", var_name="token_type", value_name="avg_tokens")
        .dropna(subset=["avg_tokens"])
    )


def category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Count of response categories per combination (Phase 2 data)."""
    return (
        df.dropna(subset=["response_category"])
        .groupby(["combination", "response_category"])
        .size()
        .reset_index(name="count")
    )


def compute_findings(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (measured_observations, notes) derived strictly from the data."""
    measured: list[str] = []
    notes: list[str] = []
    total = len(df)

    legacy = df[df["prompt_type"] == "legacy"]
    modern = df[df["prompt_type"] == "modern"]

    if len(legacy):
        measured.append(
            f"Legacy (visible chain-of-thought) prompts were refused "
            f"{rate(int(legacy['is_refusal'].sum()), len(legacy)):.0%} of the time "
            f"({int(legacy['is_refusal'].sum())}/{len(legacy)} runs)."
        )
    if len(modern):
        measured.append(
            f"Modern (concise) prompts were refused "
            f"{rate(int(modern['is_refusal'].sum()), len(modern)):.0%} of the time "
            f"({int(modern['is_refusal'].sum())}/{len(modern)} runs)."
        )

    re_refusals = int((df["refusal_category"] == "reasoning_extraction").sum())
    if re_refusals:
        measured.append(
            f"{re_refusals} refusal(s) were classified by the API as "
            "`reasoning_extraction` (the request to reproduce internal reasoning)."
        )

    for role in ["old", "new"]:
        subset = df[df["model_role"] == role]
        if len(subset):
            measured.append(
                f"The {role} model refused "
                f"{rate(int(subset['is_refusal'].sum()), len(subset)):.0%} of its runs."
            )

    if total:
        api_rate = rate(int(df["api_success"].sum()), total)
        app_rate = rate(int(df["app_success"].sum()), total)
        if api_rate > app_rate:
            measured.append(
                f"{api_rate:.0%} of calls succeeded at the API level but only "
                f"{app_rate:.0%} produced a usable final answer, so HTTP success "
                "overstates task success here."
            )

    tool_runs = df[df["tool_call_count"] > 0]
    if len(tool_runs):
        first_rate = rate(int(tool_runs["first_response_app_success"].sum()), len(tool_runs))
        final_rate = rate(int(tool_runs["app_success"].sum()), len(tool_runs))
        measured.append(
            f"Across the {len(tool_runs)} run(s) that used the calculator tool, "
            f"first-response success was {first_rate:.0%} and rose to {final_rate:.0%} "
            "after executing the tool and continuing the conversation."
        )
        tool_ok = int((tool_runs["tool_success"] == True).sum())  # noqa: E712
        measured.append(
            f"Tool execution succeeded in {tool_ok}/{len(tool_runs)} tool-using runs "
            f"({rate(tool_ok, len(tool_runs)):.0%})."
        )

    if int(df["tool_execution_error"].sum()):
        notes.append(
            f"{int(df['tool_execution_error'].sum())} run(s) had a local tool-execution "
            "error; these are distinct from model refusals and API errors."
        )
    if int(df["hit_max_iterations"].sum()):
        notes.append(
            f"{int(df['hit_max_iterations'].sum())} run(s) hit the tool-iteration limit "
            "without producing a final answer."
        )
    if bool((df["refusal_category_source"] == "inferred").any()):
        notes.append(
            "Some runs were flagged as refusals by text heuristics only "
            "(not an API-provided category); treat these as inferred, not authoritative."
        )
    if re_refusals == 0 and int(df["is_refusal"].sum()) == 0:
        notes.append("No refusals were observed in this run.")

    return measured, notes


# --------------------------------------------------------------------------- #
# Scenario, outcome and trace helpers used by the redesigned dashboard pages
# --------------------------------------------------------------------------- #
def scenario_letter(combination: str) -> str:
    """``"A. Old model + Legacy prompt"`` -> ``"A"``."""
    return str(combination).split(".")[0].strip()


def scenario_name(combination: str) -> str:
    """``"A. Old model + Legacy prompt"`` -> ``"Old model + Legacy prompt"``."""
    text = str(combination)
    return text.split(".", 1)[1].strip() if "." in text else text


def _count(mask: pd.Series) -> int:
    return int(mask.fillna(False).astype(bool).sum())


def scenario_overview(df: pd.DataFrame) -> list[dict[str, Any]]:
    """One measured summary per combination, ordered A, B, C, D.

    ``status`` is ``"pass"`` when every run produced a usable answer, ``"broken"``
    when none did, and ``"degraded"`` otherwise.
    """
    rows: list[dict[str, Any]] = []
    for combination, g in df.groupby("combination"):
        n = len(g)
        app_ok = _count(g["app_success"])
        categories = g["refusal_category"].dropna()
        correct = g["answer_correct"] if "answer_correct" in g.columns else pd.Series(dtype=bool)
        tool_runs = g[g["tool_call_count"] > 0]
        rows.append(
            {
                "combination": combination,
                "letter": scenario_letter(combination),
                "name": scenario_name(combination),
                "model_role": str(g["model_role"].iloc[0]),
                "model_id": str(g["model_id"].iloc[0]),
                "prompt_type": str(g["prompt_type"].iloc[0]),
                "runs": n,
                "api_ok": _count(g["api_success"]),
                "app_ok": app_ok,
                "app_success_rate": rate(app_ok, n),
                "refusals": _count(g["is_refusal"]),
                "top_refusal_category": (
                    str(categories.mode().iloc[0]) if len(categories) else None
                ),
                "refusal_category_source": (
                    str(g["refusal_category_source"].dropna().iloc[0])
                    if g["refusal_category_source"].notna().any()
                    else None
                ),
                "correct": _count(correct == True),  # noqa: E712
                "tool_runs": len(tool_runs),
                "tool_runs_ok": _count(tool_runs["tool_success"] == True),  # noqa: E712
                "avg_output_tokens": pd.to_numeric(g["output_tokens"], errors="coerce").mean(),
                "status": "pass" if app_ok == n else ("broken" if app_ok == 0 else "degraded"),
            }
        )
    return sorted(rows, key=lambda r: r["letter"])


# Each stage keeps the runs that passed every earlier stage, mirroring the
# evaluator's definition of application success.
FUNNEL_STAGES: list[str] = [
    "HTTP 200",
    "Not refused",
    "Non-empty response",
    "Tool loop completed",
    "Usable final answer",
]


def outcome_funnel(df: pd.DataFrame) -> pd.DataFrame:
    """Runs remaining after each success check, per combination (wide format)."""
    rows: list[dict[str, Any]] = []
    for combination, g in df.groupby("combination"):
        checks = [
            g["api_success"].fillna(False).astype(bool),
            ~g["is_refusal"].fillna(False).astype(bool),
            ~g["empty_response"].fillna(False).astype(bool),
            ~g["tool_execution_error"].fillna(False).astype(bool)
            & ~g["hit_max_iterations"].fillna(False).astype(bool),
            g["app_success"].fillna(False).astype(bool),
        ]
        remaining = pd.Series(True, index=g.index)
        row: dict[str, Any] = {"combination": combination, "runs": len(g)}
        for stage, check in zip(FUNNEL_STAGES, checks):
            remaining &= check
            row[stage] = int(remaining.sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("combination").reset_index(drop=True)


def upgrade_impact(df: pd.DataFrame) -> list[dict[str, Any]]:
    """For each prompt type, compare the old model with the new model."""
    out: list[dict[str, Any]] = []
    for prompt_type in sorted(df["prompt_type"].dropna().unique()):
        sub = df[df["prompt_type"] == prompt_type]
        old, new = sub[sub["model_role"] == "old"], sub[sub["model_role"] == "new"]
        if old.empty or new.empty:
            continue
        categories = new["refusal_category"].dropna()
        out.append(
            {
                "prompt_type": str(prompt_type),
                "old_model_id": str(old["model_id"].iloc[0]),
                "new_model_id": str(new["model_id"].iloc[0]),
                "old_runs": len(old),
                "new_runs": len(new),
                "old_app_ok": _count(old["app_success"]),
                "new_app_ok": _count(new["app_success"]),
                "new_api_ok": _count(new["api_success"]),
                "new_refusals": _count(new["is_refusal"]),
                "new_top_refusal_category": (
                    str(categories.mode().iloc[0]) if len(categories) else None
                ),
            }
        )
    return out


def _present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and pd.isna(value):
        return False
    return True


def trace_steps(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Ordered steps of one execution, built only from fields stored in the record.

    Each step has ``kind``, ``title``, ``status`` (``ok``, ``fail``, ``info``),
    ``summary`` and an optional ``detail`` mapping.
    """
    steps: list[dict[str, Any]] = [
        {
            "kind": "request",
            "title": "Request sent",
            "status": "info",
            "summary": (
                f"{record.get('model_id')} with the {record.get('prompt_type')} prompt "
                f"(run {record.get('run_index')})"
            ),
            "detail": {
                "combination": record.get("combination"),
                "request_id": record.get("request_id"),
                "timestamp": record.get("timestamp"),
            },
        }
    ]

    http_status = record.get("http_status")
    first_stop = record.get("first_stop_reason")
    if record.get("first_response_is_tool_use"):
        first_summary = "The model asked to run a tool instead of answering directly."
        first_status = "info"
    elif first_stop == "refusal":
        first_summary = "The model refused; no content blocks were returned."
        first_status = "fail"
    else:
        first_summary = f"The model stopped with `{first_stop}`."
        first_status = "ok" if record.get("first_response_app_success") else "info"
    steps.append(
        {
            "kind": "first_response",
            "title": (
                f"Model turn 1 (HTTP {int(http_status)})" if _present(http_status) else "Model turn 1"
            ),
            "status": first_status if record.get("api_success") else "fail",
            "summary": first_summary,
            "detail": {"first_stop_reason": first_stop},
        }
    )

    executions = record.get("tool_executions")
    if isinstance(executions, list):
        for item in executions:
            steps.append(
                {
                    "kind": "tool",
                    "title": f"Tool call: {item.get('tool_name')} (iteration {item.get('iteration')})",
                    "status": "ok" if item.get("success") else "fail",
                    "summary": (
                        f"Input `{item.get('tool_input')}` returned `{item.get('output')}`"
                        if item.get("success")
                        else f"Input `{item.get('tool_input')}` failed: {item.get('error')}"
                    ),
                    "detail": dict(item),
                }
            )

    if record.get("is_refusal"):
        final_summary = (
            f"Refusal, category `{record.get('refusal_category')}` "
            f"(source: {record.get('refusal_category_source')}). "
            f"{record.get('output_tokens')} output tokens."
        )
        final_status = "fail"
    elif record.get("empty_response"):
        final_summary = "The final response was empty."
        final_status = "fail"
    else:
        text = str(record.get("response_text") or "")
        final_summary = text if len(text) <= 160 else text[:157] + "..."
        final_status = "ok" if record.get("app_success") else "fail"
    steps.append(
        {
            "kind": "final_response",
            "title": f"Final response after {record.get('turns')} turn(s)",
            "status": final_status,
            "summary": final_summary,
            "detail": {
                "stop_reason": record.get("stop_reason"),
                "content_block_types": record.get("content_block_types"),
                "input_tokens": record.get("input_tokens"),
                "output_tokens": record.get("output_tokens"),
                "latency_s": record.get("latency_s"),
            },
        }
    )

    steps.append(
        {
            "kind": "evaluation",
            "title": "Evaluation",
            "status": "ok" if record.get("app_success") else "fail",
            "summary": (
                f"Category `{record.get('response_category')}`; application success: "
                f"{bool(record.get('app_success'))}; answer correct: {record.get('answer_correct')}"
            ),
            "detail": {
                "api_success": record.get("api_success"),
                "app_success": record.get("app_success"),
                "is_refusal": record.get("is_refusal"),
                "empty_response": record.get("empty_response"),
                "tool_execution_error": record.get("tool_execution_error"),
                "hit_max_iterations": record.get("hit_max_iterations"),
                "answer_correct": record.get("answer_correct"),
            },
        }
    )

    if _present(record.get("langfuse_trace_id")):
        steps.append(
            {
                "kind": "trace",
                "title": "Langfuse trace",
                "status": "info",
                "summary": f"Trace `{record.get('langfuse_trace_id')}`",
                "detail": {"langfuse_trace_url": record.get("langfuse_trace_url")},
            }
        )
    return steps
