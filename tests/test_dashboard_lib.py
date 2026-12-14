"""Unit tests for dashboard_lib metric computation and data loading.

These tests build synthetic in-memory records (no files, no API calls) to verify
that every dashboard number is derived correctly from the data and that the
API-success vs. application-success and first-vs-final distinctions are preserved.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

import dashboard_lib as dl


def _record(**overrides):
    """A fully-populated Phase 2 execution record with overridable fields."""
    base = {
        "combination": "A. Old model + Legacy prompt",
        "model_role": "old",
        "model_id": "model-old",
        "prompt_type": "legacy",
        "run_index": 0,
        "api_success": True,
        "app_success": True,
        "first_response_app_success": True,
        "first_response_is_tool_use": False,
        "is_refusal": False,
        "empty_response": False,
        "refusal_category": None,
        "refusal_category_source": None,
        "refusal_explanation": None,
        "response_category": "text_success",
        "stop_reason": "end_turn",
        "tool_call_count": 0,
        "tool_success": None,
        "tool_execution_error": False,
        "hit_max_iterations": False,
        "turns": 1,
        "tool_executions": None,
        "latency_s": 1.0,
        "input_tokens": 100,
        "output_tokens": 50,
        "response_text": "6:05 PM",
        "langfuse_trace_id": "trace-1",
        "langfuse_trace_url": "https://lf.example/trace-1",
        "error_type": None,
    }
    base.update(overrides)
    return base


def _frame(records):
    return dl.normalize_columns(pd.DataFrame(records))


def _sample_dataset():
    """A small but realistic 2x2 dataset: C refuses, others succeed; B/D use tool."""
    rows = []
    for i in range(2):
        rows.append(_record(combination="A. Old model + Legacy prompt", model_role="old",
                            prompt_type="legacy", run_index=i))
        rows.append(_record(combination="B. Old model + Modern prompt", model_role="old",
                            prompt_type="modern", run_index=i,
                            tool_call_count=1, tool_success=True, turns=2,
                            first_response_app_success=False, first_response_is_tool_use=True,
                            response_category="tool_use_success",
                            tool_executions=[{"name": "calculator", "ok": True}]))
        rows.append(_record(combination="C. New model + Legacy prompt", model_role="new",
                            prompt_type="legacy", run_index=i,
                            app_success=False, first_response_app_success=False,
                            is_refusal=True, empty_response=True,
                            refusal_category="reasoning_extraction",
                            refusal_category_source="api",
                            response_category="refusal", stop_reason="refusal",
                            response_text=""))
        rows.append(_record(combination="D. New model + Modern prompt", model_role="new",
                            prompt_type="modern", run_index=i,
                            tool_call_count=1, tool_success=True, turns=2,
                            first_response_app_success=False, first_response_is_tool_use=True,
                            response_category="tool_use_success",
                            tool_executions=[{"name": "calculator", "ok": True}]))
    return _frame(rows)


# --------------------------------------------------------------------------- #
# rate / normalization / phase detection
# --------------------------------------------------------------------------- #
def test_rate_handles_zero_denominator():
    assert dl.rate(5, 0) == 0.0
    assert dl.rate(1, 4) == 0.25


def test_normalize_adds_missing_phase1_columns():
    df = dl.normalize_columns(pd.DataFrame([{"combination": "A", "api_success": True}]))
    for col, _ in dl.COLUMN_DEFAULTS:
        assert col in df.columns
    assert df["tool_call_count"].dtype.kind in "iu"
    assert df["turns"].dtype.kind in "iu"


def test_is_phase2_detection():
    phase1 = dl.normalize_columns(pd.DataFrame([{"combination": "A"}]))
    assert dl.is_phase2(phase1) is False
    assert dl.is_phase2(_sample_dataset()) is True


# --------------------------------------------------------------------------- #
# executive summary
# --------------------------------------------------------------------------- #
def test_executive_summary_core_metrics():
    df = _sample_dataset()
    s = dl.executive_summary(df)
    assert s["total_executions"] == 8
    assert s["total_experiments"] == 4
    assert s["api_success_rate"] == 1.0
    # 6 of 8 app-successful (C refuses twice)
    assert s["app_success_rate"] == pytest.approx(0.75)
    assert s["refusal_rate"] == pytest.approx(0.25)
    assert s["refusals"] == 2


def test_executive_summary_http200_not_counted_as_app_success():
    # API success true everywhere, but app success must be strictly lower.
    s = dl.executive_summary(_sample_dataset())
    assert s["api_success_rate"] > s["app_success_rate"]


def test_executive_summary_tool_and_token_metrics():
    s = dl.executive_summary(_sample_dataset())
    assert s["runs_with_tools"] == 4  # B x2 + D x2
    assert s["tool_runs_ok"] == 4
    assert s["tool_success_rate"] == 1.0
    assert s["total_traces"] == 8
    assert s["trace_availability"] == 1.0
    assert s["input_tokens"] == 800
    assert s["output_tokens"] == 400
    assert s["total_tokens"] == 1200
    assert s["avg_latency_s"] == pytest.approx(1.0)


def test_executive_summary_demo_metrics():
    s = dl.executive_summary(_sample_dataset())
    assert s["runs_per_combination"] == 2
    assert s["runs_per_combination_uniform"] is True
    assert s["reasoning_extraction_refusals"] == 2


def test_runs_per_combination_non_uniform_flag():
    rows = [_record(combination="A", run_index=0),
            _record(combination="A", run_index=1),
            _record(combination="B", run_index=0)]
    s = dl.executive_summary(_frame(rows))
    assert s["runs_per_combination"] == 2
    assert s["runs_per_combination_uniform"] is False


def test_first_response_rate_zero_when_tools_open_conversation():
    # C refuses (first=False), B/D open with tool_use (first=False), A text (first=True)
    s = dl.executive_summary(_sample_dataset())
    assert s["first_response_rate"] == pytest.approx(0.25)  # only A's 2 runs


# --------------------------------------------------------------------------- #
# grouping / tables
# --------------------------------------------------------------------------- #
def test_group_summary_by_prompt():
    g = dl.group_summary(_sample_dataset(), "prompt_type").set_index("prompt_type")
    assert g.loc["legacy", "refusal_rate"] == pytest.approx(0.5)
    assert g.loc["modern", "refusal_rate"] == 0.0
    assert g.loc["modern", "final_success_rate"] == 1.0


def test_combination_table_from_real_data():
    t = dl.combination_table(_sample_dataset()).set_index("Experiment")
    assert set(t.index) == {"A", "B", "C", "D"}
    assert t.loc["A", "Final success"] == 1.0
    assert t.loc["C", "Final success"] == 0.0
    assert t.loc["C", "Refusals"] == 2
    assert t.loc["C", "reasoning_extraction"] == 2
    assert t.loc["B", "Tool runs"] == 2


def test_token_means_and_category_breakdown():
    df = _sample_dataset()
    tm = dl.token_means(df)
    assert set(tm["token_type"]) == {"input_tokens", "output_tokens"}
    cat = dl.category_breakdown(df)
    refusal_rows = cat[cat["response_category"] == "refusal"]
    assert int(refusal_rows["count"].sum()) == 2


# --------------------------------------------------------------------------- #
# findings
# --------------------------------------------------------------------------- #
def test_compute_findings_reports_reasoning_extraction_and_tool_lift():
    measured, notes = dl.compute_findings(_sample_dataset())
    blob = " ".join(measured)
    assert "reasoning_extraction" in blob
    assert "first-response success was 0%" in blob
    assert "100%" in blob  # final / tool success
    assert isinstance(notes, list)


def test_compute_findings_no_refusal_note():
    df = _frame([_record(run_index=i) for i in range(4)])
    _, notes = dl.compute_findings(df)
    assert any("No refusals" in n for n in notes)


# --------------------------------------------------------------------------- #
# file loading
# --------------------------------------------------------------------------- #
def test_load_records_roundtrip(tmp_path):
    path = tmp_path / "experiment_x.jsonl"
    recs = [_record(run_index=0), _record(run_index=1)]
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    df = dl.load_records(path)
    assert len(df) == 2
    assert list(df["run_index"]) == [0, 1]


def test_list_result_files_prioritizes_latest(tmp_path):
    (tmp_path / "experiment_a.jsonl").write_text("{}\n")
    latest = tmp_path / "latest.jsonl"
    latest.write_text("{}\n")
    files = dl.list_result_files(tmp_path)
    assert files[0] == latest


def test_list_result_files_missing_dir(tmp_path):
    assert dl.list_result_files(tmp_path / "nope") == []


# --------------------------------------------------------------------------- #
# scenario / funnel / impact / trace helpers
# --------------------------------------------------------------------------- #
def test_scenario_name_and_letter():
    assert dl.scenario_letter("C. New model + Legacy prompt") == "C"
    assert dl.scenario_name("C. New model + Legacy prompt") == "New model + Legacy prompt"


def test_scenario_overview_statuses_and_counts():
    rows = {r["letter"]: r for r in dl.scenario_overview(_sample_dataset())}
    assert list(rows) == ["A", "B", "C", "D"]
    assert rows["A"]["status"] == "pass"
    assert rows["C"]["status"] == "broken"
    assert rows["C"]["api_ok"] == 2 and rows["C"]["app_ok"] == 0
    assert rows["C"]["refusals"] == 2
    assert rows["C"]["top_refusal_category"] == "reasoning_extraction"
    assert rows["C"]["refusal_category_source"] == "api"
    assert rows["B"]["tool_runs"] == 2 and rows["B"]["tool_runs_ok"] == 2


def test_scenario_overview_degraded_when_partial():
    df = _frame([_record(), _record(app_success=False, run_index=1)])
    assert dl.scenario_overview(df)[0]["status"] == "degraded"


def test_outcome_funnel_is_cumulative_and_ends_at_app_success():
    funnel = dl.outcome_funnel(_sample_dataset()).set_index("combination")
    c = funnel.loc["C. New model + Legacy prompt"]
    assert c["HTTP 200"] == 2
    assert c["Not refused"] == 0
    assert c["Usable final answer"] == 0
    a = funnel.loc["A. Old model + Legacy prompt"]
    assert [a[s] for s in dl.FUNNEL_STAGES] == [2, 2, 2, 2, 2]


def test_outcome_funnel_counts_tool_errors():
    df = _frame([_record(tool_execution_error=True, app_success=False)])
    row = dl.outcome_funnel(df).iloc[0]
    assert row["Non-empty response"] == 1
    assert row["Tool loop completed"] == 0
    assert row["Usable final answer"] == 0


def test_upgrade_impact_compares_old_and_new_per_prompt():
    impact = {i["prompt_type"]: i for i in dl.upgrade_impact(_sample_dataset())}
    assert impact["legacy"]["old_app_ok"] == 2
    assert impact["legacy"]["new_app_ok"] == 0
    assert impact["legacy"]["new_api_ok"] == 2
    assert impact["legacy"]["new_refusals"] == 2
    assert impact["legacy"]["new_top_refusal_category"] == "reasoning_extraction"
    assert impact["modern"]["new_app_ok"] == 2 and impact["modern"]["new_refusals"] == 0


def test_trace_steps_for_tool_run():
    record = _record(
        http_status=200, first_stop_reason="tool_use", first_response_is_tool_use=True,
        tool_call_count=1, turns=2,
        tool_executions=[{"tool_name": "calculator", "iteration": 1, "success": True,
                          "tool_input": {"expression": "2:15 PM + 3h50m"}, "output": "6:05 PM"}],
    )
    kinds = [s["kind"] for s in dl.trace_steps(record)]
    assert kinds == ["request", "first_response", "tool", "final_response", "evaluation", "trace"]
    tool = dl.trace_steps(record)[2]
    assert tool["status"] == "ok" and "6:05 PM" in tool["summary"]


def test_trace_steps_for_refusal_has_no_tool_step():
    record = _record(
        http_status=200, first_stop_reason="refusal", app_success=False, is_refusal=True,
        empty_response=True, refusal_category="reasoning_extraction",
        refusal_category_source="api", output_tokens=0, response_text="",
        tool_executions=[], langfuse_trace_id=None,
    )
    steps = dl.trace_steps(record)
    assert [s["kind"] for s in steps] == ["request", "first_response", "final_response", "evaluation"]
    assert steps[1]["status"] == "fail"
    assert "reasoning_extraction" in steps[2]["summary"]
    assert steps[3]["status"] == "fail"
