"""Experiment runner for the LLM model-upgrade compatibility POC.

Runs four combinations of {old, new} model x {legacy, modern} prompt against the
Anthropic Messages API, captures real response metadata, and writes a JSONL log
of every execution plus a CSV summary.

Network/API concerns live here; all evaluation logic lives in ``evaluator.py``.
No results are ever fabricated: if credentials or models are missing, the runner
explains what is needed and exits without calling the API.
"""

from __future__ import annotations

import csv
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import anthropic

from config import ConfigError, Settings, load_settings, setup_logging
from evaluator import ExecutionRecord, evaluate_conversation
from experiments import build_request, TEMPLATES
from prompts import EXPECTED_ANSWER_PATTERNS, PROMPT_TYPES, PromptType, TEST_QUESTION
from tools import run_tool_loop
from tracing import Tracer, build_tracer

logger = logging.getLogger("experiment")

# Errors that are not worth retrying as part of a refusal investigation. We do
# NOT retry refusals; the SDK itself handles transient-network retries.
_FATAL_ERRORS = (anthropic.AuthenticationError, anthropic.PermissionDeniedError)


@dataclass(frozen=True)
class Combination:
    """One experiment cell: a model (by role) paired with a prompt style."""

    label: str
    model_role: str  # "old" | "new"
    model_id: str
    prompt_type: PromptType

    @property
    def combination_key(self) -> str:
        return f"{self.model_role}+{self.prompt_type}"


def build_combinations(settings: Settings) -> list[Combination]:
    """Create the four model x prompt combinations (A, B, C, D)."""
    assert settings.model_old and settings.model_new  # guarded by caller
    labels = {
        ("old", "legacy"): "A. Old model + Legacy prompt",
        ("old", "modern"): "B. Old model + Modern prompt",
        ("new", "legacy"): "C. New model + Legacy prompt",
        ("new", "modern"): "D. New model + Modern prompt",
    }
    roles = {"old": settings.model_old, "new": settings.model_new}
    combos: list[Combination] = []
    for role, model_id in roles.items():
        for prompt_type in PROMPT_TYPES:
            combos.append(
                Combination(
                    label=labels[(role, prompt_type)],
                    model_role=role,
                    model_id=model_id,
                    prompt_type=prompt_type,
                )
            )
    return combos


def verify_models(client: anthropic.Anthropic, model_ids: Iterable[str]) -> None:
    """Confirm each model ID is valid via the Models API.

    Raises :class:`ConfigError` if a model cannot be retrieved so that we never
    silently substitute a different model.
    """
    for model_id in sorted(set(model_ids)):
        try:
            model = client.models.retrieve(model_id)
        except anthropic.NotFoundError as exc:
            raise ConfigError(
                f"Model {model_id!r} was not found by the Anthropic API. "
                "Set MODEL_OLD / MODEL_NEW to valid model IDs."
            ) from exc
        logger.info(
            "model_verified",
            extra={"fields": {"model_id": model_id, "resolved_id": getattr(model, "id", None)}},
        )


def run_single(
    client: anthropic.Anthropic,
    combo: Combination,
    run_index: int,
    *,
    max_tokens: int,
    max_tool_iterations: int,
    tracer: Optional[Tracer] = None,
    question: str = TEST_QUESTION,
) -> ExecutionRecord:
    """Execute one experiment run (with tool loop) and return its evaluated record.

    The conversation is driven by ``run_tool_loop`` (pure Anthropic). Evaluation
    and optional Langfuse tracing are applied afterwards, keeping API calls,
    evaluation, and observability separated.
    """
    kwargs = build_request(
        combo.prompt_type,
        model_id=combo.model_id,
        max_tokens=max_tokens,
        question=question,
    )

    result = run_tool_loop(client, kwargs, max_iterations=max_tool_iterations)

    if result.error is not None and result.final_message is None:
        logger.warning(
            "api_error",
            extra={"fields": {
                "combination": combo.combination_key,
                "run_index": run_index,
                "status": result.error_http_status,
                "request_id": result.error_request_id,
                "error_type": type(result.error).__name__,
            }},
        )

    record = evaluate_conversation(
        combination=combo.label,
        model_role=combo.model_role,
        model_id=combo.model_id,
        prompt_type=combo.prompt_type,
        run_index=run_index,
        result=result,
        expected_answer_patterns=EXPECTED_ANSWER_PATTERNS,
    )

    if tracer is not None and tracer.enabled:
        prompt_version = TEMPLATES[combo.prompt_type].version
        trace_id, trace_url = tracer.trace_execution(
            record=record, result=result, prompt_version=prompt_version
        )
        record.langfuse_trace_id = trace_id
        record.langfuse_trace_url = trace_url

    return record


def run_experiment(
    settings: Settings,
    *,
    runs: Optional[int] = None,
    client: Optional[anthropic.Anthropic] = None,
    tracer: Optional[Tracer] = None,
    verify: bool = True,
) -> list[ExecutionRecord]:
    """Run every combination ``runs`` times and return all execution records."""
    missing = settings.missing_for_experiment()
    if missing:
        raise ConfigError(
            "Missing required configuration: "
            + ", ".join(missing)
            + ". Copy .env.example to .env and fill these in."
        )

    runs = runs if runs is not None else settings.experiment_runs
    if runs <= 0:
        raise ConfigError(f"runs must be positive, got {runs}")

    if client is None:
        client = anthropic.Anthropic(
            api_key=settings.api_key,
            max_retries=settings.sdk_max_retries,
            timeout=settings.request_timeout_s,
        )

    if tracer is None:
        tracer = build_tracer(settings)

    if verify:
        verify_models(client, [settings.model_old, settings.model_new])  # type: ignore[list-item]

    combinations = build_combinations(settings)
    records: list[ExecutionRecord] = []
    logger.info(
        "experiment_start",
        extra={"fields": {
            "combinations": len(combinations),
            "runs_each": runs,
            "max_tool_iterations": settings.max_tool_iterations,
            "langfuse_enabled": tracer.enabled,
        }},
    )

    try:
        for combo in combinations:
            for run_index in range(1, runs + 1):
                record = run_single(
                    client,
                    combo,
                    run_index,
                    max_tokens=settings.max_tokens,
                    max_tool_iterations=settings.max_tool_iterations,
                    tracer=tracer,
                )
                records.append(record)
                logger.info(
                    "run_complete",
                    extra={"fields": {
                        "combination": combo.combination_key,
                        "run_index": run_index,
                        "api_success": record.api_success,
                        "first_response_app_success": record.first_response_app_success,
                        "app_success": record.app_success,
                        "response_category": record.response_category,
                        "is_refusal": record.is_refusal,
                        "tool_call_count": record.tool_call_count,
                        "stop_reason": record.stop_reason,
                        "latency_s": record.latency_s,
                    }},
                )
                # Stop early on fatal auth/permission problems; repeating is pointless.
                if record.error_type in {e.__name__ for e in _FATAL_ERRORS}:
                    raise ConfigError(
                        f"Fatal API error ({record.error_type}): {record.error_message}. "
                        "Check ANTHROPIC_API_KEY and account permissions."
                    )
    finally:
        tracer.flush()

    logger.info("experiment_complete", extra={"fields": {"total_records": len(records)}})
    return records


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #

CSV_SUMMARY_COLUMNS = [
    "combination",
    "model_role",
    "model_id",
    "prompt_type",
    "runs",
    "api_success_rate",
    "first_response_success_rate",
    "final_app_success_rate",
    "refusal_rate",
    "empty_rate",
    "tool_use_rate",
    "total_tool_calls",
    "tool_success_rate",
    "tool_execution_errors",
    "avg_latency_s",
    "avg_input_tokens",
    "avg_output_tokens",
    "reasoning_extraction_refusals",
]


def _run_id() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def save_jsonl(records: list[ExecutionRecord], path: Path) -> Path:
    """Write one JSON object per record to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record.to_dict(), default=str) + "\n")
    return path


def _mean(values: list[float]) -> Optional[float]:
    return round(sum(values) / len(values), 4) if values else None


def summarize(records: list[ExecutionRecord]) -> list[dict[str, Any]]:
    """Aggregate records into one summary row per combination."""
    groups: dict[str, list[ExecutionRecord]] = {}
    for record in records:
        groups.setdefault(record.combination, []).append(record)

    rows: list[dict[str, Any]] = []
    for combination, group in groups.items():
        n = len(group)
        api_ok = [r for r in group if r.api_success]
        latencies = [r.latency_s for r in group if r.latency_s is not None]
        in_tokens = [r.input_tokens for r in api_ok if r.input_tokens is not None]
        out_tokens = [r.output_tokens for r in api_ok if r.output_tokens is not None]
        runs_with_tools = [r for r in group if r.tool_call_count > 0]
        total_tool_calls = sum(r.tool_call_count for r in group)
        rows.append(
            {
                "combination": combination,
                "model_role": group[0].model_role,
                "model_id": group[0].model_id,
                "prompt_type": group[0].prompt_type,
                "runs": n,
                "api_success_rate": round(len(api_ok) / n, 4) if n else None,
                "first_response_success_rate": (
                    round(sum(r.first_response_app_success for r in group) / n, 4) if n else None
                ),
                "final_app_success_rate": (
                    round(sum(r.app_success for r in group) / n, 4) if n else None
                ),
                "refusal_rate": round(sum(r.is_refusal for r in group) / n, 4) if n else None,
                "empty_rate": round(sum(r.empty_response for r in group) / n, 4) if n else None,
                "tool_use_rate": round(len(runs_with_tools) / n, 4) if n else None,
                "total_tool_calls": total_tool_calls,
                "tool_success_rate": (
                    round(sum(1 for r in runs_with_tools if r.tool_success) / len(runs_with_tools), 4)
                    if runs_with_tools
                    else None
                ),
                "tool_execution_errors": sum(1 for r in group if r.tool_execution_error),
                "avg_latency_s": _mean(latencies),
                "avg_input_tokens": _mean([float(t) for t in in_tokens]),
                "avg_output_tokens": _mean([float(t) for t in out_tokens]),
                "reasoning_extraction_refusals": sum(
                    1 for r in group if r.refusal_category == "reasoning_extraction"
                ),
            }
        )
    rows.sort(key=lambda row: row["combination"])
    return rows


def save_csv_summary(records: list[ExecutionRecord], path: Path) -> Path:
    """Write the per-combination summary to ``path`` as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = summarize(records)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def persist_results(records: list[ExecutionRecord], results_dir: Path) -> tuple[Path, Path]:
    """Save JSONL + CSV for this run and update the ``latest`` convenience copies."""
    run_id = _run_id()
    jsonl_path = save_jsonl(records, results_dir / f"experiment_{run_id}.jsonl")
    csv_path = save_csv_summary(records, results_dir / f"summary_{run_id}.csv")
    # Stable paths the dashboard can always find.
    save_jsonl(records, results_dir / "latest.jsonl")
    save_csv_summary(records, results_dir / "latest_summary.csv")
    return jsonl_path, csv_path


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point. Returns a process exit code."""
    import argparse

    setup_logging()
    parser = argparse.ArgumentParser(description="Run the LLM model-upgrade compatibility experiment.")
    parser.add_argument("--runs", type=int, default=None, help="Repetitions per combination.")
    parser.add_argument(
        "--no-verify", action="store_true", help="Skip verifying model IDs via the Models API."
    )
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
    except ConfigError as exc:
        logger.error("config_error", extra={"fields": {"detail": str(exc)}})
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    missing = settings.missing_for_experiment()
    if missing:
        print(
            "Cannot run the experiment. Missing configuration: "
            + ", ".join(missing)
            + "\n\nSet these up with:\n"
            "  cp .env.example .env\n"
            "  # then edit .env to add your ANTHROPIC_API_KEY, MODEL_OLD and MODEL_NEW\n",
            file=sys.stderr,
        )
        return 2

    try:
        records = run_experiment(settings, runs=args.runs, verify=not args.no_verify)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except anthropic.APIError as exc:
        logger.error("fatal_api_error", extra={"fields": {"error_type": type(exc).__name__}})
        print(f"Fatal API error: {type(exc).__name__}", file=sys.stderr)
        return 1

    jsonl_path, csv_path = persist_results(records, settings.results_dir)
    print(f"Saved {len(records)} executions.")
    print(f"  JSONL: {jsonl_path}")
    print(f"  CSV summary: {csv_path}")
    print("Open the dashboard with: streamlit run app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
