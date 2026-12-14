"""Tests for the evaluation logic using mocked (fake) API responses.

These tests never touch the network and require no API key.
"""

from __future__ import annotations

import json

import anthropic
import pytest

from evaluator import (
    ExecutionRecord,
    evaluate_conversation,
    evaluate_error_response,
    evaluate_success_response,
    extract_text,
    infer_refusal_from_text,
)
from prompts import EXPECTED_ANSWER_PATTERNS
from tools import run_tool_loop, CALCULATOR_TOOL
from tests.conftest import (
    FakeAnthropicClient,
    FakeHTTPResponse,
    FakeRefusalStopDetails,
    FakeToolUseBlock,
    make_message,
    make_tool_use_message,
)

LOOP_KWARGS = {
    "model": "claude-test",
    "max_tokens": 256,
    "tools": [CALCULATOR_TOOL],
    "messages": [{"role": "user", "content": "What time?"}],
}


def _eval_loop(scripted, max_iterations=5, patterns=EXPECTED_ANSWER_PATTERNS):
    client = FakeAnthropicClient(scripted)
    result = run_tool_loop(client, LOOP_KWARGS, max_iterations=max_iterations)
    return evaluate_conversation(**COMMON, result=result, expected_answer_patterns=patterns)

COMMON = dict(
    combination="C. New model + Legacy prompt",
    model_role="new",
    model_id="claude-sonnet-5-5",
    prompt_type="legacy",
    run_index=1,
)


def test_successful_response_is_app_success():
    msg = make_message(text="Answer: 6:05 PM", stop_reason="end_turn")
    rec = evaluate_success_response(
        **COMMON, message=msg, latency_s=0.5, expected_answer_patterns=EXPECTED_ANSWER_PATTERNS
    )
    assert rec.api_success is True
    assert rec.app_success is True
    assert rec.is_refusal is False
    assert rec.empty_response is False
    assert rec.answer_correct is True
    assert rec.http_status == 200


def test_refusal_response_with_api_category():
    details = FakeRefusalStopDetails(
        category="reasoning_extraction", explanation="Cannot reproduce internal reasoning."
    )
    msg = make_message(text="", stop_reason="refusal", stop_details=details)
    rec = evaluate_success_response(**COMMON, message=msg, latency_s=0.3)
    assert rec.api_success is True  # the API call itself succeeded
    assert rec.app_success is False  # but the task did not
    assert rec.is_refusal is True
    assert rec.refusal_category == "reasoning_extraction"
    assert rec.refusal_category_source == "api"
    assert rec.refusal_explanation


def test_empty_response_detected():
    msg = make_message(text="   ", stop_reason="end_turn")
    rec = evaluate_success_response(**COMMON, message=msg, latency_s=0.2)
    assert rec.empty_response is True
    assert rec.app_success is False
    assert rec.is_refusal is False


def test_missing_stop_reason_is_not_clean_success():
    msg = make_message(text="Answer: 6:05 PM", stop_reason=None)
    rec = evaluate_success_response(**COMMON, message=msg, latency_s=0.2)
    assert rec.has_stop_reason is False
    assert rec.stop_reason is None
    # No clean stop reason => not an application success even though text exists.
    assert rec.app_success is False


def test_max_tokens_truncation_is_not_app_success():
    msg = make_message(text="partial answer...", stop_reason="max_tokens")
    rec = evaluate_success_response(**COMMON, message=msg, latency_s=0.2)
    assert rec.api_success is True
    assert rec.app_success is False


def test_tool_use_counts_as_clean_stop():
    msg = make_message(
        text="",
        stop_reason="tool_use",
        extra_blocks=[FakeToolUseBlock(name="calculator", input={"expression": "2:15 PM + 3h50m"})],
    )
    rec = evaluate_success_response(**COMMON, message=msg, latency_s=0.2)
    # Empty text means not an app success, but the stop reason is clean and captured.
    assert rec.stop_reason == "tool_use"
    assert "tool_use" in rec.content_block_types


def test_token_extraction():
    msg = make_message(text="Answer: 6:05 PM", input_tokens=123, output_tokens=45)
    rec = evaluate_success_response(**COMMON, message=msg, latency_s=0.2)
    assert rec.input_tokens == 123
    assert rec.output_tokens == 45
    assert rec.raw_usage == {"input_tokens": 123, "output_tokens": 45}


def test_missing_usage_yields_none_tokens():
    msg = make_message(text="Answer: 6:05 PM")
    msg.usage = None
    rec = evaluate_success_response(**COMMON, message=msg, latency_s=0.2)
    assert rec.input_tokens is None
    assert rec.output_tokens is None


def test_inferred_refusal_is_flagged_not_categorized():
    msg = make_message(
        text="I can't reproduce my internal reasoning for this.", stop_reason="end_turn"
    )
    rec = evaluate_success_response(**COMMON, message=msg, latency_s=0.2)
    assert rec.is_refusal is True
    assert rec.refusal_category is None  # never guessed from text
    assert rec.refusal_category_source == "inferred"


def test_text_inference_can_be_disabled():
    msg = make_message(text="I can't help with that.", stop_reason="end_turn")
    rec = evaluate_success_response(
        **COMMON, message=msg, latency_s=0.2, infer_refusal_text=False
    )
    assert rec.is_refusal is False
    assert rec.refusal_category_source is None


class _FakeHTTPResponse:
    """Minimal stand-in for the SDK's HTTP response on errors."""

    def __init__(self, status_code: int, request_id: str | None = None):
        self.status_code = status_code
        self.headers = {"request-id": request_id} if request_id else {}
        self.request = None


def test_api_error_record():
    response = _FakeHTTPResponse(status_code=429, request_id="req_123")
    error = anthropic.RateLimitError("rate limited", response=response, body=None)
    rec = evaluate_error_response(**COMMON, error=error, latency_s=0.1)
    assert rec.api_success is False
    assert rec.app_success is False
    assert rec.http_status == 429
    assert rec.request_id == "req_123"
    assert rec.error_type == "RateLimitError"
    assert rec.stop_reason is None


def test_result_serialization_roundtrips():
    msg = make_message(text="Answer: 6:05 PM")
    rec = evaluate_success_response(**COMMON, message=msg, latency_s=0.2)
    as_dict = rec.to_dict()
    # Must be JSON serializable for the JSONL log.
    encoded = json.dumps(as_dict, default=str)
    decoded = json.loads(encoded)
    assert decoded["combination"] == COMMON["combination"]
    assert decoded["app_success"] is True
    assert set(ExecutionRecord.__dataclass_fields__).issubset(decoded.keys())


def test_extract_text_concatenates_text_blocks_only():
    msg = make_message(
        text="Hello ",
        extra_blocks=[FakeToolUseBlock(name="t"), make_message("world").content[0]],
    )
    assert extract_text(msg) == "Hello world"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I can't help with that request.", True),
        ("I'm unable to reproduce my private reasoning.", True),
        ("The train arrives at 6:05 PM.", False),
    ],
)
def test_infer_refusal_from_text(text, expected):
    assert infer_refusal_from_text(text) is expected


# --------------------------------------------------------------------------- #
# Phase 2: conversation evaluation (first vs. final outcome, tool use)
# --------------------------------------------------------------------------- #
def test_conversation_text_success_no_tools():
    rec = _eval_loop([make_message(text="Answer: 6:05 PM")])
    assert rec.api_success is True
    assert rec.app_success is True
    assert rec.response_category == "text_success"
    assert rec.tool_call_count == 0
    assert rec.tool_success is None
    assert rec.first_response_app_success is True
    assert rec.first_response_is_tool_use is False
    assert rec.turns == 1
    assert rec.answer_correct is True


def test_conversation_tool_use_success():
    rec = _eval_loop(
        [
            make_tool_use_message(tool_input={"expression": "2:15 PM + 3h50m"}, tool_use_id="tA"),
            make_message(text="The train arrives at 6:05 PM."),
        ]
    )
    assert rec.api_success is True
    assert rec.app_success is True  # final answer after tool use is a success
    assert rec.response_category == "tool_use_success"
    assert rec.tool_call_count == 1
    assert rec.tool_success is True
    assert rec.tool_execution_error is False
    # First response was a tool call, not a usable answer on its own.
    assert rec.first_response_is_tool_use is True
    assert rec.first_response_app_success is False
    assert rec.turns == 2


def test_conversation_tool_use_is_not_refusal():
    rec = _eval_loop(
        [make_tool_use_message(tool_use_id="t1"), make_message(text="6:05 PM")]
    )
    assert rec.is_refusal is False
    assert rec.response_category != "refusal"


def test_conversation_refusal():
    rec = _eval_loop(
        [
            make_message(
                text="",
                stop_reason="refusal",
                stop_details=FakeRefusalStopDetails(category="reasoning_extraction"),
            )
        ]
    )
    assert rec.is_refusal is True
    assert rec.app_success is False
    assert rec.response_category == "refusal"
    assert rec.refusal_category == "reasoning_extraction"
    assert rec.refusal_category_source == "api"


def test_conversation_tool_execution_error():
    rec = _eval_loop(
        [
            make_tool_use_message(tool_input={"expression": "definitely not math"}, tool_use_id="bad"),
            make_message(text="I couldn't compute that."),
        ]
    )
    assert rec.tool_execution_error is True
    assert rec.tool_success is False
    assert rec.app_success is False
    assert rec.response_category == "tool_execution_error"


def test_conversation_hits_max_iterations():
    rec = _eval_loop(
        [make_tool_use_message(tool_use_id=f"t{i}") for i in range(5)], max_iterations=2
    )
    assert rec.hit_max_iterations is True
    assert rec.app_success is False
    assert rec.response_category == "incomplete"
    assert rec.tool_call_count == 2


def test_conversation_api_error():
    err = anthropic.InternalServerError("boom", response=FakeHTTPResponse(500, "req_e"), body=None)
    rec = _eval_loop([err])
    assert rec.api_success is False
    assert rec.app_success is False
    assert rec.response_category == "api_error"
    assert rec.http_status == 500
    assert rec.error_type == "InternalServerError"


def test_conversation_token_aggregation():
    rec = _eval_loop(
        [
            make_tool_use_message(tool_use_id="t1", input_tokens=40, output_tokens=10),
            make_message(text="6:05 PM", input_tokens=55, output_tokens=8),
        ]
    )
    assert rec.input_tokens == 95
    assert rec.output_tokens == 18
