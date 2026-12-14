"""Tests for the calculator tool and the Anthropic tool-use loop (mocked)."""

from __future__ import annotations

import anthropic
import pytest

from tools import (
    CALCULATOR_TOOL,
    ToolExecutionError,
    calculate,
    execute_tool,
    run_tool_loop,
)
from tests.conftest import (
    FakeAnthropicClient,
    FakeHTTPResponse,
    make_message,
    make_tool_use_message,
)

BASE_KWARGS = {
    "model": "claude-test",
    "max_tokens": 256,
    "tools": [CALCULATOR_TOOL],
    "messages": [{"role": "user", "content": "What time?"}],
}


# --------------------------------------------------------------------------- #
# Calculator
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "expression,expected",
    [
        ("2:15 PM + 3h50m", "6:05 PM"),
        ("2:15 PM + 3 hours and 50 minutes", "6:05 PM"),
        ("09:00 - 45m", "8:15 AM"),
        ("2 * (3 + 4)", "14"),
        ("100 / 4", "25"),
    ],
)
def test_calculate_valid(expression, expected):
    assert calculate(expression) == expected


@pytest.mark.parametrize("expression", ["", "hello world", "__import__('os')"])
def test_calculate_invalid(expression):
    with pytest.raises(ToolExecutionError):
        calculate(expression)


def test_execute_tool_success():
    result = execute_tool("calculator", {"expression": "2:15 PM + 3h50m"}, iteration=1, tool_use_id="t1")
    assert result.success is True
    assert result.output == "6:05 PM"
    assert result.error is None
    assert result.to_dict()["tool_use_id"] == "t1"


def test_execute_tool_unknown_tool():
    result = execute_tool("weather", {"city": "x"}, iteration=1, tool_use_id="t1")
    assert result.success is False
    assert "Unknown tool" in (result.error or "")


def test_execute_tool_bad_expression():
    result = execute_tool("calculator", {"expression": "not math"}, iteration=1, tool_use_id="t1")
    assert result.success is False
    assert result.error


# --------------------------------------------------------------------------- #
# Tool loop
# --------------------------------------------------------------------------- #
def test_loop_single_turn_no_tool():
    client = FakeAnthropicClient([make_message(text="The train arrives at 6:05 PM.")])
    result = run_tool_loop(client, BASE_KWARGS, max_iterations=5)
    assert result.error is None
    assert len(result.turns) == 1
    assert result.tool_executions == []
    assert result.iterations == 1
    assert result.hit_max_iterations is False
    assert len(client.messages.calls) == 1


def test_loop_executes_calculator_then_finishes():
    client = FakeAnthropicClient(
        [
            make_tool_use_message(tool_input={"expression": "2:15 PM + 3h50m"}, tool_use_id="tA"),
            make_message(text="The train arrives at 6:05 PM.", input_tokens=60, output_tokens=12),
        ]
    )
    result = run_tool_loop(client, BASE_KWARGS, max_iterations=5)

    assert result.error is None
    assert len(result.turns) == 2
    assert len(result.tool_executions) == 1
    te = result.tool_executions[0]
    assert te.success is True and te.output == "6:05 PM"

    # The second API call must include the tool_result for the tool_use id.
    second_call_messages = client.messages.calls[1]["messages"]
    tool_result = second_call_messages[-1]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["tool_use_id"] == "tA"
    assert tool_result["is_error"] is False
    # Token totals aggregate across turns.
    assert result.total_input_tokens == 50 + 60
    assert result.total_output_tokens == 25 + 12


def test_loop_multiple_tool_iterations():
    client = FakeAnthropicClient(
        [
            make_tool_use_message(tool_use_id="t1"),
            make_tool_use_message(tool_use_id="t2", tool_input={"expression": "6:05 PM - 0h"}),
            make_message(text="Final: 6:05 PM."),
        ]
    )
    result = run_tool_loop(client, BASE_KWARGS, max_iterations=5)
    assert len(result.tool_executions) == 2
    assert len(result.turns) == 3
    assert result.hit_max_iterations is False


def test_loop_respects_max_iterations():
    # Model always asks for a tool; the loop must stop at max_iterations.
    client = FakeAnthropicClient([make_tool_use_message(tool_use_id=f"t{i}") for i in range(10)])
    result = run_tool_loop(client, BASE_KWARGS, max_iterations=3)
    assert result.iterations == 3
    assert len(result.turns) == 3
    assert result.hit_max_iterations is True
    assert len(client.messages.calls) == 3


def test_loop_refusal_is_not_retried():
    from tests.conftest import FakeRefusalStopDetails

    refusal = make_message(
        text="",
        stop_reason="refusal",
        stop_details=FakeRefusalStopDetails(category="reasoning_extraction"),
    )
    client = FakeAnthropicClient([refusal])
    result = run_tool_loop(client, BASE_KWARGS, max_iterations=5)
    assert len(result.turns) == 1
    assert len(client.messages.calls) == 1  # no retry
    assert result.tool_executions == []


def test_loop_captures_api_error():
    error = anthropic.InternalServerError("boom", response=FakeHTTPResponse(500, "req_err"), body=None)
    client = FakeAnthropicClient([error])
    result = run_tool_loop(client, BASE_KWARGS, max_iterations=5)
    assert result.error is not None
    assert result.final_message is None
    assert result.error_http_status == 500
