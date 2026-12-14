"""Local tool definitions and the Anthropic tool-use conversation loop.

This module is pure Anthropic + local computation. It contains no Langfuse and
no evaluation logic, so the API interaction stays cleanly separable:

* ``CALCULATOR_TOOL`` - the tool schema advertised to the model.
* ``calculate`` / ``execute_tool`` - local, offline execution of a tool call.
* ``run_tool_loop`` - drives a multi-turn Messages API conversation, executing
  any requested tools and feeding the results back until the model produces a
  final response or a maximum iteration limit is reached.

A valid tool call is a normal step in the conversation; it is never treated as a
refusal or failure here. Classification is left to ``evaluator.py``.
"""

from __future__ import annotations

import ast
import operator
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import anthropic

# --------------------------------------------------------------------------- #
# Tool schema
# --------------------------------------------------------------------------- #
CALCULATOR_TOOL: dict[str, Any] = {
    "name": "calculator",
    "description": (
        "Evaluate a simple arithmetic expression or a clock-time-plus-duration "
        "expression and return the result. Examples: '2 * (3 + 4)', "
        "'2:15 PM + 3h50m', '09:00 - 45m'."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "The expression to evaluate, e.g. '2:15 PM + 3h50m'.",
            }
        },
        "required": ["expression"],
    },
}

TOOL_NAME = CALCULATOR_TOOL["name"]

# --------------------------------------------------------------------------- #
# Calculator implementation
# --------------------------------------------------------------------------- #
_ARITH_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
}

_TIME_RE = re.compile(r"(\d{1,2}):(\d{2})\s*(a\.?m\.?|p\.?m\.?)?", re.I)
# A negative lookahead (not \b) ends the unit so "3h50m" still parses the hours:
# after "h" the next char is a digit, where \b would fail.
_HOURS_RE = re.compile(r"(\d+)\s*(?:hours|hour|hrs|hr|h)(?![a-z])", re.I)
_MINUTES_RE = re.compile(r"(\d+)\s*(?:minutes|minute|mins|min|m)(?![a-z])", re.I)


class ToolExecutionError(ValueError):
    """Raised when a tool cannot execute the given input."""


def _safe_arithmetic(expression: str) -> float:
    """Evaluate a pure arithmetic expression via a restricted AST walk."""

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ToolExecutionError(f"Unsupported constant: {node.value!r}")
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITH_OPS:
            return _ARITH_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = _eval(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        raise ToolExecutionError("Expression contains unsupported syntax.")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolExecutionError(f"Could not parse expression: {expression!r}") from exc
    return _eval(tree)


def _format_clock(total_minutes: int) -> str:
    """Format minutes-since-midnight as 'H:MM AM/PM' (wrapping across days)."""
    total_minutes %= 24 * 60
    hour24, minute = divmod(total_minutes, 60)
    meridiem = "AM" if hour24 < 12 else "PM"
    hour12 = hour24 % 12 or 12
    return f"{hour12}:{minute:02d} {meridiem}"


def _try_time_arithmetic(expression: str) -> Optional[str]:
    """Compute clock-time +/- duration, or ``None`` if not a time expression."""
    time_match = _TIME_RE.search(expression)
    if not time_match:
        return None

    hour = int(time_match.group(1))
    minute = int(time_match.group(2))
    meridiem = (time_match.group(3) or "").lower().replace(".", "")
    if meridiem.startswith("p") and hour != 12:
        hour += 12
    elif meridiem.startswith("a") and hour == 12:
        hour = 0
    base_minutes = hour * 60 + minute

    # Remove the base time so its digits are not re-parsed as a duration.
    remainder = expression[: time_match.start()] + expression[time_match.end() :]

    hours = sum(int(m) for m in _HOURS_RE.findall(remainder))
    minutes = sum(int(m) for m in _MINUTES_RE.findall(remainder))
    duration = hours * 60 + minutes
    if duration == 0:
        # A bare time with no duration isn't an arithmetic request.
        return None

    sign = -1 if re.search(r"(?:^|[^\d])-\s*\d", remainder) or "minus" in remainder.lower() else 1
    return _format_clock(base_minutes + sign * duration)


def calculate(expression: str) -> str:
    """Evaluate ``expression`` and return a human-readable result string.

    Handles clock-time arithmetic (e.g. ``2:15 PM + 3h50m``) and plain
    arithmetic (e.g. ``2 * (3 + 4)``). Raises :class:`ToolExecutionError` for
    anything it cannot evaluate.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ToolExecutionError("Empty expression.")

    time_result = _try_time_arithmetic(expression)
    if time_result is not None:
        return time_result

    value = _safe_arithmetic(expression)
    if value.is_integer():
        return str(int(value))
    return str(round(value, 6))


@dataclass
class ToolExecution:
    """Record of a single local tool invocation."""

    tool_name: str
    tool_use_id: str
    tool_input: dict[str, Any]
    iteration: int
    success: bool
    output: Optional[str] = None
    error: Optional[str] = None
    latency_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "tool_use_id": self.tool_use_id,
            "tool_input": self.tool_input,
            "iteration": self.iteration,
            "success": self.success,
            "output": self.output,
            "error": self.error,
            "latency_s": round(self.latency_s, 4),
        }


def execute_tool(name: str, tool_input: dict[str, Any], iteration: int, tool_use_id: str) -> ToolExecution:
    """Execute a single tool call locally and capture the outcome."""
    start = time.perf_counter()
    if name != TOOL_NAME:
        return ToolExecution(
            tool_name=name,
            tool_use_id=tool_use_id,
            tool_input=tool_input,
            iteration=iteration,
            success=False,
            error=f"Unknown tool: {name!r}",
            latency_s=time.perf_counter() - start,
        )
    try:
        result = calculate(str(tool_input.get("expression", "")))
        return ToolExecution(
            tool_name=name,
            tool_use_id=tool_use_id,
            tool_input=tool_input,
            iteration=iteration,
            success=True,
            output=result,
            latency_s=time.perf_counter() - start,
        )
    except ToolExecutionError as exc:
        return ToolExecution(
            tool_name=name,
            tool_use_id=tool_use_id,
            tool_input=tool_input,
            iteration=iteration,
            success=False,
            error=str(exc),
            latency_s=time.perf_counter() - start,
        )


# --------------------------------------------------------------------------- #
# Conversation loop
# --------------------------------------------------------------------------- #
@dataclass
class Turn:
    """A single model response within the conversation."""

    message: Any
    latency_s: float
    http_status: Optional[int] = None
    request_id: Optional[str] = None


@dataclass
class ConversationResult:
    """The full outcome of a (possibly multi-turn) tool-use conversation."""

    turns: list[Turn] = field(default_factory=list)
    tool_executions: list[ToolExecution] = field(default_factory=list)
    iterations: int = 0
    hit_max_iterations: bool = False
    total_latency_s: float = 0.0
    error: Optional[BaseException] = None
    error_http_status: Optional[int] = None
    error_request_id: Optional[str] = None

    @property
    def first_message(self) -> Any:
        return self.turns[0].message if self.turns else None

    @property
    def final_message(self) -> Any:
        return self.turns[-1].message if self.turns else None

    @property
    def total_input_tokens(self) -> Optional[int]:
        return self._sum_tokens("input_tokens")

    @property
    def total_output_tokens(self) -> Optional[int]:
        return self._sum_tokens("output_tokens")

    def _sum_tokens(self, attr: str) -> Optional[int]:
        values = [
            getattr(t.message.usage, attr, None)
            for t in self.turns
            if getattr(t.message, "usage", None) is not None
        ]
        present = [v for v in values if v is not None]
        return sum(present) if present else None


def _tool_use_blocks(message: Any) -> list[Any]:
    return [b for b in (getattr(message, "content", None) or []) if getattr(b, "type", None) == "tool_use"]


def _create_message(client: anthropic.Anthropic, **kwargs: Any) -> Turn:
    """Make one Messages API call, capturing HTTP status and request ID."""
    start = time.perf_counter()
    raw = client.messages.with_raw_response.create(**kwargs)
    latency = time.perf_counter() - start
    message = raw.parse()
    return Turn(
        message=message,
        latency_s=latency,
        http_status=raw.status_code,
        request_id=raw.request_id,
    )


def run_tool_loop(
    client: anthropic.Anthropic,
    request_kwargs: dict[str, Any],
    *,
    max_iterations: int = 5,
) -> ConversationResult:
    """Drive a Messages API conversation, executing tools until a final answer.

    ``request_kwargs`` are the base arguments for ``messages.create`` (model,
    system, tools, etc.) with an initial ``messages`` list. On each turn, if the
    model stops with ``tool_use`` the requested tools are executed locally and
    their results are appended as a ``tool_result`` user message; the loop then
    continues. It stops when the model stops for any non-``tool_use`` reason or
    when ``max_iterations`` is reached.

    Network errors are captured on ``result.error`` and stop the loop; refusals
    are returned normally (never retried).
    """
    result = ConversationResult()
    messages: list[dict[str, Any]] = list(request_kwargs.get("messages", []))
    base_kwargs = {k: v for k, v in request_kwargs.items() if k != "messages"}

    for iteration in range(1, max_iterations + 1):
        result.iterations = iteration
        try:
            turn = _create_message(client, messages=messages, **base_kwargs)
        except anthropic.APIError as exc:
            result.error = exc
            result.error_http_status = getattr(exc, "status_code", None)
            result.error_request_id = getattr(exc, "request_id", None)
            break

        result.turns.append(turn)
        result.total_latency_s += turn.latency_s
        message = turn.message

        if getattr(message, "stop_reason", None) != "tool_use":
            # Final response (end_turn, refusal, max_tokens, etc.).
            break

        tool_blocks = _tool_use_blocks(message)
        if not tool_blocks:
            # Defensive: tool_use stop with no tool block; nothing to execute.
            break

        # Record the assistant turn, then execute each requested tool.
        messages.append({"role": "assistant", "content": message.content})
        tool_results: list[dict[str, Any]] = []
        for block in tool_blocks:
            execution = execute_tool(
                name=getattr(block, "name", ""),
                tool_input=dict(getattr(block, "input", {}) or {}),
                iteration=iteration,
                tool_use_id=getattr(block, "id", ""),
            )
            result.tool_executions.append(execution)
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": execution.tool_use_id,
                    "content": execution.output if execution.success else (execution.error or "error"),
                    "is_error": not execution.success,
                }
            )
        messages.append({"role": "user", "content": tool_results})
    else:
        # for-loop completed without break: the last turn still wanted a tool.
        if result.turns and getattr(result.final_message, "stop_reason", None) == "tool_use":
            result.hit_max_iterations = True

    return result
