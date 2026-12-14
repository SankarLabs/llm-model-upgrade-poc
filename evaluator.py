"""Evaluation logic for Anthropic Messages API responses.

This module contains *no* network code. It turns a raw Anthropic ``Message``
(or an error) into a structured :class:`ExecutionRecord` that cleanly separates
two different notions of success:

* **API success** - the HTTP call completed and returned a well-formed message.
* **Application success** - the model actually produced a usable answer to the
  task (non-empty, not a refusal, and not truncated before finishing).

HTTP 200 is never treated as proof that the application-level task succeeded.
Refusal categories are read from the API's structured ``stop_details`` only;
any guess made from response text is explicitly flagged as inferred.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

# Stop reasons that indicate the model stopped of its own accord having finished.
_CLEAN_STOP_REASONS = {"end_turn", "stop_sequence", "tool_use"}
# Structured refusal categories defined by the Anthropic API.
KNOWN_REFUSAL_CATEGORIES = (
    "cyber",
    "bio",
    "frontier_llm",
    "reasoning_extraction",
    "general_harms",
    "cryptanalysis",
)

# Mutually-exclusive categories for the final outcome of an execution.
RESPONSE_CATEGORIES = (
    "api_error",            # the API call failed
    "refusal",              # model declined (API-classified or inferred)
    "tool_execution_error",  # a requested tool failed to execute locally
    "incomplete",           # stopped without finishing (e.g. max_tokens / max iterations)
    "empty_response",       # finished cleanly but produced no text
    "tool_use_success",     # produced a final answer using one or more tools
    "text_success",         # produced a final answer with no tools
)

# Heuristic phrases used *only* for the optional, clearly-flagged text inference.
_REFUSAL_TEXT_PATTERNS = (
    re.compile(r"\bI can'?t (?:help|assist|provide|share|reproduce)\b", re.I),
    re.compile(r"\bI'?m (?:unable|not able) to\b", re.I),
    re.compile(r"\bI (?:won'?t|cannot) (?:share|reveal|reproduce|expose)\b", re.I),
    re.compile(r"\b(?:internal|private) reasoning\b", re.I),
)


@dataclass
class ExecutionRecord:
    """A single experiment execution, fully evaluated and ready to serialize."""

    # Identity / configuration ------------------------------------------------
    combination: str
    model_role: str  # "old" | "new"
    model_id: str
    prompt_type: str  # "legacy" | "modern"
    run_index: int
    timestamp: str

    # API-level outcome -------------------------------------------------------
    api_success: bool
    http_status: Optional[int] = None
    request_id: Optional[str] = None
    latency_s: Optional[float] = None

    # Application-level outcome ----------------------------------------------
    app_success: bool = False
    empty_response: bool = False
    is_refusal: bool = False
    refusal_category: Optional[str] = None
    refusal_category_source: Optional[str] = None  # "api" | "inferred" | None
    refusal_explanation: Optional[str] = None
    answer_correct: Optional[bool] = None
    contains_thinking_tags: Optional[bool] = None

    # Response metadata -------------------------------------------------------
    stop_reason: Optional[str] = None
    has_stop_reason: bool = False
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    response_text: Optional[str] = None
    content_block_types: list[str] = field(default_factory=list)

    # Phase 2: conversation / tool-use outcome --------------------------------
    # The category of the final outcome; see ``ResponseCategory``.
    response_category: Optional[str] = None
    # First-response outcome (before any tool execution).
    first_stop_reason: Optional[str] = None
    first_response_app_success: bool = False
    first_response_is_tool_use: bool = False
    # Final outcome after the tool loop (``app_success`` above is the final value).
    turns: int = 1
    tool_iterations: int = 0
    hit_max_iterations: bool = False
    tool_call_count: int = 0
    tool_success: Optional[bool] = None  # None when no tools were invoked
    tool_execution_error: bool = False
    tool_executions: list[dict[str, Any]] = field(default_factory=list)

    # Observability references ------------------------------------------------
    langfuse_trace_id: Optional[str] = None
    langfuse_trace_url: Optional[str] = None

    # Error details -----------------------------------------------------------
    error_type: Optional[str] = None
    error_message: Optional[str] = None

    # Raw metadata preserved for later investigation -------------------------
    raw_usage: Optional[dict[str, Any]] = None
    raw_stop_details: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict of this record."""
        return asdict(self)


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def extract_text(message: Any) -> str:
    """Concatenate the text of all ``text`` content blocks in a message."""
    parts: list[str] = []
    for block in getattr(message, "content", None) or []:
        if getattr(block, "type", None) == "text":
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
    return "".join(parts)


def _content_block_types(message: Any) -> list[str]:
    return [getattr(b, "type", "unknown") for b in (getattr(message, "content", None) or [])]


def _model_dump(obj: Any) -> Optional[dict[str, Any]]:
    """Best-effort conversion of an SDK model to a plain dict."""
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump(mode="json")
        except Exception:  # pragma: no cover - defensive
            return None
    if isinstance(obj, dict):
        return obj
    return None


def infer_refusal_from_text(text: str) -> bool:
    """Heuristically guess whether ``text`` reads like a refusal.

    This is a best-effort signal only and must always be reported as an
    ``inferred`` classification; it is never used to assign a policy category.
    """
    return any(pattern.search(text) for pattern in _REFUSAL_TEXT_PATTERNS)


def answer_is_correct(text: str, patterns: tuple[str, ...]) -> bool:
    """Return ``True`` if any expected-answer regex matches ``text``."""
    return any(re.search(p, text, re.I) for p in patterns)


def evaluate_success_response(
    *,
    combination: str,
    model_role: str,
    model_id: str,
    prompt_type: str,
    run_index: int,
    message: Any,
    latency_s: float,
    http_status: int = 200,
    request_id: Optional[str] = None,
    expected_answer_patterns: tuple[str, ...] = (),
    infer_refusal_text: bool = True,
) -> ExecutionRecord:
    """Build an :class:`ExecutionRecord` from a successful API response.

    Application success requires a non-empty response, no refusal, and a clean
    stop reason. A missing ``stop_reason`` is recorded and does *not* count as a
    clean finish.
    """
    text = extract_text(message)
    stop_reason = getattr(message, "stop_reason", None)
    usage = getattr(message, "usage", None)
    stop_details = getattr(message, "stop_details", None)

    empty_response = text.strip() == ""

    # Refusal detection: prefer the API's structured signals.
    is_refusal = stop_reason == "refusal"
    refusal_category: Optional[str] = None
    refusal_category_source: Optional[str] = None
    refusal_explanation: Optional[str] = None

    if stop_details is not None and getattr(stop_details, "type", None) == "refusal":
        is_refusal = True
        category = getattr(stop_details, "category", None)
        if category:
            refusal_category = category
            refusal_category_source = "api"
        refusal_explanation = getattr(stop_details, "explanation", None)

    # Optional, clearly-flagged text inference. Never sets a policy category.
    if not is_refusal and infer_refusal_text and not empty_response and infer_refusal_from_text(text):
        is_refusal = True
        refusal_category_source = "inferred"

    has_stop_reason = stop_reason is not None
    clean_stop = stop_reason in _CLEAN_STOP_REASONS

    app_success = bool(
        not empty_response and not is_refusal and clean_stop
    )

    answer_correct: Optional[bool] = None
    if expected_answer_patterns and not empty_response and not is_refusal:
        answer_correct = answer_is_correct(text, expected_answer_patterns)

    return ExecutionRecord(
        combination=combination,
        model_role=model_role,
        model_id=model_id,
        prompt_type=prompt_type,
        run_index=run_index,
        timestamp=_now_iso(),
        api_success=True,
        http_status=http_status,
        request_id=request_id,
        latency_s=round(latency_s, 4),
        app_success=app_success,
        empty_response=empty_response,
        is_refusal=is_refusal,
        refusal_category=refusal_category,
        refusal_category_source=refusal_category_source,
        refusal_explanation=refusal_explanation,
        answer_correct=answer_correct,
        contains_thinking_tags="<thinking>" in text.lower(),
        stop_reason=stop_reason,
        has_stop_reason=has_stop_reason,
        input_tokens=getattr(usage, "input_tokens", None) if usage else None,
        output_tokens=getattr(usage, "output_tokens", None) if usage else None,
        response_text=text,
        content_block_types=_content_block_types(message),
        raw_usage=_model_dump(usage),
        raw_stop_details=_model_dump(stop_details),
    )


def _detect_refusal(
    *, text: str, stop_reason: Optional[str], stop_details: Any, empty: bool, infer_text: bool
) -> tuple[bool, Optional[str], Optional[str], Optional[str]]:
    """Return (is_refusal, category, category_source, explanation)."""
    is_refusal = stop_reason == "refusal"
    category: Optional[str] = None
    category_source: Optional[str] = None
    explanation: Optional[str] = None

    if stop_details is not None and getattr(stop_details, "type", None) == "refusal":
        is_refusal = True
        cat = getattr(stop_details, "category", None)
        if cat:
            category = cat
            category_source = "api"
        explanation = getattr(stop_details, "explanation", None)

    if not is_refusal and infer_text and not empty and infer_refusal_from_text(text):
        is_refusal = True
        category_source = "inferred"

    return is_refusal, category, category_source, explanation


def evaluate_conversation(
    *,
    combination: str,
    model_role: str,
    model_id: str,
    prompt_type: str,
    run_index: int,
    result: Any,
    expected_answer_patterns: tuple[str, ...] = (),
    infer_refusal_text: bool = True,
) -> ExecutionRecord:
    """Evaluate a :class:`tools.ConversationResult` into an :class:`ExecutionRecord`.

    Separates the *first-response* outcome (before any tool execution) from the
    *final* outcome after the tool loop. A valid tool call is never counted as a
    refusal or an application failure; application success is judged on the final
    message once tools have run.
    """
    tool_executions = list(getattr(result, "tool_executions", []) or [])
    tool_dicts = [te.to_dict() if hasattr(te, "to_dict") else dict(te) for te in tool_executions]
    tool_call_count = len(tool_dicts)
    tool_success: Optional[bool] = None
    tool_execution_error = False
    if tool_call_count:
        tool_execution_error = any(not te.get("success", False) for te in tool_dicts)
        tool_success = not tool_execution_error

    turns = list(getattr(result, "turns", []) or [])
    first_message = turns[0].message if turns else None
    final_message = turns[-1].message if turns else None

    # First-response outcome (before any tool execution).
    first_stop_reason = getattr(first_message, "stop_reason", None) if first_message else None
    first_is_tool_use = first_stop_reason == "tool_use"
    first_text = extract_text(first_message) if first_message else ""
    first_app_success = bool(
        first_message is not None
        and first_stop_reason in _CLEAN_STOP_REASONS
        and first_stop_reason != "tool_use"
        and first_text.strip() != ""
    )

    error = getattr(result, "error", None)

    # --- API error path ---------------------------------------------------- #
    if error is not None and final_message is None:
        record = ExecutionRecord(
            combination=combination,
            model_role=model_role,
            model_id=model_id,
            prompt_type=prompt_type,
            run_index=run_index,
            timestamp=_now_iso(),
            api_success=False,
            http_status=getattr(result, "error_http_status", None) or getattr(error, "status_code", None),
            request_id=getattr(result, "error_request_id", None) or getattr(error, "request_id", None),
            latency_s=round(getattr(result, "total_latency_s", 0.0), 4),
            app_success=False,
            response_category="api_error",
            turns=len(turns),
            tool_iterations=getattr(result, "iterations", 0),
            tool_call_count=tool_call_count,
            tool_success=tool_success,
            tool_execution_error=tool_execution_error,
            tool_executions=tool_dicts,
            error_type=type(error).__name__,
            error_message=str(error),
        )
        return record

    # --- Success path (we have a final message) ---------------------------- #
    final_text = extract_text(final_message)
    final_stop_reason = getattr(final_message, "stop_reason", None)
    usage = getattr(final_message, "usage", None)
    stop_details = getattr(final_message, "stop_details", None)
    empty_response = final_text.strip() == ""

    is_refusal, refusal_category, refusal_category_source, refusal_explanation = _detect_refusal(
        text=final_text,
        stop_reason=final_stop_reason,
        stop_details=stop_details,
        empty=empty_response,
        infer_text=infer_refusal_text,
    )

    hit_max_iterations = bool(getattr(result, "hit_max_iterations", False))
    clean_stop = final_stop_reason in _CLEAN_STOP_REASONS and final_stop_reason != "tool_use"

    app_success = bool(
        not empty_response and not is_refusal and not tool_execution_error
        and not hit_max_iterations and clean_stop
    )

    # Determine the mutually-exclusive final category.
    if is_refusal:
        category = "refusal"
    elif tool_execution_error:
        category = "tool_execution_error"
    elif hit_max_iterations or not clean_stop:
        category = "incomplete"
    elif empty_response:
        category = "empty_response"
    elif tool_call_count:
        category = "tool_use_success"
    else:
        category = "text_success"

    answer_correct: Optional[bool] = None
    if expected_answer_patterns and not empty_response and not is_refusal:
        answer_correct = answer_is_correct(final_text, expected_answer_patterns)

    # Aggregate token usage across all turns when available.
    input_tokens = getattr(result, "total_input_tokens", None)
    output_tokens = getattr(result, "total_output_tokens", None)
    if input_tokens is None and usage is not None:
        input_tokens = getattr(usage, "input_tokens", None)
    if output_tokens is None and usage is not None:
        output_tokens = getattr(usage, "output_tokens", None)

    final_turn = turns[-1]
    return ExecutionRecord(
        combination=combination,
        model_role=model_role,
        model_id=model_id,
        prompt_type=prompt_type,
        run_index=run_index,
        timestamp=_now_iso(),
        api_success=True,
        http_status=getattr(final_turn, "http_status", 200),
        request_id=getattr(final_turn, "request_id", None),
        latency_s=round(getattr(result, "total_latency_s", final_turn.latency_s), 4),
        app_success=app_success,
        empty_response=empty_response,
        is_refusal=is_refusal,
        refusal_category=refusal_category,
        refusal_category_source=refusal_category_source,
        refusal_explanation=refusal_explanation,
        answer_correct=answer_correct,
        contains_thinking_tags="<thinking>" in final_text.lower(),
        stop_reason=final_stop_reason,
        has_stop_reason=final_stop_reason is not None,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        response_text=final_text,
        content_block_types=_content_block_types(final_message),
        response_category=category,
        first_stop_reason=first_stop_reason,
        first_response_app_success=first_app_success,
        first_response_is_tool_use=first_is_tool_use,
        turns=len(turns),
        tool_iterations=getattr(result, "iterations", len(turns)),
        hit_max_iterations=hit_max_iterations,
        tool_call_count=tool_call_count,
        tool_success=tool_success,
        tool_execution_error=tool_execution_error,
        tool_executions=tool_dicts,
        raw_usage=_model_dump(usage),
        raw_stop_details=_model_dump(stop_details),
    )


def evaluate_error_response(
    *,
    combination: str,
    model_role: str,
    model_id: str,
    prompt_type: str,
    run_index: int,
    error: BaseException,
    latency_s: float,
    http_status: Optional[int] = None,
    request_id: Optional[str] = None,
) -> ExecutionRecord:
    """Build an :class:`ExecutionRecord` from a failed API call."""
    return ExecutionRecord(
        combination=combination,
        model_role=model_role,
        model_id=model_id,
        prompt_type=prompt_type,
        run_index=run_index,
        timestamp=_now_iso(),
        api_success=False,
        http_status=http_status if http_status is not None else getattr(error, "status_code", None),
        request_id=request_id if request_id is not None else getattr(error, "request_id", None),
        latency_s=round(latency_s, 4),
        app_success=False,
        response_category="api_error",
        error_type=type(error).__name__,
        error_message=str(error),
    )
