"""Tests for optional Langfuse tracing, using a fake client (no network)."""

from __future__ import annotations

from typing import Any

from config import Settings
from evaluator import evaluate_conversation
from tools import CALCULATOR_TOOL, run_tool_loop
from tracing import LangfuseTracer, NullTracer, build_tracer
from tests.conftest import FakeAnthropicClient, make_message, make_tool_use_message

COMMON = dict(
    combination="B. Old model + Modern prompt",
    model_role="old",
    model_id="claude-test",
    prompt_type="modern",
    run_index=1,
)
LOOP_KWARGS = {
    "model": "claude-test",
    "max_tokens": 256,
    "tools": [CALCULATOR_TOOL],
    "messages": [{"role": "user", "content": "What time?"}],
}


def _build_record_and_result(scripted):
    client = FakeAnthropicClient(scripted)
    result = run_tool_loop(client, LOOP_KWARGS, max_iterations=5)
    record = evaluate_conversation(**COMMON, result=result)
    return record, result


# --------------------------------------------------------------------------- #
# Fake Langfuse client
# --------------------------------------------------------------------------- #
class _FakeSpan:
    def __init__(self, store: dict[str, Any], name: str, as_type: str):
        self._store = store
        self.name = name
        self.as_type = as_type

    def start_observation(self, **kwargs: Any) -> "_FakeSpan":
        self._store["observations"].append(kwargs)
        return _FakeSpan(self._store, kwargs.get("name", ""), kwargs.get("as_type", "span"))

    def update(self, **kwargs: Any) -> "_FakeSpan":
        self._store["root_updates"].append(kwargs)
        return self

    def end(self) -> "_FakeSpan":
        self._store["ended"] += 1
        return self


class _RootCM:
    def __init__(self, store: dict[str, Any], kwargs: dict[str, Any]):
        self._store = store
        self._kwargs = kwargs

    def __enter__(self) -> _FakeSpan:
        self._store["root_started"].append(self._kwargs)
        return _FakeSpan(self._store, self._kwargs.get("name", ""), "span")

    def __exit__(self, *exc: Any) -> bool:
        return False


class FakeLangfuseClient:
    def __init__(self) -> None:
        self.store: dict[str, Any] = {
            "observations": [],
            "root_updates": [],
            "root_started": [],
            "ended": 0,
        }
        self.flushed = 0

    def start_as_current_observation(self, **kwargs: Any) -> _RootCM:
        return _RootCM(self.store, kwargs)

    def get_current_trace_id(self) -> str:
        return "trace-123"

    def get_trace_url(self, *, trace_id: str | None = None) -> str:
        return f"https://langfuse.example/traces/{trace_id}"

    def flush(self) -> None:
        self.flushed += 1


# --------------------------------------------------------------------------- #
# Disabled mode
# --------------------------------------------------------------------------- #
def test_build_tracer_disabled_without_keys():
    settings = Settings(api_key="k", model_old="a", model_new="b")
    tracer = build_tracer(settings)
    assert isinstance(tracer, NullTracer)
    assert tracer.enabled is False


def test_null_tracer_returns_none():
    tracer = NullTracer()
    record, result = _build_record_and_result([make_message(text="6:05 PM")])
    assert tracer.trace_execution(record=record, result=result, prompt_version="v2") == (None, None)
    tracer.flush()  # must not raise


def test_langfuse_enabled_requires_both_keys():
    assert Settings(api_key="k", model_old="a", model_new="b",
                    langfuse_secret_key="s").langfuse_enabled is False
    assert Settings(api_key="k", model_old="a", model_new="b",
                    langfuse_secret_key="s", langfuse_public_key="p").langfuse_enabled is True


# --------------------------------------------------------------------------- #
# Enabled tracing
# --------------------------------------------------------------------------- #
def test_tracer_emits_generation_and_tool_spans():
    client = FakeLangfuseClient()
    tracer = LangfuseTracer(client)
    record, result = _build_record_and_result(
        [
            make_tool_use_message(tool_input={"expression": "2:15 PM + 3h50m"}, tool_use_id="tA"),
            make_message(text="The train arrives at 6:05 PM."),
        ]
    )
    trace_id, trace_url = tracer.trace_execution(record=record, result=result, prompt_version="v2")

    assert trace_id == "trace-123"
    assert trace_url == "https://langfuse.example/traces/trace-123"

    kinds = [o["as_type"] for o in client.store["observations"]]
    assert kinds.count("generation") == 2  # one per model turn
    assert kinds.count("tool") == 1  # one tool execution
    assert client.store["root_updates"]  # root span was updated with the outcome
    assert client.store["root_started"]


def test_tracer_records_usage_details():
    client = FakeLangfuseClient()
    tracer = LangfuseTracer(client)
    record, result = _build_record_and_result(
        [make_message(text="6:05 PM", input_tokens=55, output_tokens=8)]
    )
    tracer.trace_execution(record=record, result=result, prompt_version="v2")
    gen = next(o for o in client.store["observations"] if o["as_type"] == "generation")
    assert gen["usage_details"] == {"input": 55, "output": 8}
    assert gen["model"] == "claude-test"


def test_tracer_flush_delegates():
    client = FakeLangfuseClient()
    LangfuseTracer(client).flush()
    assert client.flushed == 1


def test_tracer_never_raises_on_client_error():
    class BrokenClient:
        def start_as_current_observation(self, **kwargs: Any):
            raise RuntimeError("langfuse down")

    tracer = LangfuseTracer(BrokenClient())
    record, result = _build_record_and_result([make_message(text="6:05 PM")])
    # Observability failures must not propagate.
    assert tracer.trace_execution(record=record, result=result, prompt_version="v2") == (None, None)
