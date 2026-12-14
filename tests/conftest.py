"""Shared test fakes that mimic the Anthropic SDK response objects.

No network access and no API key are required to run these tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class FakeTextBlock:
    text: str
    type: str = "text"

    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        return {"type": self.type, "text": self.text}


@dataclass
class FakeToolUseBlock:
    name: str
    input: dict[str, Any] = field(default_factory=dict)
    id: str = "toolu_1"
    type: str = "tool_use"

    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        return {"type": self.type, "name": self.name, "input": self.input, "id": self.id}


@dataclass
class FakeUsage:
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None

    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens}


@dataclass
class FakeRefusalStopDetails:
    category: Optional[str] = None
    explanation: Optional[str] = None
    type: str = "refusal"

    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        return {"type": self.type, "category": self.category, "explanation": self.explanation}


@dataclass
class FakeMessage:
    content: list[Any] = field(default_factory=list)
    stop_reason: Optional[str] = "end_turn"
    stop_details: Optional[FakeRefusalStopDetails] = None
    usage: Optional[FakeUsage] = None


class FakeHTTPResponse:
    """Minimal stand-in for the SDK's HTTP response on errors."""

    def __init__(self, status_code: int, request_id: Optional[str] = None):
        self.status_code = status_code
        self.headers = {"request-id": request_id} if request_id else {}
        self.request = None


class _FakeRawResponse:
    def __init__(self, message: Any, status_code: int, request_id: Optional[str]):
        self._message = message
        self.status_code = status_code
        self.request_id = request_id

    def parse(self) -> Any:
        return self._message


class _FakeWithRaw:
    def __init__(self, parent: "FakeMessages"):
        self._parent = parent

    def create(self, **kwargs: Any) -> _FakeRawResponse:
        return self._parent._create(**kwargs)


class FakeMessages:
    """Scriptable ``client.messages`` supporting ``with_raw_response.create``."""

    def __init__(self, scripted: list[Any]):
        self._scripted = list(scripted)
        self.calls: list[dict[str, Any]] = []
        self.with_raw_response = _FakeWithRaw(self)

    def _create(self, **kwargs: Any) -> _FakeRawResponse:
        self.calls.append(kwargs)
        if not self._scripted:
            raise AssertionError("FakeMessages ran out of scripted responses")
        item = self._scripted.pop(0)
        if isinstance(item, BaseException):
            raise item
        return _FakeRawResponse(item, status_code=200, request_id=f"req_{len(self.calls)}")


class FakeAnthropicClient:
    """Drives the tool loop with a scripted list of messages/exceptions."""

    def __init__(self, scripted: list[Any]):
        self.messages = FakeMessages(scripted)


def make_tool_use_message(
    *,
    tool_name: str = "calculator",
    tool_input: Optional[dict[str, Any]] = None,
    tool_use_id: str = "toolu_1",
    text: str = "",
    input_tokens: Optional[int] = 50,
    output_tokens: Optional[int] = 25,
) -> FakeMessage:
    """A message whose stop_reason is tool_use, containing a tool_use block."""
    blocks: list[Any] = []
    if text:
        blocks.append(FakeTextBlock(text=text))
    blocks.append(
        FakeToolUseBlock(
            name=tool_name, input=tool_input or {"expression": "2:15 PM + 3h50m"}, id=tool_use_id
        )
    )
    return FakeMessage(
        content=blocks,
        stop_reason="tool_use",
        usage=FakeUsage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def make_message(
    text: str = "Answer: 6:05 PM",
    *,
    stop_reason: Optional[str] = "end_turn",
    stop_details: Optional[FakeRefusalStopDetails] = None,
    input_tokens: Optional[int] = 42,
    output_tokens: Optional[int] = 17,
    extra_blocks: Optional[list[Any]] = None,
) -> FakeMessage:
    """Construct a fake message with a single text block (plus optional extras)."""
    blocks: list[Any] = [FakeTextBlock(text=text)] if text is not None else []
    if extra_blocks:
        blocks.extend(extra_blocks)
    return FakeMessage(
        content=blocks,
        stop_reason=stop_reason,
        stop_details=stop_details,
        usage=FakeUsage(input_tokens=input_tokens, output_tokens=output_tokens),
    )
