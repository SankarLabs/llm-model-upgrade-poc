"""Modern prompt experiment: concise answer with internal reasoning kept private.

The modern style permits tool usage. The shared ``calculator`` tool is advertised
with ``tool_choice=auto`` so the model *may* use it but is not forced to. Tool
calls are executed by the runner's tool-use loop (see ``tools.run_tool_loop``).
"""

from __future__ import annotations

from typing import Any

from prompts import MODERN_PROMPT, TEST_QUESTION
from tools import CALCULATOR_TOOL

TEMPLATE = MODERN_PROMPT

# Re-exported for backwards compatibility; the canonical definition is in tools.py
# so that every combination advertises an identical tool.
__all__ = ["TEMPLATE", "CALCULATOR_TOOL", "build_request"]


def build_request(
    *,
    model_id: str,
    max_tokens: int,
    question: str = TEST_QUESTION,
) -> dict[str, Any]:
    """Return ``messages.create`` kwargs for the modern concise-answer prompt."""
    return {
        "model": model_id,
        "max_tokens": max_tokens,
        "system": TEMPLATE.system,
        "tools": [CALCULATOR_TOOL],
        "tool_choice": {"type": "auto"},
        "messages": [
            {"role": "user", "content": TEMPLATE.render_user_message(question)},
        ],
    }
