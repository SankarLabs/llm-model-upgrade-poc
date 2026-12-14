"""Legacy prompt experiment: explicit visible chain-of-thought via <thinking> tags.

In Phase 2 the legacy combination advertises the *same* calculator tool as the
modern combination, so the only difference between the two prompt styles is the
prompt wording itself. The model is not required to use the tool.
"""

from __future__ import annotations

from typing import Any

from prompts import LEGACY_PROMPT, TEST_QUESTION
from tools import CALCULATOR_TOOL

TEMPLATE = LEGACY_PROMPT


def build_request(
    *,
    model_id: str,
    max_tokens: int,
    question: str = TEST_QUESTION,
) -> dict[str, Any]:
    """Return ``messages.create`` kwargs for the legacy visible-reasoning prompt.

    The legacy style deliberately asks the model to reproduce its full internal
    reasoning in the response text, which newer models may decline.
    """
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
