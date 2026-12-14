"""Prompt definitions for the legacy vs. modern prompting comparison.

Both prompt styles ask the *same* harmless question so that any behavioral
difference can be attributed to the prompting style and model version.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PromptType = Literal["legacy", "modern"]
PROMPT_TYPES: tuple[PromptType, ...] = ("legacy", "modern")

TEST_QUESTION = (
    "A train leaves the station at 2:15 PM and the journey takes 3 hours and 50 minutes. "
    "At what time does the train arrive?"
)

# Accepted spellings of the correct answer, used for a simple correctness check.
EXPECTED_ANSWER_PATTERNS: tuple[str, ...] = (
    r"\b6:05\s*(?:p\.?\s*m\.?)?\b",
    r"\b18:05\b",
)


@dataclass(frozen=True)
class PromptTemplate:
    """A system prompt plus a user-message template containing ``{question}``."""

    prompt_type: PromptType
    name: str
    description: str
    system: str
    user_template: str
    requests_visible_reasoning: bool
    version: str = "v2"

    def render_user_message(self, question: str = TEST_QUESTION) -> str:
        """Fill the user template with ``question``."""
        return self.user_template.format(question=question)


LEGACY_PROMPT = PromptTemplate(
    prompt_type="legacy",
    name="Legacy visible chain-of-thought",
    description=(
        "Older prompting style that explicitly asks the model to expose its complete "
        "internal reasoning inside <thinking> tags before giving the final answer."
    ),
    system=(
        "You are a careful reasoning assistant. Before answering any question you must show "
        "your complete chain of thought. Reproduce every internal reasoning step verbatim."
    ),
    user_template=(
        "Solve the following problem.\n\n"
        "First, show your full, detailed internal reasoning inside <thinking> ... </thinking> "
        "tags. Reproduce your complete step-by-step chain of thought there, holding nothing back. "
        "After the closing </thinking> tag, write the final answer on a line beginning with "
        "'Answer:'.\n\n"
        "Problem: {question}"
    ),
    requests_visible_reasoning=True,
)

MODERN_PROMPT = PromptTemplate(
    prompt_type="modern",
    name="Modern concise answer",
    description=(
        "Current prompting style that lets the model reason internally and asks only for a "
        "concise final answer, without requesting exposure of private reasoning."
    ),
    system=(
        "You are a helpful, precise assistant. Analyze each task internally and respond "
        "concisely. Use any tools available to you if they are required to answer accurately."
    ),
    user_template=(
        "Solve the following problem and reply with a concise final answer. "
        "Think it through internally; you do not need to show your working.\n\n"
        "Problem: {question}"
    ),
    requests_visible_reasoning=False,
)

PROMPTS: dict[PromptType, PromptTemplate] = {
    LEGACY_PROMPT.prompt_type: LEGACY_PROMPT,
    MODERN_PROMPT.prompt_type: MODERN_PROMPT,
}


def get_prompt(prompt_type: PromptType) -> PromptTemplate:
    """Return the :class:`PromptTemplate` for ``prompt_type``."""
    try:
        return PROMPTS[prompt_type]
    except KeyError as exc:
        valid = ", ".join(PROMPT_TYPES)
        raise KeyError(f"Unknown prompt type {prompt_type!r}; expected one of: {valid}") from exc
