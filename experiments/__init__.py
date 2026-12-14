"""Per-prompt-style experiment definitions.

Each module exposes:

* ``TEMPLATE`` - the :class:`prompts.PromptTemplate` for that style.
* ``build_request(model_id, max_tokens, question)`` - the keyword arguments to
  pass to the Anthropic ``messages.create`` call for that style.

Keeping request construction here isolates *how* each prompt style calls the
API from the generic runner in ``experiment.py``.
"""

from __future__ import annotations

from prompts import PromptType

from . import legacy_prompt, modern_prompt

REQUEST_BUILDERS = {
    "legacy": legacy_prompt.build_request,
    "modern": modern_prompt.build_request,
}

TEMPLATES = {
    "legacy": legacy_prompt.TEMPLATE,
    "modern": modern_prompt.TEMPLATE,
}


def build_request(prompt_type: PromptType, **kwargs):
    """Dispatch to the request builder for ``prompt_type``."""
    try:
        builder = REQUEST_BUILDERS[prompt_type]
    except KeyError as exc:
        raise KeyError(f"Unknown prompt type: {prompt_type!r}") from exc
    return builder(**kwargs)


__all__ = ["build_request", "REQUEST_BUILDERS", "TEMPLATES", "legacy_prompt", "modern_prompt"]
