"""Methodology: how and why the lab measures what it measures."""

from __future__ import annotations

import streamlit as st

import ui

ui.page_header(
    "Methodology",
    ":material/menu_book:",
    "How and why this lab measures what it measures.",
)

left, right = st.columns(2, gap="large")
with left:
    st.markdown(
        """
### Why model upgrades can break existing prompts
A prompt is an interface to a model. When you swap the model behind that interface,
behavior can change even if the text is identical — including safety and policy
behavior. A prompt that an older model answered may be **declined** by a newer one.

### What "chain-of-thought extraction" means
Some older prompting styles ask the model to **print its full internal reasoning**
(for example inside `<thinking>` tags) before answering. Newer Anthropic models can
classify a request to reproduce internal reasoning under the **`reasoning_extraction`**
refusal category. The recommended modern approach is to let the model reason
internally and return a concise answer (or use structured/adaptive thinking).
        """
    )
    st.warning(
        "The legacy prompt here is **intentionally** built to request visible "
        "chain-of-thought. It exists only for controlled compatibility testing — it is not "
        "a recommended production pattern.",
        icon=":material/warning:",
    )
    st.markdown(
        """
### API success vs. application success
- **API success**: the HTTP call returned a well-formed message (e.g. HTTP 200).
- **Application success**: the model actually produced a *usable* final answer —
  non-empty, not a refusal, a clean stop reason, and no tool-execution error.

HTTP 200 is **never** treated as task success; the two are tracked separately.
        """
    )
with right:
    st.markdown(
        """
### How Anthropic tool execution works
1. The request advertises a tool (here, a `calculator`) with its JSON schema.
2. If the model decides to use it, it stops with `stop_reason = "tool_use"` and
   emits a `tool_use` block (name, id, input).
3. The runner **executes the tool locally** and returns a `tool_result` message.
4. The conversation continues; the model produces the final answer.
5. A maximum-iteration limit guards against loops.

This is why a run's *first* response can be a tool call (not yet a final answer),
while the *final* response — after the tool runs — is the usable result.

### How refusal categories are evaluated
Refusal categories come **only** from the Anthropic API's structured
`stop_details` (e.g. `reasoning_extraction`). Any text-based guess is explicitly
flagged as `inferred` and never assigned an authoritative policy category.

### Why Langfuse is useful for LLM observability
Langfuse records each execution as a **trace** with nested spans — one generation
per model turn and one span per tool execution — plus token usage, latency, stop
reasons and refusal metadata. That makes multi-step agent runs inspectable and
comparable over time. Langfuse captures only the **visible** inputs/outputs, not any
hidden model reasoning.
        """
    )
