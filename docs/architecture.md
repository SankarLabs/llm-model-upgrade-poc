# Architecture

The LLM Evaluation Lab is a small, dependency-light harness that runs a controlled
model-upgrade compatibility experiment against the Anthropic Messages API, executes
an agent tool loop, evaluates each outcome, persists results, and (optionally) emits
Langfuse traces. A Streamlit dashboard reads the persisted results for presentation.

## End-to-end flow

```mermaid
flowchart TD
    U["User"] --> D["Streamlit Dashboard<br/>(LLM Evaluation Lab)"]
    D --> R["Experiment Runner<br/>experiment.py"]
    R --> API["Anthropic Messages API"]
    API --> MR["Model Response<br/>(stop_reason, usage, stop_details)"]
    MR -->|stop_reason = tool_use| TL["Tool Execution Loop<br/>tools.run_tool_loop"]
    TL -->|tool_result| API
    MR -->|final / refusal| EV["Response Evaluator<br/>evaluator.py"]
    TL --> EV
    EV --> RS["Results Storage<br/>JSONL + CSV"]
    EV --> LF["Langfuse Tracing<br/>tracing.py"]
    RS --> D
    LF -.trace URL.-> D

    subgraph Trace["Langfuse trace (per execution)"]
      G1["generation span: model turn 1"]
      G2["generation span: model turn N"]
      T1["tool span: calculator"]
    end
    API -. generation .-> G1
    API -. generation .-> G2
    TL -. tool exec .-> T1
```

## Components

| Module | Responsibility |
| --- | --- |
| `config.py` | Loads settings from `.env` (model IDs, run count, token limits, Langfuse). Model IDs have **no defaults** — they must be supplied. Provides structured JSON logging with secret redaction. |
| `prompts.py` | Defines the **legacy** prompt (intentionally requests visible `<thinking>` chain-of-thought) and the **modern** prompt (concise), plus the shared test question and expected-answer patterns. |
| `tools.py` | Defines the `calculator` tool schema and local implementation, and `run_tool_loop`, the Anthropic tool-use loop (handles `stop_reason="tool_use"`, returns `tool_result`, caps iterations). |
| `evaluator.py` | Turns a conversation into an `ExecutionRecord`, separating API success from application success and first-response from final-response, and classifying the outcome (refusal / tool-use success / text success / empty / API error / tool-execution error). |
| `tracing.py` | Optional Langfuse integration behind a `Tracer` protocol with a `NullTracer` fallback. One trace per execution, one generation span per model turn, one tool span per tool execution. |
| `experiment.py` | Builds the four combinations, verifies model IDs, runs the experiment, and persists JSONL + CSV. |
| `dashboard_lib.py` | Framework-agnostic data loading and metric computation (no Streamlit import), so all dashboard numbers are derived from results and unit-testable. |
| `app.py` | The Streamlit "LLM Evaluation Lab" dashboard (multi-page: Summary, Compatibility, Analytics, Observability, Explorer, Methodology, Findings, Architecture). |

## The four combinations

The experiment is a 2×2 design: `{old model, new model} × {legacy prompt, modern prompt}`.

| Experiment | Model role | Prompt |
| --- | --- | --- |
| A | Old | Legacy (visible CoT) |
| B | Old | Modern (concise) |
| C | New | Legacy (visible CoT) |
| D | New | Modern (concise) |

Each combination runs a configurable number of times (default **20**).

## Separation of concerns

- **Anthropic calls are isolated from Langfuse.** The experiment works identically
  with tracing disabled; Langfuse is strictly additive observability.
- **API success ≠ application success.** An HTTP 200 with a valid message is API
  success; a usable final answer is application success. They are stored separately.
- **First response ≠ final response.** When the model opens with a tool call, the
  first response is a `tool_use` request, not a final answer; the final response is
  produced after the tool runs.
- **Refusals ≠ tool-execution errors ≠ API errors.** These are distinct categories
  and never collapsed.
