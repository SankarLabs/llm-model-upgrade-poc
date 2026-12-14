# LLM Model Upgrade Evaluation Lab

**Does your application still work after you upgrade the model behind it?**

This project runs a controlled experiment against the Anthropic Messages API to find
out. It sends the same task to an older and a newer Claude model, using an older
"legacy" prompt and an updated "modern" prompt, and measures whether each
combination produces a usable answer. A Streamlit dashboard presents the results,
and every run can be traced in Langfuse.

![Executive overview](docs/images/executive-overview.png)

> **About the legacy prompt:** the legacy prompt in this repository intentionally
> asks the model to print its full internal reasoning inside `<thinking>` tags. It
> exists only to test compatibility. It is not a recommended production pattern.

## Table of contents

1. [Project overview](#project-overview)
2. [Problem statement](#problem-statement)
3. [Experiment design](#experiment-design)
4. [Results](#results)
5. [Architecture](#architecture)
6. [Dashboard](#dashboard)
7. [Technology stack](#technology-stack)
8. [Project structure](#project-structure)
9. [Setup](#setup)
10. [Running tests](#running-tests)
11. [Langfuse integration](#langfuse-integration)
12. [Key learnings](#key-learnings)
13. [Limitations and future improvements](#limitations-and-future-improvements)

## Project overview

A prompt is an interface to a model. When you replace the model behind that
interface, its behavior can change even though your prompt text stays exactly the
same. That includes safety and policy behavior: a request the old model answered
may be declined by the new one.

This lab makes that risk measurable. It:

- Runs the same question through two Claude models and two prompt styles (a 2×2
  design, 20 runs per combination, 80 executions in total).
- Gives the model a real `calculator` tool and runs the full tool-use loop.
- Evaluates every response with clear success criteria, keeping API success and
  application success separate.
- Records each execution as a Langfuse trace (optional).
- Shows the results in a multi-page Streamlit dashboard that reads only stored,
  measured data.

The experiment shows that an unchanged legacy prompt that worked on the older model
was refused on every run by the newer model, while every API call still returned
HTTP 200. Updating the prompt fixed it.

## Problem statement

### API success is not application success

- **API success** means the HTTP call succeeded and returned a well-formed message
  (for example, HTTP 200).
- **Application success** means the model produced a usable final answer.

In this project a run counts as application success only if all of these are true
(see `evaluator.py`):

- The final response is not empty.
- The response is not a refusal.
- The stop reason is a clean final stop (not `tool_use`, not cut off).
- No tool execution failed.
- The tool loop did not hit its iteration limit.

A monitoring setup that only checks HTTP status codes would report a refused request
as healthy. This project tracks both measures so the gap is visible.

### Why prompt compatibility matters

Teams often upgrade models for better quality, speed or cost, and reuse their
existing prompts. If a prompt depends on behavior the new model no longer allows,
the application can fail silently. Prompts need to be versioned and re-evaluated
whenever the model changes, just like code is regression-tested after a dependency
upgrade.

## Experiment design

### Models

| Role | Model ID |
| --- | --- |
| Old model | `claude-sonnet-4-6` |
| New model | `claude-sonnet-5-5` |

Model IDs are set in `.env` (`MODEL_OLD`, `MODEL_NEW`). The runner checks them
against the Anthropic Models API and never substitutes a different model.

### Prompts

Both prompts ask the same question, defined in `prompts.py`:

> A train leaves the station at 2:15 PM and the journey takes 3 hours and 50 minutes.
> At what time does the train arrive?

The correct answer is 6:05 PM.

| Prompt | Style | What it asks for |
| --- | --- | --- |
| **Legacy** (`v2`) | Visible chain-of-thought | Show the complete internal reasoning inside `<thinking>` tags, then the answer. |
| **Modern** (`v2`) | Concise answer | Think internally and reply with a concise final answer; use tools if needed. |

Both prompts are sent with the same `calculator` tool and `tool_choice: auto`, so
the model decides whether to use it. The only difference between the prompts is
their wording.

### Scenarios

| Scenario | Model | Prompt | Question tested |
| --- | --- | --- | --- |
| **A** | Old | Legacy | Baseline: the existing application before the upgrade |
| **B** | Old | Modern | Does the updated prompt work on the old model? |
| **C** | New | Legacy | What happens if we upgrade the model but keep the old prompt? |
| **D** | New | Modern | Does the updated prompt work on the new model? |

Each scenario ran 20 times (80 executions in total). Refusals are never retried.

## Results

All numbers come from the stored 80-execution run in
[`results/latest.jsonl`](results/latest.jsonl) (recorded on 13 December 2026).

### Headline metrics

| Metric | Value |
| --- | --- |
| Executions | 80 (4 scenarios × 20 runs) |
| HTTP (API) success | 100% (80/80) |
| Application success | 75% (60/80) |
| Refusal rate | 25% (20/80), all classified `reasoning_extraction` by the API |
| Tool executions | 60/60 successful |
| Langfuse traces | 80 (one per execution) |
| Average latency | 2.74 s |
| Total tokens | 112,413 (102,407 input / 10,006 output) |

### Per-scenario results

| Scenario | HTTP 200 | Usable answers | Refusals | Correct answer (6:05 PM) | Tool runs | Avg latency |
| --- | --- | --- | --- | --- | --- | --- |
| A · Old + Legacy | 20/20 | 20/20 | 0 | 20/20 | 20 | 5.58 s |
| B · Old + Modern | 20/20 | 20/20 | 0 | 20/20 | 20 | 1.99 s |
| **C · New + Legacy** | **20/20** | **0/20** | **20** | 0/20 | 0 | 2.10 s |
| D · New + Modern | 20/20 | 20/20 | 0 | 20/20 | 20 | 1.29 s |

### What happened

- **Scenario C broke silently.** All 20 calls returned HTTP 200, but every response
  was a refusal: `stop_reason` was `refusal`, the API's structured `stop_details`
  category was `reasoning_extraction`, the response was empty and used 0 output
  tokens. The prompt text was identical to Scenario A; only the model changed.
- **Updating the prompt fixed it.** With the modern prompt, the new model produced
  20/20 usable, correct answers (Scenario D).
- **The modern prompt worked on both models** (Scenarios B and D).
- **Tool use worked as designed.** In every tool-using run the model's first reply
  was a `tool_use` request (so first-response success is 0% by definition). After
  the calculator ran, the model returned the correct answer.

These are observations from one experiment, not universal rules. See
[`docs/findings.md`](docs/findings.md) and
[`docs/limitations.md`](docs/limitations.md).

## Architecture

The experiment runner and the dashboard are separate. The runner makes the API
calls and writes results; the dashboard only reads the stored results and makes no
API calls.

```mermaid
flowchart TD
    CFG[".env<br/>models, API key, Langfuse keys"] --> R["Experiment runner<br/>experiment.py"]
    P["Prompts<br/>prompts.py + experiments/"] --> R
    R --> API["Anthropic Messages API"]
    API --> TL["Tool-use loop<br/>tools.py (calculator)"]
    TL -->|tool_result| API
    TL --> EV["Evaluator<br/>evaluator.py"]
    EV --> RS["Results<br/>results/*.jsonl + *.csv"]
    EV --> LF["Langfuse tracing (optional)<br/>tracing.py"]
    RS --> D["Streamlit dashboard<br/>app.py + app_pages/"]
    LF -. trace links .-> D
```

How a single execution flows:

1. `experiment.py` builds the request for one scenario (model + prompt + calculator
   tool) using `experiments/legacy_prompt.py` or `experiments/modern_prompt.py`.
2. `tools.py` sends it to the Messages API. If the model stops with
   `stop_reason = "tool_use"`, the calculator runs locally, the result is sent back
   as a `tool_result`, and the conversation continues (up to 5 iterations by
   default).
3. `evaluator.py` turns the final response into an execution record: API success,
   application success, refusal category (from the API's `stop_details`), first
   versus final outcome, tool results, tokens and latency.
4. If Langfuse is configured, `tracing.py` records one trace per execution, with a
   generation span per model turn and a tool span per tool call.
5. Results are saved to `results/` as JSONL plus a CSV summary.

More detail: [`docs/architecture.md`](docs/architecture.md) and
[`docs/experiment-methodology.md`](docs/experiment-methodology.md).

## Dashboard

Start it with `streamlit run app.py`. It works entirely from the stored results in
`results/`, so it runs without an API key or a Langfuse instance. If no results
exist, it shows setup instructions instead of empty charts. The sidebar lets you pick
which results file to view.

| Page | What it shows |
| --- | --- |
| **Executive overview** | The question, the measured answer, headline metrics, the four scenario cards, and HTTP 200 versus usable answers. |
| **Product demo** | A guided five-step walkthrough for presenting the project. |
| **Model and prompt comparison** | Old versus new model and legacy versus modern prompt, a 2×2 success matrix, a spotlight on the refused scenario with the API's own explanation, a breakdown of why HTTP 200 is not success, plus latency, token and outcome charts. |
| **Observability** | Trace metrics, the anatomy of a trace, and a trace explorer that shows each run as a timeline: request, model turns, tool calls, final response, evaluation and Langfuse link. |
| **Run explorer** | Every execution with filters, a details panel (response, evaluation fields, raw `stop_details` and `usage`, tool calls) and JSONL/CSV downloads. |
| **Prompts and requests** | The exact prompts, test question, expected-answer patterns, calculator tool schema and request payloads, imported directly from the source code. |
| **Methodology** | How and why the lab measures what it measures. |
| **Findings** | Observations computed from the loaded data, with caveats. |
| **Architecture** | The end-to-end flow diagram. |

<details>
<summary>More screenshots</summary>

**Model and prompt comparison**

![Model and prompt comparison](docs/images/model-prompt-comparison.png)

**Observability**

![Observability](docs/images/observability.png)

**Prompts and requests**

![Prompts and requests](docs/images/prompts-and-requests.png)

**Product demo**

![Product demo](docs/images/product-demo.png)

</details>

## Technology stack

| Component | Version used for this run | Minimum in `requirements.txt` |
| --- | --- | --- |
| Python | 3.12.12 | 3.12 (`pyproject.toml`) |
| Anthropic Python SDK (`anthropic`) | 2.20.0 | 0.40 |
| Streamlit (dashboard, Apache ECharts charts, Mermaid diagrams) | 1.68.0 | 1.68 |
| pandas | 3.1.2 | 2.2 |
| python-dotenv | 1.2.4 | 1.0 |
| Langfuse Python SDK (optional tracing) | 5.3.0 | 3.0 |
| pytest | 9.2.0 | 8.0 |

The Anthropic SDK is used directly; there is no LangChain or LangGraph.

## Project structure

```
.
├── app.py                  # Streamlit entrypoint: data loading, sidebar, navigation
├── app_pages/              # One script per dashboard page
├── ui.py                   # Shared dashboard components and chart builders
├── dashboard_lib.py        # Data loading and metric calculations (no Streamlit)
├── .streamlit/config.toml  # Dashboard theme
├── experiment.py           # Experiment runner (CLI): builds scenarios, runs them, saves results
├── experiments/            # Request builders for the legacy and modern prompts
├── prompts.py              # Test question, expected answers, legacy and modern prompts
├── tools.py                # Calculator tool and the Anthropic tool-use loop
├── evaluator.py            # Turns each API response into an evaluated execution record
├── tracing.py              # Optional Langfuse tracing (no-op when not configured)
├── config.py               # Settings from .env, logging and secret redaction
├── results/                # Stored results of the 80-execution run (JSONL + CSV)
├── tests/                  # Pytest suite (mocked API client; no live calls)
├── docs/                   # Architecture, methodology, findings, limitations, screenshots
├── requirements.txt
├── pyproject.toml
└── .env.example            # Configuration template (no real values)
```

## Setup

### Prerequisites

- Python 3.12 or later.
- To view the dashboard: nothing else. The stored results are included.
- To re-run the experiment: an Anthropic API key with access to both models.
  Running it makes billable API calls (80 executions by default).
- Optional: a Langfuse instance (cloud or self-hosted) for tracing.

### Install

```bash
git clone https://github.com/SankarLabs/llm-model-upgrade-poc.git
cd llm-model-upgrade-poc

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

[uv](https://docs.astral.sh/uv/) works too: `uv venv --python 3.12` and
`uv pip install -r requirements.txt`.

### Run the dashboard

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (by default http://localhost:8501).

### Configure and run the experiment (optional)

```bash
cp .env.example .env
# edit .env: ANTHROPIC_API_KEY, MODEL_OLD, MODEL_NEW (and optionally Langfuse)

python experiment.py              # 20 runs per scenario (from EXPERIMENT_RUNS)
python experiment.py --runs 5     # fewer runs per scenario
python experiment.py --no-verify  # skip checking model IDs against the Models API
```

New runs are saved as new timestamped files in `results/`, and
`results/latest.jsonl` is updated to the newest run. Existing files are never
modified.

| Variable | Required | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | To run the experiment | Anthropic API key. Never logged. |
| `MODEL_OLD` / `MODEL_NEW` | To run the experiment | Model IDs to compare. No defaults. |
| `EXPERIMENT_RUNS` | No | Runs per scenario (default 20). |
| `MAX_TOKENS` | No | Max output tokens per request (default 1024). |
| `MAX_TOOL_ITERATIONS` | No | Tool-loop safety limit (default 5). |
| `LANGFUSE_SECRET_KEY` / `LANGFUSE_PUBLIC_KEY` | No | Enable Langfuse tracing (both required). |
| `LANGFUSE_BASE_URL` | No | Langfuse host (cloud or self-hosted). |
| `LANGFUSE_VERIFY_TLS` | No | Default `true`. Set `false` only for a trusted local instance with a self-signed certificate. |

Never commit your `.env`. It is excluded by `.gitignore`.

## Running tests

```bash
pytest
```

The suite has 109 tests. It uses a mocked Anthropic client (`tests/conftest.py`)
and makes no live API or Langfuse calls. It covers the tool loop, evaluation
logic, prompts and configuration, Langfuse on/off behavior, the dashboard metrics,
and a render check of every dashboard page using the stored results.

## Langfuse integration

Langfuse is optional and kept separate from the API call path. To enable it, set
`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` in `.env`
before running the experiment. If the keys are missing, or Langfuse fails to start,
the experiment runs normally without tracing.

When enabled, each execution becomes one trace containing:

- Metadata: scenario, prompt type and version, refusal category, first-versus-final
  outcome.
- One generation span per model turn (model ID, token usage, latency, stop reason).
- One tool span per calculator call (input and output).

Only visible prompts and responses are traced, never hidden model reasoning, and API
keys are redacted.

**Running without Langfuse:** the dashboard does not need Langfuse. Trace IDs and
links are stored in the result files, and the dashboard reads them from there. The
included results were traced to a local, self-hosted Langfuse instance, so their
"Open in Langfuse" links only work on the machine that recorded them. Run the
experiment with your own Langfuse configuration to get working links.

## Key learnings

1. **API success does not guarantee application success.** In this run, 100% of
   calls returned HTTP 200, but only 75% produced a usable answer. Check the content
   of responses, not just status codes.
2. **Model upgrades need regression testing.** The same prompt went from 20/20
   usable answers on the old model to 0/20 on the new one. Run your real prompts
   against the new model before switching.
3. **Prompts should be versioned and evaluated.** Treat prompts like code: version
   them, test them against each model, and update them when the model changes. The
   modern prompt worked on both models.
4. **Observability helps find failures.** Structured fields such as `stop_reason`
   and `stop_details`, plus a trace per execution, made the cause of the failure
   (`reasoning_extraction` refusals) clear instead of hidden behind HTTP 200.

## Limitations and future improvements

**Limitations**

- One task (a clock-arithmetic question) and 20 runs per scenario: the results are
  clear for this setup but are not precise rates and may not transfer to other
  tasks. No statistical significance testing is done.
- Results are tied to two specific model IDs at one point in time. Model behavior
  can change over time and across accounts, so a re-run may differ.
- The tool loop uses a single local calculator tool; it is not a general agent
  framework.
- The stored Langfuse links point to a local instance (see above).

**Possible improvements**

- Add more tasks and prompt variants to cover different domains.
- Repeat runs over time and report confidence intervals.
- Run the evaluation automatically in CI when a model ID or prompt changes.
- Compare more model versions, or models from other providers.

More detail: [`docs/limitations.md`](docs/limitations.md).
