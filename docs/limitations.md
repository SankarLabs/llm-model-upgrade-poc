# Limitations

This project is a proof-of-concept. Its results are informative but bounded. The
following limits should be kept in mind when interpreting or reusing them.

## Sample size and statistics

- **20 repetitions per combination (80 total).** This is enough to surface a clear
  effect (e.g. a combination that refuses 20/20 times), but it is too small for
  precise rate estimates or confidence intervals. Treat the reported percentages as
  directional for *this* configuration, not as population probabilities.
- No statistical significance testing is performed.

## Single task

- One task is used across all combinations (a clock-arithmetic word problem). Prompt
  compatibility and refusal behavior can differ by domain, phrasing, and difficulty,
  so these findings do not necessarily transfer to other tasks.

## Model and time dependence

- Results are tied to the specific model IDs configured in `.env`
  (`claude-sonnet-4-6` and `claude-sonnet-5-5`) at the time the experiment was run.
- Model behavior — including safety classification of visible-chain-of-thought
  requests — can change over time, across accounts, and across regions. A rerun may
  produce different rates. A `reasoning_extraction` refusal is an outcome to
  investigate, not a guaranteed, permanent rule.

## Scope of the agent loop

- The tool loop exercises a single local `calculator` tool with a capped number of
  iterations. It is not a general agent framework and does not cover multi-tool
  planning, retries, or error-recovery strategies.
- Refusals are deliberately **not** retried, by design.

## Observability scope

- Langfuse traces capture only **visible** prompts, responses, tool calls, token
  usage, latency, and stop/refusal metadata. They do **not** capture hidden model
  reasoning, and nothing here should be read as exposing it.
- Trace receipt was verified at the OTLP export layer. The configured Langfuse
  instance ran in a mode where the REST trace-read API was unavailable, so
  per-trace contents were not re-fetched programmatically for cross-checking.
- The dashboard links to traces using URLs recorded during the run; it does not
  invent or reconstruct trace data.

## Reproducibility notes

- Reproducing the experiment makes **billable** API calls. The dashboard and docs
  can be explored from the stored `results/` without any API calls.
- Historical result files are preserved and never modified in place; new runs are
  written as new files.
