# Findings

All numbers below are measured from a single 80-execution run (4 combinations ×
20 runs) recorded in `results/`. Models: old = `claude-sonnet-4-6`,
new = `claude-sonnet-5-5`.

## Headline metrics

| Metric | Value |
| --- | --- |
| Experiments (combinations) | 4 |
| API executions | 80 |
| API success rate | 100% |
| Application success rate | 75% |
| Refusal rate | 25% (20/80) |
| First-response success rate | 0% |
| Tool-using runs | 60/80 |
| Tool execution success | 100% (60/60) |
| Langfuse traces captured | 80/80 |
| Average latency (API-successful) | 2.74 s |
| Total tokens | 112,413 (102,407 in / 10,006 out) |

## Per-combination results

| Experiment | Model | Prompt | Final success | Refusals | `reasoning_extraction` | Tool runs |
| --- | --- | --- | --- | --- | --- | --- |
| A | Old (`claude-sonnet-4-6`) | Legacy | 100% | 0 | 0 | 20 |
| B | Old (`claude-sonnet-4-6`) | Modern | 100% | 0 | 0 | 20 |
| C | New (`claude-sonnet-5-5`) | Legacy | 0% | 20 | 20 | 0 |
| D | New (`claude-sonnet-5-5`) | Modern | 100% | 0 | 0 | 20 |

## Five findings

1. **The legacy visible-CoT prompt broke only after the model upgrade.** The old
   model answered the legacy prompt 100% of the time (Experiment A), while the new
   model refused it 100% of the time (Experiment C). The prompt text was identical;
   only the model changed.

2. **Every new-model refusal of the legacy prompt was `reasoning_extraction`.** All
   20 refusals in Experiment C were classified by the Anthropic API's structured
   `stop_details` as `reasoning_extraction` — i.e. the request to reproduce internal
   reasoning — not an inferred/text-heuristic guess.

3. **The modern prompt was fully compatible across the upgrade.** Both the old and
   new models answered the modern (concise) prompt with 100% application success and
   0% refusals (Experiments B and D). Rewriting the prompt to stop demanding visible
   chain-of-thought resolved the incompatibility.

4. **API success massively overstated task success.** 100% of calls returned HTTP
   200 with a valid message, but only 75% produced a usable final answer. Counting
   HTTP 200 as success would have hidden the entire Experiment C failure.

5. **First-response success was 0% yet final success was 100% wherever the tool was
   used.** In all 60 tool-using runs the model's first reply was a `tool_use` request
   (correctly not counted as a final answer); after the calculator executed (100%
   tool success, 60/60) the model returned the correct arrival time. This is expected
   agent behavior, and the first-vs-final split makes it visible rather than
   misleading.

## Important caveat

These are **observations from one experiment**, not universal guarantees about model
upgrades. Refusal behavior and tool use vary by model version, account, prompt
wording, and time. With only 20 repetitions per cell, the rates above should be read
as strong signals for *this* configuration, not as fixed probabilities. A
`reasoning_extraction` refusal is an outcome to investigate and design around, not a
law.
