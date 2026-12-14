"""LLM Evaluation Lab - Streamlit dashboard entrypoint.

Multi-page engineering dashboard over the experiment results produced by
``experiment.py``. It only ever displays measured data: when no results exist it
shows setup instructions instead of fabricated charts. API success and
application success are kept distinct, as are first-response and final-response
outcomes, and refusals versus tool-execution errors.

Pages live in ``app_pages/``; shared UI helpers in ``ui.py``; metric
computation in ``dashboard_lib.py``.
"""

from __future__ import annotations

import streamlit as st

from config import RESULTS_DIR
import dashboard_lib as dl

st.set_page_config(
    page_icon=":material/science:",
    layout="wide",
    initial_sidebar_state="expanded",
)

LATEST = RESULTS_DIR / "latest.jsonl"


@st.cache_data(show_spinner=False)
def _cached_records(path_str: str, mtime: float):
    return dl.normalize_columns(dl.load_records(path_str))


result_files = dl.list_result_files(RESULTS_DIR)

if not result_files:
    st.title("LLM Evaluation Lab", anchor=False)
    st.caption("Model compatibility · Prompt evaluation · Agent execution · Observability")
    st.info("No experiment results found yet.", icon=":material/info:")
    st.subheader("Run your first experiment", anchor=False)
    st.markdown(
        """
        1. Configure your environment:
           ```bash
           cp .env.example .env
           # edit .env: ANTHROPIC_API_KEY, MODEL_OLD, MODEL_NEW (+ optional Langfuse)
           ```
        2. Run the experiment:
           ```bash
           python experiment.py
           ```
        3. Refresh this page.

        The dashboard only displays measurements from real API calls, so nothing
        appears until an experiment has been run.
        """
    )
    st.stop()

with st.sidebar:
    labels = ["latest" if p == LATEST else p.name for p in result_files]
    idx = st.selectbox(
        "Experiment run",
        options=list(range(len(result_files))),
        format_func=lambda i: labels[i],
        key="results_file",
    )
    selected_path = result_files[idx]
    st.caption(f":material/description: Loaded `{selected_path.name}`")

df = _cached_records(str(selected_path), selected_path.stat().st_mtime)
if df.empty:
    st.warning("The selected results file is empty.", icon=":material/warning:")
    st.stop()

phase2 = dl.is_phase2(df)
if not phase2:
    st.sidebar.warning(
        "This file predates Phase 2; tool and first-vs-final metrics are unavailable for it.",
        icon=":material/history:",
    )

st.session_state["df"] = df
st.session_state["results_path"] = str(selected_path)
st.session_state["phase2"] = phase2

nav = st.navigation(
    {
        "Overview": [
            st.Page(
                "app_pages/overview.py",
                title="Executive overview",
                icon=":material/dashboard:",
                default=True,
                help="The question, the answer and the four scenarios at a glance.",
            ),
            st.Page(
                "app_pages/demo.py",
                title="Product demo",
                icon=":material/slideshow:",
                help="A guided five-step walkthrough for presenting the lab.",
            ),
        ],
        "Analysis": [
            st.Page(
                "app_pages/comparison.py",
                title="Model and prompt comparison",
                icon=":material/compare_arrows:",
                help="Old versus new model and legacy versus modern prompt, with the refusal spotlight.",
            ),
            st.Page(
                "app_pages/observability.py",
                title="Observability",
                icon=":material/timeline:",
                help="How each run maps to a Langfuse trace, its tool calls and its outcome.",
            ),
        ],
        "Evidence": [
            st.Page(
                "app_pages/explorer.py",
                title="Run explorer",
                icon=":material/table_view:",
                help="Filter all executions and inspect raw responses, stop details and tool calls.",
            ),
            st.Page(
                "app_pages/prompt_evidence.py",
                title="Prompts and requests",
                icon=":material/code:",
                help="The exact prompts, test question, tool schema and request payloads used.",
            ),
        ],
        "Documentation": [
            st.Page(
                "app_pages/methodology.py",
                title="Methodology",
                icon=":material/menu_book:",
                help="How and why the lab measures what it measures.",
            ),
            st.Page(
                "app_pages/findings.py",
                title="Findings",
                icon=":material/fact_check:",
                help="Observations computed from the loaded dataset, with caveats.",
            ),
            st.Page(
                "app_pages/architecture.py",
                title="Architecture",
                icon=":material/account_tree:",
                help="End-to-end flow from the runner to the Anthropic API, evaluator and Langfuse.",
            ),
        ],
    }
)

with st.sidebar:
    st.caption(
        ":material/lock: Read-only. The dashboard reads stored results and makes no API calls."
    )

nav.run()
