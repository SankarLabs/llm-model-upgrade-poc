"""Smoke tests: every dashboard page renders from stored results without raising.

They use Streamlit's AppTest on the real entrypoint and make no API calls.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

pytestmark = pytest.mark.skipif(
    not any(RESULTS_DIR.glob("*.jsonl")),
    reason="dashboard pages require stored experiment results",
)

PAGES = [
    "app_pages/overview.py",
    "app_pages/demo.py",
    "app_pages/comparison.py",
    "app_pages/observability.py",
    "app_pages/explorer.py",
    "app_pages/prompt_evidence.py",
    "app_pages/methodology.py",
    "app_pages/findings.py",
    "app_pages/architecture.py",
]


def _app() -> AppTest:
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()


def test_default_page_is_executive_overview():
    at = _app()
    assert at.exception == []
    blob = " ".join(m.value for m in at.markdown)
    assert "The question." in blob
    assert len(at.metric) >= 6


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = _app().switch_page(page).run()
    assert at.exception == []


def test_comparison_view_switch():
    at = _app().switch_page("app_pages/comparison.py").run()
    for view in ["Prompt", "Scenario", "Model"]:
        at.segmented_control(key="compare_by").set_value(view).run()
        assert at.exception == []


def test_overview_reports_measured_scenarios():
    import dashboard_lib as dl

    df = dl.normalize_columns(dl.load_records(dl.list_result_files(RESULTS_DIR)[0]))
    broken = [r for r in dl.scenario_overview(df) if r["status"] != "pass"]
    at = _app()
    blob = " ".join(m.value for m in at.markdown)
    for r in broken:
        assert f"{r['app_ok']}/{r['runs']} usable answers" in blob
