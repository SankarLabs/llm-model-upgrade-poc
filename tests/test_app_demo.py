"""Rendering tests for the Product Demo page.

These use Streamlit's AppTest on the real ``app.py`` entrypoint and switch to the
demo page. They make no API calls (the dashboard only ever reads stored results)
and assert that every guided section renders without raising.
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
    reason="demo page requires stored experiment results",
)


def _open_demo(timeout: int) -> AppTest:
    """Run the entrypoint, then switch to the Product Demo page."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=timeout).run()
    return at.switch_page("app_pages/demo.py").run()


def test_demo_first_section_renders():
    at = _open_demo(60)
    assert at.exception == []
    # Hero title and subtitle are rendered as markdown.
    blob = " ".join(m.value for m in at.markdown)
    assert "LLM Evaluation Lab" in blob
    assert "model compatibility, agent execution and LLM observability" in blob
    # Progress indicator present.
    assert len(at.progress) == 1


def test_demo_navigates_through_all_sections():
    at = _open_demo(90)
    assert at.exception == []
    for _ in range(4):
        nxt = [b for b in at.button if "Next" in str(b.label)]
        assert nxt, "Next button missing"
        nxt[0].click().run()
        assert at.exception == []
    # On the last section, Next is disabled and Previous is enabled.
    nxt = [b for b in at.button if "Next" in str(b.label)]
    prev = [b for b in at.button if "Previous" in str(b.label)]
    assert nxt and nxt[0].disabled is True
    assert prev and prev[0].disabled is False


def test_demo_numbers_not_hardcoded():
    """The overview reflects the actual dataset size, not a baked-in constant."""
    import dashboard_lib as dl

    files = dl.list_result_files(RESULTS_DIR)
    df = dl.normalize_columns(dl.load_records(files[0]))
    s = dl.executive_summary(df)

    at = _open_demo(60)
    blob = " ".join(m.value for m in at.markdown)
    assert str(s["total_executions"]) in blob
    assert str(s["reasoning_extraction_refusals"]) in blob
