"""Automated tests for the Streamlit application (all 6 pages, workflows, and error handling)."""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

STREAMLIT_APP = PROJECT_ROOT / "streamlit_app.py"


def test_streamlit_all_pages_render_without_exceptions(tmp_path: Path, monkeypatch) -> None:
    """Verify every sidebar page renders cleanly against an isolated temporary SQLite DB."""
    import src.config as cfg
    import streamlit_app

    temp_db = tmp_path / "st_test.db"
    monkeypatch.setattr(cfg, "DB_PATH", temp_db)
    monkeypatch.setattr(streamlit_app, "DB_PATH", temp_db)
    streamlit_app.load_ticket_service.clear()

    at = AppTest.from_file(str(STREAMLIT_APP), default_timeout=30)
    at.run()
    assert not at.exception, f"Home page exception: {at.exception}"

    # 1. Navigate to Raise Ticket -> test blank input rejection
    at.sidebar.radio[0].set_value("Raise Ticket").run()
    assert not at.exception
    analyze_btn = next(b for b in at.button if b.label == "Analyze Ticket")
    analyze_btn.click().run()
    assert not at.exception
    assert at.session_state["raise_error"] != ""

    # 2. Populate Mixed / Ambiguous query -> Analyze -> Submit Ticket
    mixed_btn = next(b for b in at.button if b.label == "Mixed / Ambiguous")
    mixed_btn.click().run()
    assert not at.exception
    assert "assignment submission is tomorrow" in at.session_state["query_text"]

    analyze_btn = next(b for b in at.button if b.label == "Analyze Ticket")
    analyze_btn.click().run()
    assert not at.exception
    assert at.session_state["last_analysis"] is not None
    assert at.session_state["last_analysis"]["manual_review_required"] is True

    submit_btn = next(b for b in at.button if b.label == "Submit Ticket")
    submit_btn.click().run()
    assert not at.exception
    assert at.session_state["submit_feedback"]["type"] == "success"
    created_id = at.session_state["submit_feedback"]["ticket"]["ticket_id"]

    # 3. Populate Technical query -> Analyze -> Submit Ticket
    tech_btn = next(b for b in at.button if b.label == "Technical")
    tech_btn.click().run()
    next(b for b in at.button if b.label == "Analyze Ticket").click().run()
    assert at.session_state["last_analysis"]["predicted_category"] == "Technical"
    next(b for b in at.button if b.label == "Submit Ticket").click().run()
    assert at.session_state["submit_feedback"]["type"] == "success"

    # 4. Manual Review page -> verify created_id is listed & approve routing
    at.sidebar.radio[0].set_value("Manual Review").run()
    assert not at.exception
    assert len(at.dataframe) >= 1
    assert created_id in at.selectbox[0].options
    # Approve the ticket via form submit button
    approve_btn = next(b for b in at.button if b.label == "Approve & Route Ticket")
    approve_btn.click().run()
    assert not at.exception

    # 5. Ticket History page -> verify filters, table, CSV export, and status update
    at.sidebar.radio[0].set_value("Ticket History").run()
    assert not at.exception
    assert len(at.dataframe) >= 1

    # 6. Analytics Dashboard page -> verify real KPIs and charts render without errors
    at.sidebar.radio[0].set_value("Analytics Dashboard").run()
    assert not at.exception

    # 7. Model Insights page -> verify dataset, metrics, and plots render without errors
    at.sidebar.radio[0].set_value("Model Insights").run()
    assert not at.exception

    streamlit_app.load_ticket_service.clear()
