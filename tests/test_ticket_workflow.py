"""Automated tests for SQLite persistence, ticket lifecycle, manual review, duplicate detection, analytics, and CSV export."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import build_analytics_figures, compute_analytics_summary
from src.config import MODELS_DIR
from src.ticket_service import TicketService


def test_empty_analytics_dashboard_no_fabricated_metrics(tmp_path: Path) -> None:
    db_file = tmp_path / "empty_helpdesk.db"
    service = TicketService(db_path=db_file, models_dir=MODELS_DIR)
    summary = compute_analytics_summary(service.db_path)

    assert summary["total_tickets"] == 0
    assert summary["open_tickets"] == 0
    assert summary["assigned_tickets"] == 0
    assert summary["in_progress_tickets"] == 0
    assert summary["resolved_tickets"] == 0
    assert summary["manual_review_tickets"] == 0
    assert summary["resolution_rate"] is None
    assert summary["resolution_rate_label"] == "N/A"
    assert summary["avg_resolution_time_label"] == "Insufficient data"

    figs = build_analytics_figures(summary)
    assert set(figs.keys()) == {"category", "department", "priority", "status", "trend"}


def test_analyze_does_not_persist_and_stale_submission_blocked(tmp_path: Path) -> None:
    db_file = tmp_path / "workflow.db"
    service = TicketService(db_path=db_file, models_dir=MODELS_DIR)

    query = "My Python notebook keeps crashing whenever I run my code."
    analysis = service.analyze_query(query)
    assert len(service.list_tickets()) == 0

    # Submitting without analysis fails
    with pytest.raises(ValueError, match="Analyze Ticket"):
        service.submit_ticket(query, None)

    # Submitting with modified query (stale prediction) fails
    with pytest.raises(ValueError, match="modified after analysis"):
        service.submit_ticket(query + " Extra edited text", analysis)


def test_end_to_end_ticket_lifecycle_persistence_and_csv_export(tmp_path: Path) -> None:
    db_file = tmp_path / "lifecycle.db"
    service = TicketService(db_path=db_file, models_dir=MODELS_DIR)

    # 1. Analyze & Submit normal query
    q1 = "What time is our next machine learning session?"
    a1 = service.analyze_query(q1)
    t1 = service.submit_ticket(q1, a1)
    assert t1["ticket_id"] == "CH-0001"
    assert t1["predicted_category"] == t1["final_category"]

    # 2. Rapid accidental duplicate submission is prevented
    with pytest.raises(ValueError, match="duplicate submission prevented"):
        service.submit_ticket(q1, a1, duplicate_guard_seconds=60)

    # 3. Similar query triggers TF-IDF cosine similarity warning without deleting existing tickets
    q1_sim = "What time is the next machine learning session tomorrow?"
    a1_sim = service.analyze_query(q1_sim, duplicate_threshold=0.45)
    assert a1_sim["duplicate_check"]["has_warning"] is True
    assert a1_sim["duplicate_check"]["matches"][0]["ticket_id"] == "CH-0001"

    # 4. Mixed query flagged for Manual Review
    q_mix = "My notebook is not working and my assignment submission is tomorrow."
    a_mix = service.analyze_query(q_mix)
    assert a_mix["manual_review_required"] is True
    t2 = service.submit_ticket(q_mix, a_mix)
    assert t2["status"] == "Manual Review"
    assert t2["manual_review_flag"] is True

    mr_queue = service.list_tickets(manual_review_only=True)
    assert any(t["ticket_id"] == t2["ticket_id"] for t in mr_queue)

    # 5. Staff approves manual review & corrects category (original prediction preserved!)
    original_pred = t2["predicted_category"]
    corrected_cat = "Assessment" if original_pred != "Assessment" else "Technical"
    updated_t2 = service.update_ticket_workflow(
        ticket_id=t2["ticket_id"],
        final_category=corrected_cat,
        priority="Urgent",
        staff_remarks="Student faces immediate submission deadline; routed after coordinator review.",
        approve_manual_review=True,
    )
    assert updated_t2["predicted_category"] == original_pred
    assert updated_t2["final_category"] == corrected_cat
    assert updated_t2["manual_review_flag"] is False
    assert updated_t2["status"] == "Assigned"

    corrections = service.list_corrections()
    assert len(corrections) == 1
    assert corrections[0]["ticket_id"] == t2["ticket_id"]
    assert corrections[0]["original_predicted_category"] == original_pred
    assert corrections[0]["corrected_category"] == corrected_cat

    # 6. Status progression to In Progress -> Resolved
    service.update_ticket_workflow(ticket_id=t1["ticket_id"], status="In Progress", staff_remarks="Checking timetable")
    resolved_t1 = service.update_ticket_workflow(
        ticket_id=t1["ticket_id"],
        status="Resolved",
        resolution_notes="Confirmed session at 10:00 AM in Lab 2.",
    )
    assert resolved_t1["status"] == "Resolved"
    assert resolved_t1["resolved_at"] != ""

    # 7. Verify SQLite persistence across new service instance (simulating app restart)
    restarted_service = TicketService(db_path=db_file, models_dir=MODELS_DIR)
    persisted = restarted_service.list_tickets()
    assert len(persisted) == 2
    assert restarted_service.get_ticket(t1["ticket_id"])["status"] == "Resolved"

    # 8. Verify search and filters
    assert len(restarted_service.list_tickets(search="machine learning")) == 1
    assert len(restarted_service.list_tickets(status="Resolved")) == 1
    assert len(restarted_service.list_tickets(priority="Urgent")) == 1

    # 9. Verify real analytics metrics
    summary = compute_analytics_summary(db_file)
    assert summary["total_tickets"] == 2
    assert summary["resolved_tickets"] == 1
    assert summary["resolution_rate"] == 50.0
    assert summary["avg_resolution_time_label"] != "Insufficient data"

    # 10. Verify CSV export
    csv_path = restarted_service.export_csv(export_path=tmp_path / "export.csv")
    assert csv_path.exists()
    with open(csv_path, encoding="utf-8") as fh:
        exported_rows = list(csv.DictReader(fh))
    assert len(exported_rows) == 2
    assert {r["ticket_id"] for r in exported_rows} == {"CH-0001", "CH-0002"}
