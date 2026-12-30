"""Ticket Service orchestrating prediction analysis, duplicate checking, and SQLite persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import (
    CATEGORY_TO_DEPARTMENT,
    DB_PATH,
    DEFAULT_DUPLICATE_SIMILARITY_THRESHOLD,
    DEFAULT_MANUAL_REVIEW_THRESHOLD,
    MODELS_DIR,
)
from src.database import (
    create_ticket,
    export_tickets_to_csv,
    get_ticket,
    init_db,
    list_corrections,
    list_tickets,
    update_ticket,
)
from src.prediction import PredictionEngine


class TicketService:
    """High-level service separating stateless query analysis from persistent ticket creation."""

    def __init__(
        self,
        db_path: Path | str = DB_PATH,
        models_dir: Path | str = MODELS_DIR,
    ) -> None:
        self.db_path = Path(db_path)
        init_db(self.db_path)
        self.engine = PredictionEngine(models_dir=models_dir)

    def analyze_query(
        self,
        message: str,
        manual_review_threshold: float = DEFAULT_MANUAL_REVIEW_THRESHOLD,
        duplicate_threshold: float = DEFAULT_DUPLICATE_SIMILARITY_THRESHOLD,
    ) -> Dict[str, Any]:
        """Analyze a query without creating a database record."""
        existing = list_tickets(db_path=self.db_path)
        return self.engine.predict(
            message=message,
            manual_review_threshold=manual_review_threshold,
            existing_tickets=existing,
            duplicate_threshold=duplicate_threshold,
        )

    def submit_ticket(
        self,
        current_message: str,
        analysis_result: Optional[Dict[str, Any]],
        duplicate_guard_seconds: int = 15,
    ) -> Dict[str, Any]:
        """Persist an analyzed query as a ticket, blocking stale or unanalyzed submissions."""
        if not current_message or not current_message.strip():
            raise ValueError("Cannot submit an empty query. Please enter and analyze a message first.")
        if not analysis_result:
            raise ValueError(
                "Please click 'Analyze Ticket' before submitting so the query is classified first."
            )
        if analysis_result.get("normalized_input") != current_message.strip():
            raise ValueError(
                "The query text was modified after analysis. Please click 'Analyze Ticket' again before submitting."
            )

        payload = {
            "message": current_message.strip(),
            "predicted_category": analysis_result["predicted_category"],
            "final_category": analysis_result["predicted_category"],
            "suggested_department": analysis_result["suggested_department"],
            "assigned_department": analysis_result["suggested_department"],
            "model_score": analysis_result["max_probability"],
            "probabilities": analysis_result["probabilities"],
            "selected_model": analysis_result["selected_model_name"],
            "priority": analysis_result["priority"],
            "priority_reason": analysis_result["priority_reason"],
            "status": "Manual Review" if analysis_result["manual_review_required"] else "Assigned",
            "manual_review_flag": analysis_result["manual_review_required"],
            "manual_review_reason": analysis_result["manual_review_reason"],
            "secondary_category": analysis_result.get("possible_secondary_category") or "",
        }
        return create_ticket(
            payload,
            db_path=self.db_path,
            duplicate_guard_seconds=duplicate_guard_seconds,
        )

    def list_tickets(
        self,
        search: str = "",
        category: str = "All",
        department: str = "All",
        priority: str = "All",
        status: str = "All",
        manual_review_only: bool = False,
    ) -> List[Dict[str, Any]]:
        return list_tickets(
            db_path=self.db_path,
            search=search,
            category=category,
            department=department,
            priority=priority,
            status=status,
            manual_review_only=manual_review_only,
        )

    def get_ticket(self, ticket_id: str) -> Optional[Dict[str, Any]]:
        return get_ticket(ticket_id, db_path=self.db_path)

    def update_ticket_workflow(
        self,
        ticket_id: str,
        final_category: Optional[str] = None,
        assigned_department: Optional[str] = None,
        priority: Optional[str] = None,
        status: Optional[str] = None,
        staff_remarks: Optional[str] = None,
        resolution_notes: Optional[str] = None,
        approve_manual_review: bool = False,
    ) -> Dict[str, Any]:
        # If category changed and no explicit department override passed, align suggested dept
        if final_category and not assigned_department:
            assigned_department = CATEGORY_TO_DEPARTMENT.get(final_category)
        return update_ticket(
            ticket_id=ticket_id,
            db_path=self.db_path,
            final_category=final_category,
            assigned_department=assigned_department,
            priority=priority,
            status=status,
            staff_remarks=staff_remarks,
            resolution_notes=resolution_notes,
            approve_manual_review=approve_manual_review,
        )

    def list_corrections(self) -> List[Dict[str, Any]]:
        return list_corrections(db_path=self.db_path)

    def export_csv(
        self,
        export_path: Optional[Path | str] = None,
        search: str = "",
        category: str = "All",
        department: str = "All",
        priority: str = "All",
        status: str = "All",
    ) -> Path:
        return export_tickets_to_csv(
            db_path=self.db_path,
            export_path=export_path,
            search=search,
            category=category,
            department=department,
            priority=priority,
            status=status,
        )
