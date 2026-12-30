"""SQLite persistence layer for Campus Helpdesk AI ticket management and staff audit logs."""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import (
    CATEGORIES,
    CATEGORY_TO_DEPARTMENT,
    DB_PATH,
    DEPARTMENTS,
    EXPORTS_DIR,
    VALID_PRIORITIES,
    VALID_STATUSES,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _parse_utc_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S UTC", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(ts, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _hash_message(message: str) -> str:
    normalized = " ".join(message.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Initialize SQLite schema if tables do not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id TEXT PRIMARY KEY,
                message TEXT NOT NULL,
                predicted_category TEXT NOT NULL,
                final_category TEXT NOT NULL,
                suggested_department TEXT NOT NULL,
                assigned_department TEXT NOT NULL,
                model_score REAL NOT NULL,
                probabilities_json TEXT NOT NULL,
                selected_model TEXT NOT NULL,
                priority TEXT NOT NULL,
                priority_reason TEXT NOT NULL,
                status TEXT NOT NULL,
                manual_review_flag INTEGER NOT NULL DEFAULT 0,
                manual_review_reason TEXT DEFAULT '',
                secondary_category TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                resolved_at TEXT DEFAULT '',
                staff_remarks TEXT DEFAULT '',
                resolution_notes TEXT DEFAULT '',
                message_hash TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS staff_corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT NOT NULL,
                original_message TEXT NOT NULL,
                original_predicted_category TEXT NOT NULL,
                corrected_category TEXT NOT NULL,
                original_department TEXT NOT NULL,
                corrected_department TEXT NOT NULL,
                original_priority TEXT NOT NULL,
                corrected_priority TEXT NOT NULL,
                staff_remarks TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (ticket_id) REFERENCES tickets (ticket_id)
            );
            """
        )
        conn.commit()


def _generate_next_ticket_id(conn: sqlite3.Connection) -> str:
    rows = conn.execute("SELECT ticket_id FROM tickets;").fetchall()
    max_num = 0
    for row in rows:
        tid = str(row["ticket_id"])
        parts = tid.split("-")
        if parts and parts[-1].isdigit():
            max_num = max(max_num, int(parts[-1]))
    return f"CH-{max_num + 1:04d}"


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    data = dict(row)
    try:
        data["probabilities"] = json.loads(data.get("probabilities_json") or "{}")
    except json.JSONDecodeError:
        data["probabilities"] = {}
    data["manual_review_flag"] = bool(data.get("manual_review_flag", 0))
    return data


def create_ticket(
    ticket_data: Dict[str, Any],
    db_path: Path | str = DB_PATH,
    duplicate_guard_seconds: int = 15,
) -> Dict[str, Any]:
    """Create a new ticket in SQLite with accidental rapid double-submit protection."""
    init_db(db_path)

    message = str(ticket_data.get("message", "")).strip()
    if not message:
        raise ValueError("Cannot create a ticket for an empty message.")

    msg_hash = _hash_message(message)
    now_str = _utc_now_iso()
    now_dt = _parse_utc_iso(now_str)

    with get_connection(db_path) as conn:
        if duplicate_guard_seconds > 0:
            recent = conn.execute(
                """
                SELECT ticket_id, created_at
                FROM tickets
                WHERE message_hash = ?
                ORDER BY created_at DESC
                LIMIT 1;
                """,
                (msg_hash,),
            ).fetchone()
            if recent is not None:
                recent_dt = _parse_utc_iso(recent["created_at"])
                if recent_dt and now_dt:
                    elapsed = (now_dt - recent_dt).total_seconds()
                    if elapsed < duplicate_guard_seconds:
                        raise ValueError(
                            f"Accidental duplicate submission prevented: an identical query was "
                            f"already submitted as ticket {recent['ticket_id']} ({int(elapsed)}s ago)."
                        )

        ticket_id = _generate_next_ticket_id(conn)
        predicted_category = str(ticket_data["predicted_category"])
        final_category = str(ticket_data.get("final_category") or predicted_category)
        suggested_department = str(
            ticket_data.get("suggested_department")
            or CATEGORY_TO_DEPARTMENT.get(predicted_category, "IT Support")
        )
        assigned_department = str(
            ticket_data.get("assigned_department") or suggested_department
        )
        manual_review_flag = 1 if ticket_data.get("manual_review_flag") else 0
        default_status = "Manual Review" if manual_review_flag else "Assigned"
        status = str(ticket_data.get("status") or default_status)
        if status not in VALID_STATUSES:
            status = default_status

        priority = str(ticket_data.get("priority") or "Medium")
        if priority not in VALID_PRIORITIES:
            priority = "Medium"

        probabilities = ticket_data.get("probabilities") or {}
        probabilities_json = json.dumps(probabilities)

        conn.execute(
            """
            INSERT INTO tickets (
                ticket_id, message, predicted_category, final_category,
                suggested_department, assigned_department, model_score,
                probabilities_json, selected_model, priority, priority_reason,
                status, manual_review_flag, manual_review_reason, secondary_category,
                created_at, updated_at, resolved_at, staff_remarks, resolution_notes,
                message_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                ticket_id,
                message,
                predicted_category,
                final_category,
                suggested_department,
                assigned_department,
                float(ticket_data["model_score"]),
                probabilities_json,
                str(ticket_data.get("selected_model", "Unknown")),
                priority,
                str(ticket_data.get("priority_reason", "")),
                status,
                manual_review_flag,
                str(ticket_data.get("manual_review_reason", "")),
                str(ticket_data.get("secondary_category") or ""),
                now_str,
                now_str,
                "",
                str(ticket_data.get("staff_remarks", "")),
                str(ticket_data.get("resolution_notes", "")),
                msg_hash,
            ),
        )
        conn.commit()
        created = conn.execute(
            "SELECT * FROM tickets WHERE ticket_id = ?;", (ticket_id,)
        ).fetchone()
        return _row_to_dict(created)


def get_ticket(ticket_id: str, db_path: Path | str = DB_PATH) -> Optional[Dict[str, Any]]:
    """Retrieve a single ticket by ticket_id."""
    init_db(db_path)
    if not ticket_id or not str(ticket_id).strip():
        return None
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM tickets WHERE ticket_id = ?;", (str(ticket_id).strip(),)
        ).fetchone()
        return _row_to_dict(row) if row else None


def list_tickets(
    db_path: Path | str = DB_PATH,
    search: str = "",
    category: str = "All",
    department: str = "All",
    priority: str = "All",
    status: str = "All",
    manual_review_only: bool = False,
) -> List[Dict[str, Any]]:
    """Query tickets with parameterized search and filters, newest first."""
    init_db(db_path)
    clauses: List[str] = []
    params: List[Any] = []

    if search and search.strip():
        pattern = f"%{search.strip()}%"
        clauses.append("(ticket_id LIKE ? OR message LIKE ?)")
        params.extend([pattern, pattern])

    if category and category != "All":
        clauses.append("final_category = ?")
        params.append(category)

    if department and department != "All":
        clauses.append("assigned_department = ?")
        params.append(department)

    if priority and priority != "All":
        clauses.append("priority = ?")
        params.append(priority)

    if status and status != "All":
        clauses.append("status = ?")
        params.append(status)

    if manual_review_only:
        clauses.append("(manual_review_flag = 1 OR status = 'Manual Review')")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT * FROM tickets {where_sql} ORDER BY created_at DESC, ticket_id DESC;"

    with get_connection(db_path) as conn:
        rows = conn.execute(query, tuple(params)).fetchall()
        return [_row_to_dict(row) for row in rows]


def update_ticket(
    ticket_id: str,
    db_path: Path | str = DB_PATH,
    final_category: Optional[str] = None,
    assigned_department: Optional[str] = None,
    priority: Optional[str] = None,
    status: Optional[str] = None,
    staff_remarks: Optional[str] = None,
    resolution_notes: Optional[str] = None,
    approve_manual_review: bool = False,
) -> Dict[str, Any]:
    """Update ticket workflow fields while preserving original model predictions for auditing."""
    init_db(db_path)
    existing = get_ticket(ticket_id, db_path=db_path)
    if existing is None:
        raise ValueError(f"Ticket '{ticket_id}' was not found.")

    new_category = final_category if final_category in CATEGORIES else existing["final_category"]
    new_department = (
        assigned_department
        if assigned_department in DEPARTMENTS
        else existing["assigned_department"]
    )
    new_priority = priority if priority in VALID_PRIORITIES else existing["priority"]
    new_status = status if status in VALID_STATUSES else existing["status"]
    new_remarks = existing["staff_remarks"] if staff_remarks is None else str(staff_remarks).strip()
    new_resolution = (
        existing["resolution_notes"]
        if resolution_notes is None
        else str(resolution_notes).strip()
    )

    new_manual_flag = 1 if existing["manual_review_flag"] else 0
    if approve_manual_review:
        new_manual_flag = 0
        if new_status == "Manual Review":
            new_status = "Assigned"
    elif new_status == "Manual Review":
        new_manual_flag = 1

    now_str = _utc_now_iso()
    resolved_at = existing.get("resolved_at", "")
    if new_status == "Resolved" and not resolved_at:
        resolved_at = now_str
    elif new_status != "Resolved":
        resolved_at = ""

    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE tickets
            SET final_category = ?,
                assigned_department = ?,
                priority = ?,
                status = ?,
                manual_review_flag = ?,
                updated_at = ?,
                resolved_at = ?,
                staff_remarks = ?,
                resolution_notes = ?
            WHERE ticket_id = ?;
            """,
            (
                new_category,
                new_department,
                new_priority,
                new_status,
                new_manual_flag,
                now_str,
                resolved_at,
                new_remarks,
                new_resolution,
                ticket_id,
            ),
        )

        # Record staff correction / override separately without retraining the model
        changed_routing = (
            new_category != existing["final_category"]
            or new_department != existing["assigned_department"]
            or new_priority != existing["priority"]
            or (approve_manual_review and new_category != existing["predicted_category"])
        )
        if changed_routing:
            conn.execute(
                """
                INSERT INTO staff_corrections (
                    ticket_id, original_message, original_predicted_category,
                    corrected_category, original_department, corrected_department,
                    original_priority, corrected_priority, staff_remarks, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    ticket_id,
                    existing["message"],
                    existing["predicted_category"],
                    new_category,
                    existing["suggested_department"],
                    new_department,
                    existing["priority"],
                    new_priority,
                    new_remarks,
                    now_str,
                ),
            )

        conn.commit()
        updated = conn.execute(
            "SELECT * FROM tickets WHERE ticket_id = ?;", (ticket_id,)
        ).fetchone()
        return _row_to_dict(updated)


def list_corrections(db_path: Path | str = DB_PATH) -> List[Dict[str, Any]]:
    """Return staff correction audit records stored separately for potential future retraining."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM staff_corrections ORDER BY id DESC;"
        ).fetchall()
        return [dict(row) for row in rows]


def export_tickets_to_csv(
    db_path: Path | str = DB_PATH,
    export_path: Optional[Path | str] = None,
    search: str = "",
    category: str = "All",
    department: str = "All",
    priority: str = "All",
    status: str = "All",
) -> Path:
    """Export filtered tickets to a CSV file and return its path."""
    tickets = list_tickets(
        db_path=db_path,
        search=search,
        category=category,
        department=department,
        priority=priority,
        status=status,
    )

    if export_path is None:
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = EXPORTS_DIR / f"campus_helpdesk_tickets_{stamp}.csv"
    else:
        out_path = Path(export_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "ticket_id",
        "message",
        "predicted_category",
        "final_category",
        "suggested_department",
        "assigned_department",
        "model_score",
        "selected_model",
        "priority",
        "priority_reason",
        "status",
        "manual_review_flag",
        "manual_review_reason",
        "secondary_category",
        "created_at",
        "updated_at",
        "resolved_at",
        "staff_remarks",
        "resolution_notes",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for t in tickets:
            writer.writerow({k: t.get(k, "") for k in fieldnames})

    return out_path
