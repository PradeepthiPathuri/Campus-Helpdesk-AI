"""Campus Helpdesk AI — Multipage Gradio Blocks Application.

Tagline: Understand. Classify. Route. Resolve.
Educational prototype for intelligent student support ticket classification and workflow management.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import (
    build_analytics_figures,
    build_probability_chart,
    compute_analytics_summary,
)
from src.config import (
    CATEGORIES,
    CATEGORY_TO_DEPARTMENT,
    CONFUSION_MATRIX_PNG,
    DB_PATH,
    DEFAULT_DUPLICATE_SIMILARITY_THRESHOLD,
    DEFAULT_MANUAL_REVIEW_THRESHOLD,
    DEPARTMENTS,
    EDA_CATEGORY_SPLIT_PNG,
    EDA_MESSAGE_LENGTH_PNG,
    MODEL_COMPARISON_PNG,
    MODELS_DIR,
    PROBABILITY_DISCLAIMER,
    SELECTED_MODEL_PATH,
    TRAINING_CURVES_PNG,
    VALID_PRIORITIES,
    VALID_STATUSES,
)
from src.ticket_service import TicketService

CUSTOM_CSS = """
:root {
    --navy-900: #0F2547;
    --navy-800: #1E3A5F;
    --navy-700: #2B5B84;
    --slate-900: #0F172A;
    --slate-700: #334155;
    --slate-500: #64748B;
    --slate-200: #E2E8F0;
    --slate-100: #F1F5F9;
    --slate-50: #F8FAFC;
    --white: #FFFFFF;
    --teal-700: #0F766E;
    --amber-700: #B45309;
    --amber-50: #FFFBEB;
    --red-700: #B91C1C;
    --red-50: #FEF2F2;
    --green-700: #15803D;
    --green-50: #F0FDF4;
}

body, .gradio-container {
    background-color: var(--slate-50) !important;
    color: var(--slate-900) !important;
    font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.gradio-container {
    max-width: 1320px !important;
    margin: 0 auto !important;
    padding: 16px 20px 36px 20px !important;
}

.ch-header {
    background: var(--navy-900);
    color: var(--white);
    border-radius: 14px;
    padding: 22px 28px;
    margin-bottom: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    border: 1px solid #1E3A5F;
}

.ch-header h1 {
    margin: 0;
    font-size: 26px;
    font-weight: 700;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
}

.ch-header .ch-tagline {
    margin: 4px 0 0 0;
    font-size: 14px;
    color: #CBD5E1 !important;
    font-weight: 500;
}

.ch-header-badge {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.25);
    color: #F8FAFC;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
}

.ch-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 14px;
    margin: 12px 0 18px 0;
}

.ch-kpi-card {
    background: var(--white);
    border: 1px solid var(--slate-200);
    border-top: 3px solid var(--navy-800);
    border-radius: 12px;
    padding: 16px 18px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}

.ch-kpi-card.amber { border-top-color: #D97706; }
.ch-kpi-card.green { border-top-color: #0F766E; }
.ch-kpi-card.blue { border-top-color: #2563EB; }

.ch-kpi-label {
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--slate-500);
    margin-bottom: 6px;
}

.ch-kpi-value {
    font-size: 28px;
    font-weight: 700;
    color: var(--navy-900);
    line-height: 1.15;
}

.ch-kpi-sub {
    font-size: 12px;
    color: var(--slate-500);
    margin-top: 4px;
}

.ch-card {
    background: var(--white);
    border: 1px solid var(--slate-200);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 14px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}

.ch-card h3 {
    margin: 0 0 10px 0;
    font-size: 16px;
    font-weight: 700;
    color: var(--navy-900);
}

.ch-card p, .ch-card li {
    font-size: 14px;
    color: var(--slate-700);
    line-height: 1.55;
}

.ch-dept-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-top: 8px;
}

.ch-dept-item {
    background: var(--slate-50);
    border: 1px solid var(--slate-200);
    border-radius: 10px;
    padding: 12px 14px;
}

.ch-dept-cat {
    font-size: 12px;
    font-weight: 700;
    color: var(--navy-700);
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.ch-dept-team {
    font-size: 15px;
    font-weight: 700;
    color: var(--slate-900);
    margin-top: 3px;
}

.ch-alert {
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 14px;
    margin-bottom: 12px;
    border: 1px solid transparent;
}

.ch-alert.info { background: #EFF6FF; border-color: #BFDBFE; color: #1E3A8A; }
.ch-alert.success { background: var(--green-50); border-color: #BBF7D0; color: var(--green-700); }
.ch-alert.warning { background: var(--amber-50); border-color: #FDE68A; color: var(--amber-700); }
.ch-alert.error { background: var(--red-50); border-color: #FECACA; color: var(--red-700); }

.ch-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
}

.ch-badge.navy { background: #E0E7FF; color: #1E3A5F; }
.ch-badge.green { background: #DCFCE7; color: #15803D; }
.ch-badge.amber { background: #FEF3C7; color: #B45309; }
.ch-badge.red { background: #FEE2E2; color: #B91C1C; }
.ch-badge.slate { background: #E2E8F0; color: #334155; }

.ch-result-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
    margin: 10px 0 14px 0;
}

.ch-result-box {
    background: var(--slate-50);
    border: 1px solid var(--slate-200);
    border-radius: 10px;
    padding: 12px 14px;
}

.ch-result-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    color: var(--slate-500);
    letter-spacing: 0.04em;
}

.ch-result-val {
    font-size: 17px;
    font-weight: 700;
    color: var(--navy-900);
    margin-top: 4px;
}

.ch-note {
    font-size: 12.5px;
    color: var(--slate-500);
    margin-top: 8px;
}

.ch-workflow-steps {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 10px;
    margin-top: 10px;
}

.ch-step {
    background: var(--slate-50);
    border: 1px solid var(--slate-200);
    border-radius: 10px;
    padding: 12px 14px;
}

.ch-step-num {
    display: inline-block;
    background: var(--navy-800);
    color: #FFFFFF;
    width: 22px;
    height: 22px;
    border-radius: 50%;
    text-align: center;
    line-height: 22px;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 6px;
}

.ch-table-wrap table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
}

.ch-table-wrap th {
    background: var(--navy-900);
    color: #FFFFFF;
    text-align: left;
    padding: 9px 12px;
    font-weight: 600;
}

.ch-table-wrap td {
    padding: 8px 12px;
    border-bottom: 1px solid var(--slate-200);
    color: var(--slate-700);
}

.ch-table-wrap tr:nth-child(even) td {
    background: var(--slate-50);
}

.tabs > .tab-nav button {
    font-weight: 600 !important;
    color: var(--slate-700) !important;
}

.tabs > .tab-nav button.selected {
    color: var(--navy-900) !important;
    border-bottom: 3px solid var(--navy-900) !important;
}
"""

SAMPLE_QUERIES = {
    "Technical": "My Python notebook keeps crashing whenever I run my code.",
    "Attendance": "I attended yesterday's lecture but my attendance is showing absent.",
    "Assessment": "Can I get an extension for submitting my assignment?",
    "Schedule": "What time is our next machine learning session?",
    "Mixed": "My notebook is not working and my assignment submission is tomorrow.",
}

TICKET_TABLE_HEADERS = [
    "Ticket ID",
    "Created At",
    "Message",
    "Final Category",
    "Department",
    "Priority",
    "Status",
    "Model Score",
    "Manual Review",
]

MANUAL_REVIEW_HEADERS = [
    "Ticket ID",
    "Created At",
    "Message",
    "Predicted Category",
    "Model Score",
    "Secondary Category",
    "Priority",
    "Review Reason",
]

CORRECTIONS_HEADERS = [
    "Ticket ID",
    "Original Prediction",
    "Corrected Category",
    "Original Dept",
    "Corrected Dept",
    "Priority",
    "Staff Remarks",
    "Timestamp",
]


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val))


def _priority_badge(priority: str) -> str:
    cls_map = {"Urgent": "red", "High": "amber", "Medium": "navy", "Low": "slate"}
    return f"<span class='ch-badge {cls_map.get(priority, 'slate')}'>{_esc(priority)}</span>"


def _status_badge(status: str) -> str:
    cls_map = {
        "Resolved": "green",
        "Manual Review": "amber",
        "Assigned": "navy",
        "In Progress": "navy",
        "Open": "slate",
    }
    return f"<span class='ch-badge {cls_map.get(status, 'slate')}'>{_esc(status)}</span>"


def _truncate(text: str, max_len: int = 80) -> str:
    s = str(text or "")
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def _render_home_kpis(service: TicketService) -> str:
    summary = compute_analytics_summary(service.db_path)
    meta = service.engine.metadata
    sel_key = meta["selected_model_key"]
    sel_metrics = meta["models"][sel_key]

    return f"""
    <div class="ch-kpi-grid">
        <div class="ch-kpi-card">
            <div class="ch-kpi-label">Total Tickets</div>
            <div class="ch-kpi-value">{summary['total_tickets']}</div>
            <div class="ch-kpi-sub">Stored persistently in local SQLite</div>
        </div>
        <div class="ch-kpi-card blue">
            <div class="ch-kpi-label">Open / Active Tickets</div>
            <div class="ch-kpi-value">{summary['active_unresolved']}</div>
            <div class="ch-kpi-sub">Open: {summary['open_tickets']} · Assigned: {summary['assigned_tickets']} · In Progress: {summary['in_progress_tickets']}</div>
        </div>
        <div class="ch-kpi-card green">
            <div class="ch-kpi-label">Resolved Tickets</div>
            <div class="ch-kpi-value">{summary['resolved_tickets']}</div>
            <div class="ch-kpi-sub">Resolution rate: {summary['resolution_rate_label']}</div>
        </div>
        <div class="ch-kpi-card amber">
            <div class="ch-kpi-label">Manual Review Queue</div>
            <div class="ch-kpi-value">{summary['manual_review_tickets']}</div>
            <div class="ch-kpi-sub">Threshold &lt; {meta['manual_review_threshold']:.2f} or ambiguous</div>
        </div>
        <div class="ch-kpi-card">
            <div class="ch-kpi-label">Selected Classifier</div>
            <div class="ch-kpi-value" style="font-size: 17px; margin-top: 4px;">{_esc(meta['selected_model_name'])}</div>
            <div class="ch-kpi-sub">Val F1: {sel_metrics['val_macro_f1']:.4f} · Test F1: {sel_metrics['test_macro_f1']:.4f}</div>
        </div>
    </div>
    """


def _render_home_static(service: TicketService) -> str:
    meta = service.engine.metadata
    dept_cards = "".join(
        f"""
        <div class="ch-dept-item">
            <div class="ch-dept-cat">{_esc(cat)}</div>
            <div class="ch-dept-team">{_esc(dept)}</div>
        </div>
        """
        for cat, dept in CATEGORY_TO_DEPARTMENT.items()
    )
    return f"""
    <div class="ch-alert info">
        <strong>Educational Prototype Notice:</strong> Campus Helpdesk AI is trained on a 240-record fictional student dataset to assist staff triage and routing. It does not replace human judgement, is not a production helpdesk, and stores no real student records.
    </div>
    <div class="ch-card">
        <h3>Business Problem &amp; Application Overview</h3>
        <p>Colleges receive high volumes of student queries spanning technical issues, attendance records, assessments, and class schedules. Manual reading and forwarding delays student responses and increases staff workload. <strong>Campus Helpdesk AI</strong> analyzes incoming natural-language queries with a trained NLP classifier, recommends the target support team, detects urgency and possible multi-category ambiguity, checks for similar existing tickets, and flags uncertain cases for staff review.</p>
    </div>
    <div class="ch-card">
        <h3>Supported Categories &amp; Routing Departments</h3>
        <div class="ch-dept-grid">{dept_cards}</div>
    </div>
    <div class="ch-card">
        <h3>How Campus Helpdesk AI Works</h3>
        <div class="ch-workflow-steps">
            <div class="ch-step"><div class="ch-step-num">1</div><div><strong>Understand</strong><br/>Validate query and apply the exact training NLP preprocessing pipeline.</div></div>
            <div class="ch-step"><div class="ch-step-num">2</div><div><strong>Classify</strong><br/>Score all 4 categories with {_esc(meta['selected_model_name'])} and inspect top signals.</div></div>
            <div class="ch-step"><div class="ch-step-num">3</div><div><strong>Route</strong><br/>Recommend department, detect priority/ambiguity, and check similar tickets.</div></div>
            <div class="ch-step"><div class="ch-step-num">4</div><div><strong>Resolve</strong><br/>Persist ticket in SQLite, process Manual Review overrides, and track analytics.</div></div>
        </div>
    </div>
    """


def _render_analysis_cards(result: Optional[Dict[str, Any]], banner_html: str = "") -> Tuple[str, str, str, str]:
    """Build HTML panels for Tab 2 analysis output."""
    if not result:
        empty_summary = (
            banner_html
            + "<div class='ch-card'><p style='color:#64748B; margin:0;'>Enter a student query above (or pick a sample query) and click <strong>Analyze Ticket</strong> to inspect the AI classification, priority heuristic, explanation, and routing recommendation before submitting.</p></div>"
        )
        return empty_summary, "", "", ""

    mr_flag = result["manual_review_required"]
    mr_badge = (
        "<span class='ch-badge amber'>Manual Review Required</span>"
        if mr_flag
        else "<span class='ch-badge green'>Ready for Department Routing</span>"
    )
    sec_cat = result.get("possible_secondary_category") or "None detected"
    sec_badge = (
        f"<span class='ch-badge amber'>{_esc(sec_cat)}</span>"
        if result.get("possible_secondary_category")
        else "<span class='ch-badge slate'>None detected</span>"
    )

    alert_box = ""
    if mr_flag:
        alert_box = f"<div class='ch-alert warning'><strong>Manual Review Flagged:</strong> {_esc(result['manual_review_reason'])}</div>"
    else:
        alert_box = f"<div class='ch-alert success'><strong>Routing Recommendation Ready:</strong> {_esc(result['manual_review_reason'])}</div>"

    summary_html = f"""
    {banner_html}
    {alert_box}
    <div class="ch-card">
        <h3>Classification &amp; Routing Summary</h3>
        <div class="ch-result-grid">
            <div class="ch-result-box">
                <div class="ch-result-label">Predicted Category</div>
                <div class="ch-result-val">{_esc(result['predicted_category'])}</div>
            </div>
            <div class="ch-result-box">
                <div class="ch-result-label">Highest Model Score</div>
                <div class="ch-result-val">{result['max_probability']:.1%}</div>
            </div>
            <div class="ch-result-box">
                <div class="ch-result-label">Suggested Department</div>
                <div class="ch-result-val" style="font-size:15px;">{_esc(result['suggested_department'])}</div>
            </div>
            <div class="ch-result-box">
                <div class="ch-result-label">Priority (Rule-Based)</div>
                <div class="ch-result-val">{_priority_badge(result['priority'])}</div>
            </div>
            <div class="ch-result-box">
                <div class="ch-result-label">Possible Secondary Category</div>
                <div class="ch-result-val">{sec_badge}</div>
            </div>
            <div class="ch-result-box">
                <div class="ch-result-label">Review Status</div>
                <div class="ch-result-val">{mr_badge}</div>
            </div>
        </div>
        <p style="margin:6px 0 4px 0;"><strong>Active Model:</strong> {_esc(result['selected_model_name'])}</p>
        <p style="margin:4px 0;"><strong>Priority Reason:</strong> {_esc(result['priority_reason'])}</p>
        <p style="margin:4px 0;"><strong>Multi-Issue Check:</strong> {_esc(result['multi_issue_details']['heuristic_note'])}</p>
        <p class="ch-note">{_esc(PROBABILITY_DISCLAIMER)}</p>
    </div>
    """

    # Explanation card
    exp = result["explanation"]
    feat_badges = ""
    if exp.get("top_features"):
        feat_badges = "<div style='margin-top:8px; display:flex; flex-wrap:wrap; gap:6px;'>" + "".join(
            f"<span class='ch-badge navy'>{_esc(f['feature'])} ({f['contribution']:+.3f})</span>"
            for f in exp["top_features"]
        ) + "</div>"

    explanation_html = f"""
    <div class="ch-card">
        <h3>Explainable AI — {_esc(exp['method'])}</h3>
        <p style="margin:0;">{_esc(exp['summary'])}</p>
        {feat_badges}
    </div>
    """

    # Resolution suggestions card
    primary_items = "".join(f"<li>{_esc(item)}</li>" for item in result["resolution_suggestions"])
    secondary_block = ""
    if result.get("secondary_resolution_suggestions"):
        sec_items = "".join(
            f"<li>{_esc(item)}</li>" for item in result["secondary_resolution_suggestions"]
        )
        secondary_block = (
            f"<p style='margin:10px 0 4px 0;'><strong>Additional Suggestions ({_esc(sec_cat)}):</strong></p>"
            f"<ul style='margin:0 0 8px 18px;'>{sec_items}</ul>"
        )

    resolution_html = f"""
    <div class="ch-card">
        <h3>Suggested Immediate Resolution ({_esc(result['predicted_category'])})</h3>
        <ul style="margin:0 0 8px 18px;">{primary_items}</ul>
        {secondary_block}
        <p class="ch-note">{_esc(result['resolution_disclaimer'])}</p>
    </div>
    """

    # Duplicate check card
    dup = result["duplicate_check"]
    if dup["has_warning"]:
        rows = "".join(
            f"<li><strong>{_esc(m['ticket_id'])}</strong> — Similarity: <strong>{m['similarity_score']:.2f}</strong> | "
            f"Status: {_status_badge(m['status'])} | Category: {_esc(m['final_category'])}<br/>"
            f"<span style='color:#475569;'>\"{_esc(_truncate(m['message'], 120))}\"</span></li>"
            for m in dup["matches"]
        )
        dup_html = f"""
        <div class="ch-alert warning">
            <strong>Similar Existing Ticket Warning:</strong> {_esc(dup['message'])}
            <ul style="margin:8px 0 0 18px;">{rows}</ul>
        </div>
        """
    else:
        dup_html = f"""
        <div class="ch-card">
            <h3>Duplicate Ticket Check (TF-IDF Cosine Similarity)</h3>
            <p style="margin:0; color:#475569;">{_esc(dup['message'])}</p>
        </div>
        """

    return summary_html, explanation_html, resolution_html, dup_html


def _tickets_to_table_rows(tickets: List[Dict[str, Any]]) -> List[List[Any]]:
    return [
        [
            t["ticket_id"],
            t["created_at"],
            _truncate(t["message"], 68),
            t["final_category"],
            t["assigned_department"],
            t["priority"],
            t["status"],
            f"{float(t['model_score']):.2%}",
            "Yes" if t["manual_review_flag"] else "No",
        ]
        for t in tickets
    ]


def _manual_review_to_rows(tickets: List[Dict[str, Any]]) -> List[List[Any]]:
    return [
        [
            t["ticket_id"],
            t["created_at"],
            _truncate(t["message"], 64),
            t["predicted_category"],
            f"{float(t['model_score']):.2%}",
            t.get("secondary_category") or "None",
            t["priority"],
            _truncate(t.get("manual_review_reason") or "", 64),
        ]
        for t in tickets
    ]


def _corrections_to_rows(corrections: List[Dict[str, Any]]) -> List[List[Any]]:
    return [
        [
            c["ticket_id"],
            c["original_predicted_category"],
            c["corrected_category"],
            c["original_department"],
            c["corrected_department"],
            c["corrected_priority"],
            _truncate(c.get("staff_remarks") or "", 55),
            c["created_at"],
        ]
        for c in corrections
    ]


def _render_ticket_detail_card(ticket: Optional[Dict[str, Any]]) -> str:
    if not ticket:
        return "<div class='ch-card'><p style='color:#64748B; margin:0;'>Select a ticket from the dropdown or table to inspect details and update status, routing, or resolution notes.</p></div>"

    mr_tag = (
        "<span class='ch-badge amber'>Flagged</span>"
        if ticket["manual_review_flag"]
        else "<span class='ch-badge green'>Cleared</span>"
    )
    return f"""
    <div class="ch-card">
        <h3>Ticket {_esc(ticket['ticket_id'])} &nbsp; {_status_badge(ticket['status'])} &nbsp; {_priority_badge(ticket['priority'])}</h3>
        <p style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:10px 12px; margin:8px 0 12px 0;">
            <strong>Student Query:</strong> {_esc(ticket['message'])}
        </p>
        <div class="ch-result-grid">
            <div class="ch-result-box"><div class="ch-result-label">Original Prediction (Audit)</div><div class="ch-result-val" style="font-size:15px;">{_esc(ticket['predicted_category'])} ({float(ticket['model_score']):.1%})</div></div>
            <div class="ch-result-box"><div class="ch-result-label">Final Category</div><div class="ch-result-val" style="font-size:15px;">{_esc(ticket['final_category'])}</div></div>
            <div class="ch-result-box"><div class="ch-result-label">Suggested Dept (Audit)</div><div class="ch-result-val" style="font-size:14px;">{_esc(ticket['suggested_department'])}</div></div>
            <div class="ch-result-box"><div class="ch-result-label">Assigned Department</div><div class="ch-result-val" style="font-size:14px;">{_esc(ticket['assigned_department'])}</div></div>
            <div class="ch-result-box"><div class="ch-result-label">Secondary Category</div><div class="ch-result-val" style="font-size:14px;">{_esc(ticket.get('secondary_category') or 'None')}</div></div>
            <div class="ch-result-box"><div class="ch-result-label">Manual Review</div><div class="ch-result-val" style="font-size:14px;">{mr_tag}</div></div>
        </div>
        <p style="margin:6px 0 2px 0; font-size:13px;"><strong>Model Used:</strong> {_esc(ticket['selected_model'])} &nbsp;|&nbsp; <strong>Created:</strong> {_esc(ticket['created_at'])} &nbsp;|&nbsp; <strong>Updated:</strong> {_esc(ticket['updated_at'])}</p>
        <p style="margin:2px 0; font-size:13px;"><strong>Priority Reason:</strong> {_esc(ticket['priority_reason'])}</p>
        <p style="margin:2px 0; font-size:13px;"><strong>Review Reason:</strong> {_esc(ticket.get('manual_review_reason') or 'N/A')}</p>
    </div>
    """


def _render_analytics_kpis(summary: Dict[str, Any]) -> str:
    empty_notice = ""
    if summary["total_tickets"] == 0:
        empty_notice = (
            "<div class='ch-alert info'><strong>No Tickets Stored Yet:</strong> Submit tickets from the "
            "<em>Raise Ticket</em> tab to populate real-time database metrics and charts. No placeholder statistics are displayed.</div>"
        )
    return f"""
    {empty_notice}
    <div class="ch-kpi-grid">
        <div class="ch-kpi-card"><div class="ch-kpi-label">Total Tickets</div><div class="ch-kpi-value">{summary['total_tickets']}</div></div>
        <div class="ch-kpi-card blue"><div class="ch-kpi-label">Open</div><div class="ch-kpi-value">{summary['open_tickets']}</div></div>
        <div class="ch-kpi-card"><div class="ch-kpi-label">Assigned</div><div class="ch-kpi-value">{summary['assigned_tickets']}</div></div>
        <div class="ch-kpi-card"><div class="ch-kpi-label">In Progress</div><div class="ch-kpi-value">{summary['in_progress_tickets']}</div></div>
        <div class="ch-kpi-card green"><div class="ch-kpi-label">Resolved</div><div class="ch-kpi-value">{summary['resolved_tickets']}</div></div>
        <div class="ch-kpi-card amber"><div class="ch-kpi-label">Manual Review</div><div class="ch-kpi-value">{summary['manual_review_tickets']}</div></div>
        <div class="ch-kpi-card green"><div class="ch-kpi-label">Resolution Rate</div><div class="ch-kpi-value">{summary['resolution_rate_label']}</div></div>
        <div class="ch-kpi-card"><div class="ch-kpi-label">Avg Resolution Time</div><div class="ch-kpi-value" style="font-size:21px;">{_esc(summary['avg_resolution_time_label'])}</div></div>
    </div>
    """


def _render_model_insights_html(meta: Dict[str, Any]) -> Tuple[str, str, str]:
    ds = meta["dataset_summary"]
    ml = meta["models"]["logistic_regression"]
    dl = meta["models"]["lstm"]
    sel_name = meta["selected_model_name"]
    conf = meta["selected_confusion_analysis"]

    split_rows = ""
    for sp in ("train", "validation", "test"):
        row = ds["split_by_category"].get(sp, {})
        total_sp = sum(row.values())
        split_rows += (
            f"<tr><td><strong>{sp.title()}</strong></td>"
            f"<td>{row.get('Assessment', 0)}</td>"
            f"<td>{row.get('Attendance', 0)}</td>"
            f"<td>{row.get('Schedule', 0)}</td>"
            f"<td>{row.get('Technical', 0)}</td>"
            f"<td><strong>{total_sp}</strong></td></tr>"
        )

    dataset_html = f"""
    <div class="ch-card">
        <h3>1. Dataset Summary &amp; Leakage Prevention</h3>
        <p><strong>Records:</strong> {ds['rows']} fictional student queries &nbsp;|&nbsp; <strong>Columns:</strong> {', '.join(ds['column_names'])} &nbsp;|&nbsp; <strong>Missing Values:</strong> {sum(ds['null_counts'].values())} &nbsp;|&nbsp; <strong>Exact/Normalized Duplicates:</strong> {ds['duplicate_exact_messages']} / {ds['duplicate_norm_messages']} &nbsp;|&nbsp; <strong>Cross-Split Overlaps:</strong> {sum(ds['cross_split_overlaps'].values())}</p>
        <p><strong>Message Length:</strong> Words min={ds['message_length_overall']['word_min']}, mean={ds['message_length_overall']['word_mean']}, max={ds['message_length_overall']['word_max']} &nbsp;|&nbsp; Characters mean={ds['message_length_overall']['char_mean']}.</p>
        <p><strong>Handling Strategy:</strong> {_esc(ds['handling_strategy'])} All preprocessing (TF-IDF vocabulary and LSTM word index) was fitted strictly on the 160-record training split.</p>
        <div class="ch-table-wrap">
            <table>
                <thead><tr><th>Predefined Split</th><th>Assessment</th><th>Attendance</th><th>Schedule</th><th>Technical</th><th>Total</th></tr></thead>
                <tbody>{split_rows}</tbody>
            </table>
        </div>
    </div>
    <div class="ch-card">
        <h3>2. Model Architectures</h3>
        <p><strong>Machine Learning Baseline:</strong> {_esc(ml['architecture_summary'])}</p>
        <p><strong>Deep Learning Model:</strong> {_esc(dl['architecture_summary'])}</p>
    </div>
    """

    comparison_html = f"""
    <div class="ch-card">
        <h3>3. Validation vs Held-Out Test Comparison</h3>
        <div class="ch-alert info" style="margin-bottom:12px;">
            <strong>Selected Model:</strong> {_esc(sel_name)}<br/>
            <strong>Selection Rule:</strong> {_esc(meta['selection_criterion'])}<br/>
            <strong>Justification:</strong> {_esc(meta['selection_justification'])}
        </div>
        <div class="ch-table-wrap">
            <table>
                <thead>
                    <tr>
                        <th>Model</th>
                        <th>Validation Accuracy (n=32)</th>
                        <th>Validation Macro F1 (Selection Metric)</th>
                        <th>Test Accuracy (n=48, Evaluated Once)</th>
                        <th>Test Macro F1</th>
                        <th>Test Precision</th>
                        <th>Test Recall</th>
                        <th>Selected</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>{_esc(ml['model_name'])}</strong></td>
                        <td>{ml['val_accuracy']:.4f}</td>
                        <td><strong>{ml['val_macro_f1']:.4f}</strong></td>
                        <td>{ml['test_accuracy']:.4f}</td>
                        <td><strong>{ml['test_macro_f1']:.4f}</strong></td>
                        <td>{ml['test_macro_precision']:.4f}</td>
                        <td>{ml['test_macro_recall']:.4f}</td>
                        <td>{"<span class='ch-badge green'>Selected</span>" if meta['selected_model_key'] == 'logistic_regression' else "<span class='ch-badge slate'>Baseline/Alt</span>"}</td>
                    </tr>
                    <tr>
                        <td><strong>{_esc(dl['model_name'])}</strong></td>
                        <td>{dl['val_accuracy']:.4f}</td>
                        <td><strong>{dl['val_macro_f1']:.4f}</strong></td>
                        <td>{dl['test_accuracy']:.4f}</td>
                        <td><strong>{dl['test_macro_f1']:.4f}</strong></td>
                        <td>{dl['test_macro_precision']:.4f}</td>
                        <td>{dl['test_macro_recall']:.4f}</td>
                        <td>{"<span class='ch-badge green'>Selected</span>" if meta['selected_model_key'] == 'lstm' else "<span class='ch-badge slate'>Alt</span>"}</td>
                    </tr>
                </tbody>
            </table>
        </div>
        <p style="margin-top:12px;"><strong>Confusion Analysis ({_esc(sel_name)}):</strong> {_esc(conf['summary'])}</p>
    </div>
    """

    lim_items = "".join(f"<li>{_esc(item)}</li>" for item in meta.get("limitations", []))
    limitations_html = f"""
    <div class="ch-card">
        <h3>4. Manual-Review Threshold &amp; Model Limitations</h3>
        <p><strong>Manual-Review Threshold ({meta['manual_review_threshold']:.2f} default):</strong> Whenever the highest predicted class probability falls below the configured threshold (default 0.60) — or when heuristic multi-issue checks detect mixed-category signals — the ticket is flagged for staff verification in the <em>Manual Review</em> tab. This threshold is a practical routing rule, not a calibrated statistical confidence guarantee.</p>
        <p><strong>Known Limitations:</strong></p>
        <ul style="margin:4px 0 0 18px;">{lim_items}</ul>
    </div>
    """

    return dataset_html, comparison_html, limitations_html


def create_app(
    db_path: Path | str = DB_PATH,
    models_dir: Path | str = MODELS_DIR,
) -> gr.Blocks:
    """Create and configure the full Gradio Blocks interface."""
    service = TicketService(db_path=db_path, models_dir=models_dir)
    meta = service.engine.metadata
    sel_key = meta["selected_model_key"]
    sel_report_text = (
        f"=== VALIDATION CLASSIFICATION REPORT ({meta['selected_model_name']}, n=32) ===\n"
        + meta["models"][sel_key]["val_classification_report_text"]
        + f"\n=== HELD-OUT TEST CLASSIFICATION REPORT ({meta['selected_model_name']}, n=48) ===\n"
        + meta["models"][sel_key]["test_classification_report_text"]
    )
    insights_ds_html, insights_comp_html, insights_lim_html = _render_model_insights_html(meta)

    def _safe_img(path: Path) -> Optional[str]:
        return str(path) if path.exists() else None

    def _load_mr_tickets(scope: str) -> List[Dict[str, Any]]:
        if scope == "All Tickets (Inspect / Re-review)":
            return service.list_tickets(manual_review_only=False)
        return service.list_tickets(manual_review_only=True)

    def _render_mr_empty_banner(mr_tickets: List[Dict[str, Any]], scope: str) -> str:
        if mr_tickets:
            return ""
        if scope == "All Tickets (Inspect / Re-review)":
            return (
                "<div class='ch-alert info'><strong>No Tickets Yet:</strong> Submit a ticket in the "
                "<em>Raise Ticket</em> tab to inspect and review it here.</div>"
            )
        return (
            "<div class='ch-alert success'><strong>Queue Clear — 0 Pending Manual Review Tickets:</strong> "
            "All flagged tickets have been reviewed. To test manual review, submit a mixed or low-score query "
            "in <em>Raise Ticket</em> (e.g., click <strong>Mixed / Ambiguous → Analyze Ticket → Submit Ticket</strong>), "
            "or switch the view filter above to <strong>All Tickets (Inspect / Re-review)</strong> to inspect or re-route existing tickets.</div>"
        )

    # Shared refresh helper across tabs (keeps tables, selectors, AND detail panels in sync)
    def refresh_all_views(
        search: str = "",
        cat_f: str = "All",
        dept_f: str = "All",
        prio_f: str = "All",
        stat_f: str = "All",
        mr_scope: str = "Pending Manual Review",
        keep_ticket_id: Optional[str] = None,
        keep_mr_id: Optional[str] = None,
    ):
        home_kpis = _render_home_kpis(service)
        tickets = service.list_tickets(
            search=search, category=cat_f, department=dept_f, priority=prio_f, status=stat_f
        )
        t_rows = _tickets_to_table_rows(tickets)
        t_ids = [t["ticket_id"] for t in tickets]
        selected_tid = (
            keep_ticket_id if keep_ticket_id in t_ids else (t_ids[0] if t_ids else None)
        )
        selected_t = next((t for t in tickets if t["ticket_id"] == selected_tid), None)

        mr_tickets = _load_mr_tickets(mr_scope)
        mr_rows = _manual_review_to_rows(mr_tickets)
        mr_ids = [t["ticket_id"] for t in mr_tickets]
        selected_mrid = (
            keep_mr_id if keep_mr_id in mr_ids else (mr_ids[0] if mr_ids else None)
        )
        selected_mr = next((t for t in mr_tickets if t["ticket_id"] == selected_mrid), None)
        mr_banner = _render_mr_empty_banner(mr_tickets, mr_scope)

        summary = compute_analytics_summary(service.db_path)
        analytics_kpis = _render_analytics_kpis(summary)
        figs = build_analytics_figures(summary)
        corr_rows = _corrections_to_rows(service.list_corrections())

        return (
            home_kpis,
            t_rows,
            gr.update(choices=t_ids, value=selected_tid),
            _render_ticket_detail_card(selected_t),
            selected_t["final_category"] if selected_t else CATEGORIES[0],
            selected_t["assigned_department"] if selected_t else DEPARTMENTS[0],
            selected_t["priority"] if selected_t else "Medium",
            selected_t["status"] if selected_t else "Assigned",
            selected_t["staff_remarks"] if selected_t else "",
            selected_t["resolution_notes"] if selected_t else "",
            mr_banner,
            mr_rows,
            gr.update(choices=mr_ids, value=selected_mrid),
            _render_ticket_detail_card(selected_mr),
            build_probability_chart(selected_mr["probabilities"] if selected_mr else {}),
            selected_mr["final_category"] if selected_mr else CATEGORIES[0],
            selected_mr["assigned_department"] if selected_mr else DEPARTMENTS[0],
            selected_mr["priority"] if selected_mr else "Medium",
            selected_mr["staff_remarks"] if selected_mr else "",
            analytics_kpis,
            figs["category"],
            figs["department"],
            figs["priority"],
            figs["status"],
            figs["trend"],
            corr_rows,
        )

    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
    ).set(
        button_primary_background_fill="#1E3A5F",
        button_primary_background_fill_hover="#0F2547",
        button_primary_text_color="#FFFFFF",
    )

    with gr.Blocks(
        title="Campus Helpdesk AI — Student Support & Ticket Management",
        theme=theme,
        css=CUSTOM_CSS,
    ) as demo:
        # Persistent per-session analysis state (prevents stale or unanalyzed submission)
        analysis_state = gr.State(value=None)

        gr.HTML(
            f"""
            <div class="ch-header">
                <div>
                    <h1>Campus Helpdesk AI</h1>
                    <div class="ch-tagline">Intelligent Student Support and Ticket Management System &nbsp;·&nbsp; Understand. Classify. Route. Resolve.</div>
                </div>
                <div class="ch-header-badge">Active Classifier: {_esc(meta['selected_model_name'])}</div>
            </div>
            """
        )

        with gr.Tabs() as tabs:
            # ================================================================
            # TAB 1 — HOME
            # ================================================================
            with gr.Tab("Home", id="tab_home") as tab_home:
                with gr.Row():
                    home_refresh_btn = gr.Button("Refresh Dashboard", size="sm")
                home_kpi_html = gr.HTML(value=_render_home_kpis(service))
                gr.HTML(value=_render_home_static(service))

            # ================================================================
            # TAB 2 — RAISE TICKET
            # ================================================================
            with gr.Tab("Raise Ticket", id="tab_raise"):
                gr.HTML(
                    "<div class='ch-alert info'><strong>Step 1:</strong> Enter a student query and click <strong>Analyze Ticket</strong> (does not save to the database). "
                    "<strong>Step 2:</strong> Review the AI prediction, explanation, and suggestions, then click <strong>Submit Ticket</strong> to create a persistent ticket record.</div>"
                )
                with gr.Row():
                    with gr.Column(scale=7):
                        query_input = gr.Textbox(
                            label="Student Support Query",
                            placeholder="Describe your issue (e.g., 'My Python notebook keeps crashing whenever I run my code.')",
                            lines=4,
                        )
                        with gr.Row():
                            analyze_btn = gr.Button("Analyze Ticket", variant="primary")
                            submit_btn = gr.Button("Submit Ticket", variant="secondary")
                            clear_btn = gr.Button("Clear")

                        gr.Markdown("**Sample Fictional Queries (click to populate):**")
                        with gr.Row():
                            sample_tech_btn = gr.Button("Technical", size="sm")
                            sample_att_btn = gr.Button("Attendance", size="sm")
                            sample_ass_btn = gr.Button("Assessment", size="sm")
                            sample_sch_btn = gr.Button("Schedule", size="sm")
                            sample_mix_btn = gr.Button("Mixed / Ambiguous", size="sm")

                    with gr.Column(scale=5):
                        with gr.Accordion("Routing & Detection Thresholds", open=True):
                            mr_threshold_slider = gr.Slider(
                                minimum=0.30,
                                maximum=0.90,
                                step=0.05,
                                value=DEFAULT_MANUAL_REVIEW_THRESHOLD,
                                label="Manual-Review Score Threshold (default 0.60)",
                                info="Queries with max model score below this threshold are flagged for Manual Review.",
                            )
                            dup_threshold_slider = gr.Slider(
                                minimum=0.30,
                                maximum=0.90,
                                step=0.05,
                                value=DEFAULT_DUPLICATE_SIMILARITY_THRESHOLD,
                                label="Duplicate Cosine Similarity Threshold (default 0.55)",
                                info="Existing tickets above this TF-IDF similarity score trigger a duplicate warning.",
                            )

                raise_summary_html = gr.HTML(value=_render_analysis_cards(None)[0])
                with gr.Row():
                    with gr.Column(scale=6):
                        prob_plot = gr.Plot(value=build_probability_chart({}), label="Category Probabilities")
                    with gr.Column(scale=6):
                        raise_explanation_html = gr.HTML(value="")
                        raise_dup_html = gr.HTML(value="")
                raise_resolution_html = gr.HTML(value="")

            # ================================================================
            # TAB 3 — TICKET HISTORY
            # ================================================================
            with gr.Tab("Ticket History", id="tab_history") as tab_history:
                gr.HTML(
                    "<div class='ch-alert info'><strong>Demonstration Staff Controls:</strong> Search, filter, inspect, update, and export tickets persisted in local SQLite. Staff controls are open for educational demonstration (no authentication layer).</div>"
                )
                with gr.Row():
                    hist_search = gr.Textbox(
                        label="Search by Ticket ID or Message",
                        placeholder="e.g., CH-0001 or notebook",
                        scale=3,
                    )
                    hist_cat_filter = gr.Dropdown(
                        choices=["All"] + CATEGORIES, value="All", label="Category", scale=2
                    )
                    hist_dept_filter = gr.Dropdown(
                        choices=["All"] + DEPARTMENTS, value="All", label="Department", scale=2
                    )
                    hist_prio_filter = gr.Dropdown(
                        choices=["All"] + VALID_PRIORITIES, value="All", label="Priority", scale=2
                    )
                    hist_status_filter = gr.Dropdown(
                        choices=["All"] + VALID_STATUSES, value="All", label="Status", scale=2
                    )
                with gr.Row():
                    hist_refresh_btn = gr.Button("Refresh Tickets", variant="primary", size="sm")
                    hist_export_btn = gr.Button("Export Filtered CSV", variant="secondary", size="sm")
                    hist_csv_file = gr.File(label="Exported CSV File", interactive=False, visible=True)

                init_tickets = service.list_tickets()
                init_ticket_ids = [t["ticket_id"] for t in init_tickets]

                hist_table = gr.Dataframe(
                    headers=TICKET_TABLE_HEADERS,
                    value=_tickets_to_table_rows(init_tickets),
                    interactive=False,
                    wrap=True,
                    label="Submitted Tickets (newest first)",
                )

                gr.Markdown("### Ticket Details & Staff Management")
                with gr.Row():
                    with gr.Column(scale=6):
                        hist_ticket_selector = gr.Dropdown(
                            choices=init_ticket_ids,
                            value=init_ticket_ids[0] if init_ticket_ids else None,
                            label="Select Ticket ID",
                            interactive=True,
                            filterable=False,
                            allow_custom_value=False,
                        )
                        hist_detail_html = gr.HTML(
                            value=_render_ticket_detail_card(init_tickets[0] if init_tickets else None)
                        )
                    with gr.Column(scale=6):
                        hist_edit_status_msg = gr.HTML(value="")
                        with gr.Row():
                            hist_edit_cat = gr.Dropdown(
                                choices=CATEGORIES,
                                value=init_tickets[0]["final_category"] if init_tickets else CATEGORIES[0],
                                label="Final Category (preserves original prediction)",
                            )
                            hist_edit_dept = gr.Dropdown(
                                choices=DEPARTMENTS,
                                value=init_tickets[0]["assigned_department"] if init_tickets else DEPARTMENTS[0],
                                label="Assigned Department",
                            )
                        with gr.Row():
                            hist_edit_prio = gr.Dropdown(
                                choices=VALID_PRIORITIES,
                                value=init_tickets[0]["priority"] if init_tickets else "Medium",
                                label="Priority",
                            )
                            hist_edit_status = gr.Dropdown(
                                choices=VALID_STATUSES,
                                value=init_tickets[0]["status"] if init_tickets else "Assigned",
                                label="Ticket Status",
                            )
                        hist_edit_remarks = gr.Textbox(
                            label="Staff Remarks",
                            value=init_tickets[0]["staff_remarks"] if init_tickets else "",
                            lines=2,
                            placeholder="Add triage observations or routing justification...",
                        )
                        hist_edit_resolution = gr.Textbox(
                            label="Resolution Notes",
                            value=init_tickets[0]["resolution_notes"] if init_tickets else "",
                            lines=2,
                            placeholder="Document actions taken to resolve the student's issue...",
                        )
                        hist_update_btn = gr.Button("Save Ticket Updates", variant="primary")

            # ================================================================
            # TAB 4 — MANUAL REVIEW
            # ================================================================
            with gr.Tab("Manual Review", id="tab_manual_review") as tab_manual_review:
                gr.HTML(
                    "<div class='ch-alert warning'><strong>Human-in-the-Loop Manual Review Queue:</strong> Tickets flagged due to low model probability or mixed-category ambiguity appear here. Staff decisions preserve the original AI prediction and log corrections separately for auditing (the model is never automatically retrained).</div>"
                )
                with gr.Row():
                    mr_scope_radio = gr.Radio(
                        choices=[
                            "Pending Manual Review",
                            "All Tickets (Inspect / Re-review)",
                        ],
                        value="Pending Manual Review",
                        label="Queue Filter",
                        scale=4,
                    )
                    mr_refresh_btn = gr.Button("Refresh Manual Review Queue", size="sm", scale=1)

                init_mr = _load_mr_tickets("Pending Manual Review")
                init_mr_ids = [t["ticket_id"] for t in init_mr]
                mr_empty_banner = gr.HTML(
                    value=_render_mr_empty_banner(init_mr, "Pending Manual Review")
                )

                mr_table = gr.Dataframe(
                    headers=MANUAL_REVIEW_HEADERS,
                    value=_manual_review_to_rows(init_mr),
                    interactive=False,
                    wrap=True,
                    label="Manual Review Tickets (click a row or use the dropdown below)",
                )

                with gr.Row():
                    with gr.Column(scale=6):
                        mr_selector = gr.Dropdown(
                            choices=init_mr_ids,
                            value=init_mr_ids[0] if init_mr_ids else None,
                            label="Select Ticket to Review",
                            info="Choose a ticket ID from the list or click any row in the table above.",
                            interactive=True,
                            filterable=False,
                            allow_custom_value=False,
                        )
                        mr_detail_html = gr.HTML(
                            value=_render_ticket_detail_card(init_mr[0] if init_mr else None)
                        )
                        mr_prob_plot = gr.Plot(
                            value=build_probability_chart(init_mr[0]["probabilities"] if init_mr else {}),
                            label="Ticket Model Probabilities",
                        )
                    with gr.Column(scale=6):
                        mr_action_msg = gr.HTML(value="")
                        mr_cat_dropdown = gr.Dropdown(
                            choices=CATEGORIES,
                            value=init_mr[0]["final_category"] if init_mr else CATEGORIES[0],
                            label="Approved / Corrected Category",
                        )
                        mr_dept_dropdown = gr.Dropdown(
                            choices=DEPARTMENTS,
                            value=init_mr[0]["assigned_department"] if init_mr else DEPARTMENTS[0],
                            label="Target Support Department",
                        )
                        mr_prio_dropdown = gr.Dropdown(
                            choices=VALID_PRIORITIES,
                            value=init_mr[0]["priority"] if init_mr else "Medium",
                            label="Priority",
                        )
                        mr_remarks_input = gr.Textbox(
                            label="Coordinator Review Remarks",
                            lines=3,
                            value=init_mr[0]["staff_remarks"] if init_mr else "",
                            placeholder="Explain why the category/department was confirmed or corrected...",
                        )
                        mr_approve_btn = gr.Button("Approve & Route Ticket", variant="primary")

            # ================================================================
            # TAB 5 — ANALYTICS DASHBOARD
            # ================================================================
            with gr.Tab("Analytics Dashboard", id="tab_analytics") as tab_analytics:
                analytics_refresh_btn = gr.Button("Refresh Analytics", size="sm")
                init_summary = compute_analytics_summary(service.db_path)
                init_figs = build_analytics_figures(init_summary)

                analytics_kpi_html = gr.HTML(value=_render_analytics_kpis(init_summary))
                with gr.Row():
                    fig_cat_plot = gr.Plot(value=init_figs["category"])
                    fig_dept_plot = gr.Plot(value=init_figs["department"])
                with gr.Row():
                    fig_prio_plot = gr.Plot(value=init_figs["priority"])
                    fig_status_plot = gr.Plot(value=init_figs["status"])
                fig_trend_plot = gr.Plot(value=init_figs["trend"])

                gr.Markdown("### Staff Correction Audit Log (Stored Separately — No Auto-Retraining)")
                corr_table = gr.Dataframe(
                    headers=CORRECTIONS_HEADERS,
                    value=_corrections_to_rows(service.list_corrections()),
                    interactive=False,
                    wrap=True,
                )

            # ================================================================
            # TAB 6 — MODEL INSIGHTS
            # ================================================================
            with gr.Tab("Model Insights", id="tab_insights"):
                gr.HTML(value=insights_ds_html)
                with gr.Row():
                    gr.Image(
                        value=_safe_img(EDA_CATEGORY_SPLIT_PNG),
                        label="Category & Split Distribution (EDA)",
                        interactive=False,
                    )
                    gr.Image(
                        value=_safe_img(EDA_MESSAGE_LENGTH_PNG),
                        label="Category-Wise Message Length Analysis (EDA)",
                        interactive=False,
                    )

                gr.HTML(value=insights_comp_html)
                with gr.Row():
                    gr.Image(
                        value=_safe_img(MODEL_COMPARISON_PNG),
                        label="Validation vs Held-Out Test Comparison",
                        interactive=False,
                    )
                    gr.Image(
                        value=_safe_img(CONFUSION_MATRIX_PNG),
                        label=f"Held-Out Test Confusion Matrix ({meta['selected_model_name']})",
                        interactive=False,
                    )
                gr.Image(
                    value=_safe_img(TRAINING_CURVES_PNG),
                    label="LSTM Training vs Validation Accuracy & Loss Curves (10 Epochs)",
                    interactive=False,
                )
                gr.Code(
                    value=sel_report_text,
                    label="Actual Classification Reports (Validation & Held-Out Test)",
                    language=None,
                    interactive=False,
                )
                gr.HTML(value=insights_lim_html)

        # ====================================================================
        # EVENT HANDLERS
        # ====================================================================

        def on_analyze(query: str, mr_thresh: float, dup_thresh: float):
            try:
                result = service.analyze_query(
                    message=query,
                    manual_review_threshold=float(mr_thresh),
                    duplicate_threshold=float(dup_thresh),
                )
                sum_h, exp_h, res_h, dup_h = _render_analysis_cards(result)
                return (
                    result,
                    sum_h,
                    build_probability_chart(result["probabilities"]),
                    exp_h,
                    res_h,
                    dup_h,
                )
            except ValueError as exc:
                err_banner = f"<div class='ch-alert error'><strong>Input Validation Error:</strong> {_esc(exc)}</div>"
                sum_h, exp_h, res_h, dup_h = _render_analysis_cards(None, banner_html=err_banner)
                return None, sum_h, build_probability_chart({}), exp_h, res_h, dup_h
            except Exception as exc:
                err_banner = f"<div class='ch-alert error'><strong>Analysis Error:</strong> {_esc(exc)}</div>"
                sum_h, exp_h, res_h, dup_h = _render_analysis_cards(None, banner_html=err_banner)
                return None, sum_h, build_probability_chart({}), exp_h, res_h, dup_h

        def on_query_edit(_query: str):
            # Invalidate stale analysis state whenever the user edits the query text
            return None

        def on_clear():
            sum_h, exp_h, res_h, dup_h = _render_analysis_cards(None)
            return "", None, sum_h, build_probability_chart({}), exp_h, res_h, dup_h

        def on_submit(
            query: str,
            state: Optional[Dict[str, Any]],
            h_search: str,
            h_cat: str,
            h_dept: str,
            h_prio: str,
            h_stat: str,
            mr_scope: str,
        ):
            try:
                created = service.submit_ticket(current_message=query, analysis_result=state)
                ok_banner = (
                    f"<div class='ch-alert success'><strong>Ticket {_esc(created['ticket_id'])} Created!</strong> "
                    f"Status: {_status_badge(created['status'])} &nbsp;|&nbsp; "
                    f"Routed to: <strong>{_esc(created['assigned_department'])}</strong> &nbsp;|&nbsp; "
                    f"Priority: {_priority_badge(created['priority'])}. "
                    f"You can track or manage this ticket in <em>Ticket History</em>"
                    f"{' or <em>Manual Review</em>' if created['manual_review_flag'] else ''}.</div>"
                )
                sum_h, exp_h, res_h, dup_h = _render_analysis_cards(state, banner_html=ok_banner)
                refreshed = refresh_all_views(
                    h_search, h_cat, h_dept, h_prio, h_stat, mr_scope=mr_scope
                )
                # Clear state after submission so double-clicking Submit does not create duplicate tickets
                return (None, sum_h, exp_h, res_h, dup_h, *refreshed)
            except ValueError as exc:
                err_banner = f"<div class='ch-alert error'><strong>Cannot Submit Ticket:</strong> {_esc(exc)}</div>"
                sum_h, exp_h, res_h, dup_h = _render_analysis_cards(state, banner_html=err_banner)
                refreshed = refresh_all_views(
                    h_search, h_cat, h_dept, h_prio, h_stat, mr_scope=mr_scope
                )
                return (state, sum_h, exp_h, res_h, dup_h, *refreshed)

        def on_filter_tickets(search: str, cat_f: str, dept_f: str, prio_f: str, stat_f: str):
            tickets = service.list_tickets(
                search=search, category=cat_f, department=dept_f, priority=prio_f, status=stat_f
            )
            ids = [t["ticket_id"] for t in tickets]
            first = tickets[0] if tickets else None
            return (
                _tickets_to_table_rows(tickets),
                gr.update(choices=ids, value=ids[0] if ids else None),
                _render_ticket_detail_card(first),
                first["final_category"] if first else CATEGORIES[0],
                first["assigned_department"] if first else DEPARTMENTS[0],
                first["priority"] if first else "Medium",
                first["status"] if first else "Assigned",
                first["staff_remarks"] if first else "",
                first["resolution_notes"] if first else "",
            )

        def on_select_ticket(ticket_id: Optional[str]):
            t = service.get_ticket(ticket_id) if ticket_id else None
            return (
                _render_ticket_detail_card(t),
                t["final_category"] if t else CATEGORIES[0],
                t["assigned_department"] if t else DEPARTMENTS[0],
                t["priority"] if t else "Medium",
                t["status"] if t else "Assigned",
                t["staff_remarks"] if t else "",
                t["resolution_notes"] if t else "",
                "",
            )

        def on_table_row_select(evt: gr.SelectData, table_data: Any):
            try:
                row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
                if hasattr(table_data, "iloc"):
                    ticket_id = str(table_data.iloc[row_idx, 0])
                else:
                    ticket_id = str(table_data[row_idx][0])
                t = service.get_ticket(ticket_id)
                if t:
                    return (
                        ticket_id,
                        _render_ticket_detail_card(t),
                        t["final_category"],
                        t["assigned_department"],
                        t["priority"],
                        t["status"],
                        t["staff_remarks"],
                        t["resolution_notes"],
                        "",
                    )
            except Exception:
                pass
            return (gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), "")

        def on_hist_category_change(new_cat: str):
            return CATEGORY_TO_DEPARTMENT.get(new_cat, DEPARTMENTS[0])

        def on_update_ticket(
            ticket_id: Optional[str],
            new_cat: str,
            new_dept: str,
            new_prio: str,
            new_status: str,
            remarks: str,
            res_notes: str,
            h_search: str,
            h_cat: str,
            h_dept: str,
            h_prio: str,
            h_stat: str,
            mr_scope: str,
        ):
            if not ticket_id:
                msg = "<div class='ch-alert error'>Please select a ticket first.</div>"
                refreshed = refresh_all_views(
                    h_search, h_cat, h_dept, h_prio, h_stat, mr_scope=mr_scope
                )
                return (msg, *refreshed)
            try:
                updated = service.update_ticket_workflow(
                    ticket_id=ticket_id,
                    final_category=new_cat,
                    assigned_department=new_dept,
                    priority=new_prio,
                    status=new_status,
                    staff_remarks=remarks,
                    resolution_notes=res_notes,
                )
                msg = f"<div class='ch-alert success'><strong>{_esc(updated['ticket_id'])} Updated:</strong> Category={_esc(updated['final_category'])}, Dept={_esc(updated['assigned_department'])}, Status={_esc(updated['status'])}.</div>"
                refreshed = refresh_all_views(
                    h_search,
                    h_cat,
                    h_dept,
                    h_prio,
                    h_stat,
                    mr_scope=mr_scope,
                    keep_ticket_id=ticket_id,
                )
                return (msg, *refreshed)
            except Exception as exc:
                msg = f"<div class='ch-alert error'><strong>Update Failed:</strong> {_esc(exc)}</div>"
                refreshed = refresh_all_views(
                    h_search,
                    h_cat,
                    h_dept,
                    h_prio,
                    h_stat,
                    mr_scope=mr_scope,
                    keep_ticket_id=ticket_id,
                )
                return (msg, *refreshed)

        def on_export_csv(search: str, cat_f: str, dept_f: str, prio_f: str, stat_f: str):
            path = service.export_csv(
                search=search, category=cat_f, department=dept_f, priority=prio_f, status=stat_f
            )
            return str(path)

        def on_select_mr_ticket(ticket_id: Optional[str]):
            t = service.get_ticket(ticket_id) if ticket_id else None
            return (
                _render_ticket_detail_card(t),
                build_probability_chart(t["probabilities"] if t else {}),
                t["final_category"] if t else CATEGORIES[0],
                t["assigned_department"] if t else DEPARTMENTS[0],
                t["priority"] if t else "Medium",
                t["staff_remarks"] if t else "",
                "",
            )

        def on_mr_table_row_select(evt: gr.SelectData, table_data: Any):
            try:
                row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
                if hasattr(table_data, "iloc"):
                    ticket_id = str(table_data.iloc[row_idx, 0])
                else:
                    ticket_id = str(table_data[row_idx][0])
                t = service.get_ticket(ticket_id)
                if t:
                    return (
                        ticket_id,
                        _render_ticket_detail_card(t),
                        build_probability_chart(t["probabilities"]),
                        t["final_category"],
                        t["assigned_department"],
                        t["priority"],
                        t["staff_remarks"],
                        "",
                    )
            except Exception:
                pass
            return (
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                "",
            )

        def on_approve_mr(
            ticket_id: Optional[str],
            new_cat: str,
            new_dept: str,
            new_prio: str,
            remarks: str,
            h_search: str,
            h_cat: str,
            h_dept: str,
            h_prio: str,
            h_stat: str,
            mr_scope: str,
        ):
            if not ticket_id:
                msg = (
                    "<div class='ch-alert error'>No ticket selected for manual review. "
                    "Submit a mixed/low-score query in <em>Raise Ticket</em> or switch Queue Filter to "
                    "<strong>All Tickets (Inspect / Re-review)</strong>.</div>"
                )
                refreshed = refresh_all_views(
                    h_search, h_cat, h_dept, h_prio, h_stat, mr_scope=mr_scope
                )
                return (msg, *refreshed)
            try:
                updated = service.update_ticket_workflow(
                    ticket_id=ticket_id,
                    final_category=new_cat,
                    assigned_department=new_dept,
                    priority=new_prio,
                    status="Assigned",
                    staff_remarks=remarks,
                    approve_manual_review=True,
                )
                msg = (
                    f"<div class='ch-alert success'><strong>{_esc(updated['ticket_id'])} Approved &amp; Routed:</strong> "
                    f"Assigned to <strong>{_esc(updated['assigned_department'])}</strong> ({_esc(updated['final_category'])}). "
                    f"Original prediction ({_esc(updated['predicted_category'])}) preserved for audit.</div>"
                )
                refreshed = refresh_all_views(
                    h_search,
                    h_cat,
                    h_dept,
                    h_prio,
                    h_stat,
                    mr_scope=mr_scope,
                    keep_mr_id=ticket_id if mr_scope == "All Tickets (Inspect / Re-review)" else None,
                )
                return (msg, *refreshed)
            except Exception as exc:
                msg = f"<div class='ch-alert error'><strong>Approval Failed:</strong> {_esc(exc)}</div>"
                refreshed = refresh_all_views(
                    h_search, h_cat, h_dept, h_prio, h_stat, mr_scope=mr_scope
                )
                return (msg, *refreshed)

        all_refresh_outputs = [
            home_kpi_html,
            hist_table,
            hist_ticket_selector,
            hist_detail_html,
            hist_edit_cat,
            hist_edit_dept,
            hist_edit_prio,
            hist_edit_status,
            hist_edit_remarks,
            hist_edit_resolution,
            mr_empty_banner,
            mr_table,
            mr_selector,
            mr_detail_html,
            mr_prob_plot,
            mr_cat_dropdown,
            mr_dept_dropdown,
            mr_prio_dropdown,
            mr_remarks_input,
            analytics_kpi_html,
            fig_cat_plot,
            fig_dept_plot,
            fig_prio_plot,
            fig_status_plot,
            fig_trend_plot,
            corr_table,
        ]
        filter_inputs = [hist_search, hist_cat_filter, hist_dept_filter, hist_prio_filter, hist_status_filter]
        refresh_inputs = filter_inputs + [mr_scope_radio]

        # Wire Tab 1 + Page Load + Tab Select auto-refresh
        home_refresh_btn.click(
            fn=lambda s, c, d, p, st, mrs: refresh_all_views(s, c, d, p, st, mr_scope=mrs),
            inputs=refresh_inputs,
            outputs=all_refresh_outputs,
        )
        demo.load(
            fn=lambda s, c, d, p, st, mrs: refresh_all_views(s, c, d, p, st, mr_scope=mrs),
            inputs=refresh_inputs,
            outputs=all_refresh_outputs,
        )
        for live_tab in (tab_home, tab_history, tab_manual_review, tab_analytics):
            live_tab.select(
                fn=lambda s, c, d, p, st, mrs: ("", *refresh_all_views(s, c, d, p, st, mr_scope=mrs)),
                inputs=refresh_inputs,
                outputs=[mr_action_msg] + all_refresh_outputs,
            )

        # Wire Tab 2
        analyze_btn.click(
            fn=on_analyze,
            inputs=[query_input, mr_threshold_slider, dup_threshold_slider],
            outputs=[
                analysis_state,
                raise_summary_html,
                prob_plot,
                raise_explanation_html,
                raise_resolution_html,
                raise_dup_html,
            ],
        )
        query_input.input(fn=on_query_edit, inputs=[query_input], outputs=[analysis_state])
        clear_btn.click(
            fn=on_clear,
            inputs=[],
            outputs=[
                query_input,
                analysis_state,
                raise_summary_html,
                prob_plot,
                raise_explanation_html,
                raise_resolution_html,
                raise_dup_html,
            ],
        )
        submit_btn.click(
            fn=on_submit,
            inputs=[query_input, analysis_state] + refresh_inputs,
            outputs=[
                analysis_state,
                raise_summary_html,
                raise_explanation_html,
                raise_resolution_html,
                raise_dup_html,
            ]
            + all_refresh_outputs,
        )

        # Sample query buttons (populate input & clear stale state)
        sample_tech_btn.click(fn=lambda: (SAMPLE_QUERIES["Technical"], None), outputs=[query_input, analysis_state])
        sample_att_btn.click(fn=lambda: (SAMPLE_QUERIES["Attendance"], None), outputs=[query_input, analysis_state])
        sample_ass_btn.click(fn=lambda: (SAMPLE_QUERIES["Assessment"], None), outputs=[query_input, analysis_state])
        sample_sch_btn.click(fn=lambda: (SAMPLE_QUERIES["Schedule"], None), outputs=[query_input, analysis_state])
        sample_mix_btn.click(fn=lambda: (SAMPLE_QUERIES["Mixed"], None), outputs=[query_input, analysis_state])

        # Wire Tab 3
        hist_filter_outputs = [
            hist_table,
            hist_ticket_selector,
            hist_detail_html,
            hist_edit_cat,
            hist_edit_dept,
            hist_edit_prio,
            hist_edit_status,
            hist_edit_remarks,
            hist_edit_resolution,
        ]
        hist_refresh_btn.click(fn=on_filter_tickets, inputs=filter_inputs, outputs=hist_filter_outputs)
        for comp in filter_inputs:
            comp.change(fn=on_filter_tickets, inputs=filter_inputs, outputs=hist_filter_outputs)

        hist_ticket_selector.change(
            fn=on_select_ticket,
            inputs=[hist_ticket_selector],
            outputs=[
                hist_detail_html,
                hist_edit_cat,
                hist_edit_dept,
                hist_edit_prio,
                hist_edit_status,
                hist_edit_remarks,
                hist_edit_resolution,
                hist_edit_status_msg,
            ],
        )
        hist_table.select(
            fn=on_table_row_select,
            inputs=[hist_table],
            outputs=[
                hist_ticket_selector,
                hist_detail_html,
                hist_edit_cat,
                hist_edit_dept,
                hist_edit_prio,
                hist_edit_status,
                hist_edit_remarks,
                hist_edit_resolution,
                hist_edit_status_msg,
            ],
        )
        hist_edit_cat.change(fn=on_hist_category_change, inputs=[hist_edit_cat], outputs=[hist_edit_dept])
        hist_update_btn.click(
            fn=on_update_ticket,
            inputs=[
                hist_ticket_selector,
                hist_edit_cat,
                hist_edit_dept,
                hist_edit_prio,
                hist_edit_status,
                hist_edit_remarks,
                hist_edit_resolution,
            ]
            + refresh_inputs,
            outputs=[hist_edit_status_msg] + all_refresh_outputs,
        )
        hist_export_btn.click(fn=on_export_csv, inputs=filter_inputs, outputs=[hist_csv_file])

        # Wire Tab 4
        mr_refresh_btn.click(
            fn=lambda s, c, d, p, st, mrs: ("", *refresh_all_views(s, c, d, p, st, mr_scope=mrs)),
            inputs=refresh_inputs,
            outputs=[mr_action_msg] + all_refresh_outputs,
        )
        mr_scope_radio.change(
            fn=lambda s, c, d, p, st, mrs: ("", *refresh_all_views(s, c, d, p, st, mr_scope=mrs)),
            inputs=refresh_inputs,
            outputs=[mr_action_msg] + all_refresh_outputs,
        )
        mr_selector.change(
            fn=on_select_mr_ticket,
            inputs=[mr_selector],
            outputs=[
                mr_detail_html,
                mr_prob_plot,
                mr_cat_dropdown,
                mr_dept_dropdown,
                mr_prio_dropdown,
                mr_remarks_input,
                mr_action_msg,
            ],
        )
        mr_table.select(
            fn=on_mr_table_row_select,
            inputs=[mr_table],
            outputs=[
                mr_selector,
                mr_detail_html,
                mr_prob_plot,
                mr_cat_dropdown,
                mr_dept_dropdown,
                mr_prio_dropdown,
                mr_remarks_input,
                mr_action_msg,
            ],
        )
        mr_cat_dropdown.change(fn=on_hist_category_change, inputs=[mr_cat_dropdown], outputs=[mr_dept_dropdown])
        mr_approve_btn.click(
            fn=on_approve_mr,
            inputs=[mr_selector, mr_cat_dropdown, mr_dept_dropdown, mr_prio_dropdown, mr_remarks_input]
            + refresh_inputs,
            outputs=[mr_action_msg] + all_refresh_outputs,
        )

        # Wire Tab 5
        analytics_refresh_btn.click(
            fn=lambda s, c, d, p, st, mrs: refresh_all_views(s, c, d, p, st, mr_scope=mrs),
            inputs=refresh_inputs,
            outputs=all_refresh_outputs,
        )

    return demo


def main() -> None:
    try:
        app = create_app()
    except RuntimeError as exc:
        print(f"\n[ERROR] {exc}\n", file=sys.stderr)
        sys.exit(1)
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()
