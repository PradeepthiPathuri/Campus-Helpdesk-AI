"""Campus Helpdesk AI — Production-Style Streamlit Application.

Tagline: Understand. Classify. Route. Resolve.
Reuses the existing backend services (src/) and pre-trained model artifacts (models/)
without retraining on startup. Compatible with local execution and Streamlit Community Cloud.
"""

from __future__ import annotations

import csv
import html
import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

# Ensure project root is importable regardless of working directory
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
    TRAINING_CURVES_PNG,
    VALID_PRIORITIES,
    VALID_STATUSES,
)
from src.ticket_service import TicketService

st.set_page_config(
    page_title="Campus Helpdesk AI — Student Support & Ticket Management",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
:root {
    --navy-900: #0F2547;
    --navy-800: #1E3A5F;
    --navy-700: #2B5B84;
    --slate-900: #0F172A;
    --slate-700: #334155;
    --slate-500: #64748B;
    --slate-200: #E2E8F0;
    --slate-50: #F8FAFC;
    --white: #FFFFFF;
}

.stApp {
    background-color: #F8FAFC;
    color: #0F172A;
}

section[data-testid="stSidebar"] {
    background-color: #0F2547;
    border-right: 1px solid #1E3A5F;
}

section[data-testid="stSidebar"] * {
    color: #F8FAFC !important;
}

section[data-testid="stSidebar"] .stRadio > div {
    gap: 6px;
}

section[data-testid="stSidebar"] .stRadio label {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 10px;
    padding: 8px 12px;
    transition: background 0.15s ease;
}

section[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(255, 255, 255, 0.14);
}

.ch-hero {
    background: #0F2547;
    color: #FFFFFF;
    border-radius: 14px;
    padding: 22px 26px;
    margin-bottom: 18px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    border: 1px solid #1E3A5F;
}

.ch-hero h1 {
    margin: 0;
    font-size: 26px;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: -0.02em;
}

.ch-hero p {
    margin: 4px 0 0 0;
    font-size: 14px;
    color: #CBD5E1;
}

.ch-hero-badge {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #FFFFFF;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
}

.ch-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 14px;
    margin: 10px 0 18px 0;
}

.ch-kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #1E3A5F;
    border-radius: 12px;
    padding: 15px 16px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}

.ch-kpi-card.blue { border-top-color: #2563EB; }
.ch-kpi-card.green { border-top-color: #0F766E; }
.ch-kpi-card.amber { border-top-color: #D97706; }

.ch-kpi-label {
    font-size: 11.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    margin-bottom: 6px;
}

.ch-kpi-value {
    font-size: 26px;
    font-weight: 700;
    color: #0F2547;
    line-height: 1.15;
}

.ch-kpi-sub {
    font-size: 12px;
    color: #64748B;
    margin-top: 4px;
}

.ch-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 14px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}

.ch-card h3 {
    margin: 0 0 10px 0;
    font-size: 16.5px;
    font-weight: 700;
    color: #0F2547;
}

.ch-card p, .ch-card li {
    font-size: 14px;
    color: #334155;
    line-height: 1.55;
}

.ch-alert {
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 14px;
    margin-bottom: 14px;
    border: 1px solid transparent;
}

.ch-alert.info { background: #EFF6FF; border-color: #BFDBFE; color: #1E3A8A; }
.ch-alert.success { background: #F0FDF4; border-color: #BBF7D0; color: #15803D; }
.ch-alert.warning { background: #FFFBEB; border-color: #FDE68A; color: #B45309; }
.ch-alert.error { background: #FEF2F2; border-color: #FECACA; color: #B91C1C; }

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
    grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
    gap: 12px;
    margin: 10px 0 14px 0;
}

.ch-result-box {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 12px 14px;
}

.ch-result-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    color: #64748B;
    letter-spacing: 0.04em;
}

.ch-result-val {
    font-size: 16.5px;
    font-weight: 700;
    color: #0F2547;
    margin-top: 4px;
}

.ch-dept-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px;
    margin-top: 8px;
}

.ch-dept-item {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 12px 14px;
}

.ch-step-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 10px;
    margin-top: 10px;
}

.ch-step {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 12px 14px;
}

.ch-step-num {
    display: inline-block;
    background: #1E3A5F;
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

.ch-note {
    font-size: 12.5px;
    color: #64748B;
    margin-top: 8px;
}

.ch-sidebar-brand {
    padding: 8px 4px 14px 4px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.16);
    margin-bottom: 14px;
}

.ch-sidebar-brand h2 {
    margin: 0;
    font-size: 19px;
    font-weight: 700;
    color: #FFFFFF !important;
}

.ch-sidebar-brand p {
    margin: 4px 0 0 0;
    font-size: 12px;
    color: #CBD5E1 !important;
}

.ch-sidebar-meta {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 10px;
    padding: 10px 12px;
    margin-top: 16px;
    font-size: 12.5px;
}
</style>
"""

SAMPLE_QUERIES = {
    "Technical": "My Python notebook keeps crashing whenever I run my code.",
    "Attendance": "I attended yesterday's lecture but my attendance is showing absent.",
    "Assessment": "Can I get an extension for submitting my assignment?",
    "Schedule": "What time is our next machine learning session?",
    "Mixed / Ambiguous": "My notebook is not working and my assignment submission is tomorrow.",
}

NAV_PAGES = [
    "Home",
    "Raise Ticket",
    "Ticket History",
    "Manual Review",
    "Analytics Dashboard",
    "Model Insights",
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


def _truncate(text: str, max_len: int = 72) -> str:
    s = str(text or "")
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def _tickets_to_csv_bytes(tickets: List[Dict[str, Any]]) -> bytes:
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
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for t in tickets:
        writer.writerow({k: t.get(k, "") for k in fieldnames})
    return buf.getvalue().encode("utf-8")


@st.cache_resource(show_spinner="Loading pre-trained Campus Helpdesk AI artifacts...")
def load_ticket_service() -> TicketService:
    """Load saved ML/DL model artifacts once per Streamlit worker process (never retrains)."""
    return TicketService(db_path=DB_PATH, models_dir=MODELS_DIR)


def _init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "nav_page": "Home",
        "query_text": "",
        "last_analysis": None,
        "last_analyzed_query": "",
        "raise_error": "",
        "submit_feedback": None,
        "hist_feedback": None,
        "mr_feedback": None,
        "mr_threshold": DEFAULT_MANUAL_REVIEW_THRESHOLD,
        "dup_threshold": DEFAULT_DUPLICATE_SIMILARITY_THRESHOLD,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _render_hero(selected_model_name: str) -> None:
    st.markdown(
        f"""
        <div class="ch-hero">
            <div>
                <h1>Campus Helpdesk AI</h1>
                <p>Intelligent Student Support and Ticket Management System &nbsp;·&nbsp; Understand. Classify. Route. Resolve.</p>
            </div>
            <div class="ch-hero-badge">Active Classifier: {_esc(selected_model_name)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_ticket_detail_card(ticket: Dict[str, Any]) -> None:
    mr_tag = (
        "<span class='ch-badge amber'>Flagged</span>"
        if ticket["manual_review_flag"]
        else "<span class='ch-badge green'>Cleared</span>"
    )
    st.markdown(
        f"""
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
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# PAGE 1 — HOME
# ============================================================================
def page_home(service: TicketService) -> None:
    summary = compute_analytics_summary(service.db_path)
    meta = service.engine.metadata
    sel_key = meta["selected_model_key"]
    sel_metrics = meta["models"][sel_key]

    st.markdown(
        f"""
        <div class="ch-kpi-grid">
            <div class="ch-kpi-card">
                <div class="ch-kpi-label">Total Tickets</div>
                <div class="ch-kpi-value">{summary['total_tickets']}</div>
                <div class="ch-kpi-sub">Tracked in SQLite ticket store</div>
            </div>
            <div class="ch-kpi-card blue">
                <div class="ch-kpi-label">Open / Active</div>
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
                <div class="ch-kpi-value" style="font-size:16px; margin-top:4px;">{_esc(meta['selected_model_name'])}</div>
                <div class="ch-kpi-sub">Val F1: {sel_metrics['val_macro_f1']:.4f} · Test F1: {sel_metrics['test_macro_f1']:.4f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="ch-alert info">
            <strong>Educational Prototype &amp; Cloud Storage Notice:</strong> Campus Helpdesk AI is trained on a 240-record fictional student dataset to assist staff triage and routing—not replace human judgement. Tickets are stored locally in SQLite; when hosted on <strong>Streamlit Community Cloud</strong>, local filesystem storage is ephemeral and is <em>not</em> guaranteed to persist across app restarts or redeployments. No real student records are used.
        </div>
        """,
        unsafe_allow_html=True,
    )

    dept_cards = "".join(
        f"""
        <div class="ch-dept-item">
            <div style="font-size:11.5px; font-weight:700; color:#2B5B84; text-transform:uppercase; letter-spacing:0.04em;">{_esc(cat)}</div>
            <div style="font-size:15px; font-weight:700; color:#0F172A; margin-top:3px;">{_esc(dept)}</div>
        </div>
        """
        for cat, dept in CATEGORY_TO_DEPARTMENT.items()
    )

    st.markdown(
        f"""
        <div class="ch-card">
            <h3>Business Problem &amp; System Overview</h3>
            <p>Colleges receive high volumes of student queries spanning technical issues, attendance records, assessments, and class schedules. Manually reading and forwarding every message delays student responses. <strong>Campus Helpdesk AI</strong> classifies incoming natural-language queries with a trained NLP model, recommends the appropriate support team, flags uncertain or mixed queries for manual review, detects potential duplicates, and tracks tickets through resolution.</p>
        </div>
        <div class="ch-card">
            <h3>Supported Categories &amp; Support Teams</h3>
            <div class="ch-dept-grid">{dept_cards}</div>
        </div>
        <div class="ch-card">
            <h3>How the Application Works</h3>
            <div class="ch-step-grid">
                <div class="ch-step"><div class="ch-step-num">1</div><div><strong>Understand</strong><br/>Validate query and apply the exact fitted training NLP preprocessing pipeline.</div></div>
                <div class="ch-step"><div class="ch-step-num">2</div><div><strong>Classify</strong><br/>Score all 4 categories with {_esc(meta['selected_model_name'])} and explain top signals.</div></div>
                <div class="ch-step"><div class="ch-step-num">3</div><div><strong>Route</strong><br/>Recommend department, detect priority/ambiguity, and check similar tickets.</div></div>
                <div class="ch-step"><div class="ch-step-num">4</div><div><strong>Resolve</strong><br/>Create a tracked ticket, handle Manual Review overrides, and update analytics.</div></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# PAGE 2 — RAISE TICKET
# ============================================================================
def page_raise_ticket(service: TicketService) -> None:
    st.markdown(
        """
        <div class="ch-alert info">
            <strong>Step 1:</strong> Enter a student query (or pick a sample) and click <strong>Analyze Ticket</strong> (does not create a database record).
            <strong>Step 2:</strong> Inspect the prediction, probability distribution, explanation, and suggestions, then click <strong>Submit Ticket</strong> to save the ticket.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sample query quick-fill callbacks
    def _set_sample(sample_text: str) -> None:
        st.session_state["query_text"] = sample_text
        st.session_state["last_analysis"] = None
        st.session_state["last_analyzed_query"] = ""
        st.session_state["raise_error"] = ""
        st.session_state["submit_feedback"] = None

    def _clear_form() -> None:
        st.session_state["query_text"] = ""
        st.session_state["last_analysis"] = None
        st.session_state["last_analyzed_query"] = ""
        st.session_state["raise_error"] = ""
        st.session_state["submit_feedback"] = None

    col_left, col_right = st.columns([7, 4], gap="large")

    with col_left:
        query_val = st.text_area(
            "Student Support Query",
            key="query_text",
            height=130,
            placeholder="Describe your issue (e.g., 'My Python notebook keeps crashing whenever I run my code.')",
        )

        btn_c1, btn_c2, btn_c3 = st.columns([2, 2, 1.5])
        analyze_clicked = btn_c1.button(
            "Analyze Ticket", type="primary", use_container_width=True
        )
        submit_clicked = btn_c2.button(
            "Submit Ticket", use_container_width=True
        )
        btn_c3.button("Clear", use_container_width=True, on_click=_clear_form)

        st.caption("Sample fictional queries (click to populate):")
        s_cols = st.columns(len(SAMPLE_QUERIES))
        for idx, (s_label, s_text) in enumerate(SAMPLE_QUERIES.items()):
            s_cols[idx].button(
                s_label,
                key=f"sample_btn_{idx}",
                use_container_width=True,
                on_click=_set_sample,
                args=(s_text,),
            )

    with col_right:
        with st.expander("Routing & Detection Thresholds", expanded=True):
            mr_thresh = st.slider(
                "Manual-Review Score Threshold",
                min_value=0.30,
                max_value=0.90,
                step=0.05,
                key="mr_threshold",
                help="Queries with max model score below this value (default 0.60) are flagged for Manual Review.",
            )
            dup_thresh = st.slider(
                "Duplicate Cosine Similarity Threshold",
                min_value=0.30,
                max_value=0.90,
                step=0.05,
                key="dup_threshold",
                help="Previously submitted tickets above this TF-IDF cosine similarity score trigger a duplicate warning.",
            )

    # Detect stale prediction if text was edited after analysis
    if (
        st.session_state["last_analysis"] is not None
        and query_val.strip() != st.session_state["last_analyzed_query"]
    ):
        st.session_state["last_analysis"] = None
        st.session_state["last_analyzed_query"] = ""

    # Handle Analyze Ticket (stateless — no DB write)
    if analyze_clicked:
        st.session_state["submit_feedback"] = None
        try:
            res = service.analyze_query(
                message=query_val,
                manual_review_threshold=float(mr_thresh),
                duplicate_threshold=float(dup_thresh),
            )
            st.session_state["last_analysis"] = res
            st.session_state["last_analyzed_query"] = res["normalized_input"]
            st.session_state["raise_error"] = ""
        except ValueError as exc:
            st.session_state["last_analysis"] = None
            st.session_state["last_analyzed_query"] = ""
            st.session_state["raise_error"] = str(exc)
        except Exception as exc:
            st.session_state["last_analysis"] = None
            st.session_state["last_analyzed_query"] = ""
            st.session_state["raise_error"] = f"Unexpected analysis error: {exc}"

    # Handle Submit Ticket (only valid after fresh matching analysis)
    if submit_clicked:
        try:
            created = service.submit_ticket(
                current_message=query_val,
                analysis_result=st.session_state["last_analysis"],
            )
            st.session_state["submit_feedback"] = {
                "type": "success",
                "ticket": created,
            }
            st.session_state["raise_error"] = ""
            # Consume analysis state to prevent accidental double submission
            st.session_state["last_analysis"] = None
            st.session_state["last_analyzed_query"] = ""
        except ValueError as exc:
            st.session_state["submit_feedback"] = {
                "type": "error",
                "message": str(exc),
            }

    # Feedback banners
    if st.session_state["raise_error"]:
        st.markdown(
            f"<div class='ch-alert error'><strong>Input Validation Error:</strong> {_esc(st.session_state['raise_error'])}</div>",
            unsafe_allow_html=True,
        )

    fb = st.session_state.get("submit_feedback")
    if fb:
        if fb["type"] == "success":
            t = fb["ticket"]
            next_tab = " or <em>Manual Review</em>" if t["manual_review_flag"] else ""
            st.markdown(
                f"""
                <div class="ch-alert success">
                    <strong>Ticket {_esc(t['ticket_id'])} Created!</strong>
                    Status: {_status_badge(t['status'])} &nbsp;|&nbsp;
                    Routed to: <strong>{_esc(t['assigned_department'])}</strong> &nbsp;|&nbsp;
                    Priority: {_priority_badge(t['priority'])}.
                    Track or manage it in <em>Ticket History</em>{next_tab}.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='ch-alert error'><strong>Cannot Submit Ticket:</strong> {_esc(fb['message'])}</div>",
                unsafe_allow_html=True,
            )

    result = st.session_state.get("last_analysis")
    if not result:
        st.markdown(
            "<div class='ch-card'><p style='color:#64748B; margin:0;'>Enter a student query above (or pick a sample query) and click <strong>Analyze Ticket</strong> to inspect the AI classification, priority heuristic, explanation, and routing recommendation before submitting.</p></div>",
            unsafe_allow_html=True,
        )
        return

    # Analysis summary display
    mr_flag = result["manual_review_required"]
    if mr_flag:
        st.markdown(
            f"<div class='ch-alert warning'><strong>Manual Review Flagged:</strong> {_esc(result['manual_review_reason'])}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div class='ch-alert success'><strong>Routing Recommendation Ready:</strong> {_esc(result['manual_review_reason'])}</div>",
            unsafe_allow_html=True,
        )

    mr_badge = (
        "<span class='ch-badge amber'>Manual Review Required</span>"
        if mr_flag
        else "<span class='ch-badge green'>Ready for Department Routing</span>"
    )
    sec_cat = result.get("possible_secondary_category")
    sec_badge = (
        f"<span class='ch-badge amber'>{_esc(sec_cat)}</span>"
        if sec_cat
        else "<span class='ch-badge slate'>None detected</span>"
    )

    st.markdown(
        f"""
        <div class="ch-card">
            <h3>Classification &amp; Routing Summary</h3>
            <div class="ch-result-grid">
                <div class="ch-result-box"><div class="ch-result-label">Predicted Category</div><div class="ch-result-val">{_esc(result['predicted_category'])}</div></div>
                <div class="ch-result-box"><div class="ch-result-label">Highest Model Score</div><div class="ch-result-val">{result['max_probability']:.1%}</div></div>
                <div class="ch-result-box"><div class="ch-result-label">Suggested Department</div><div class="ch-result-val" style="font-size:15px;">{_esc(result['suggested_department'])}</div></div>
                <div class="ch-result-box"><div class="ch-result-label">Priority (Rule-Based)</div><div class="ch-result-val">{_priority_badge(result['priority'])}</div></div>
                <div class="ch-result-box"><div class="ch-result-label">Possible Secondary Category</div><div class="ch-result-val">{sec_badge}</div></div>
                <div class="ch-result-box"><div class="ch-result-label">Review Status</div><div class="ch-result-val">{mr_badge}</div></div>
            </div>
            <p style="margin:6px 0 4px 0;"><strong>Active Model:</strong> {_esc(result['selected_model_name'])}</p>
            <p style="margin:4px 0;"><strong>Priority Reason:</strong> {_esc(result['priority_reason'])}</p>
            <p style="margin:4px 0;"><strong>Multi-Issue Check:</strong> {_esc(result['multi_issue_details']['heuristic_note'])}</p>
            <p class="ch-note">{_esc(PROBABILITY_DISCLAIMER)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_chart, c_xai = st.columns([6, 6], gap="large")
    with c_chart:
        st.plotly_chart(
            build_probability_chart(result["probabilities"]),
            use_container_width=True,
            key="raise_prob_chart",
        )

    with c_xai:
        exp = result["explanation"]
        feat_chips = ""
        if exp.get("top_features"):
            feat_chips = (
                "<div style='margin-top:8px; display:flex; flex-wrap:wrap; gap:6px;'>"
                + "".join(
                    f"<span class='ch-badge navy'>{_esc(f['feature'])} ({f['contribution']:+.3f})</span>"
                    for f in exp["top_features"]
                )
                + "</div>"
            )
        st.markdown(
            f"""
            <div class="ch-card">
                <h3>Explainable AI — {_esc(exp['method'])}</h3>
                <p style="margin:0;">{_esc(exp['summary'])}</p>
                {feat_chips}
            </div>
            """,
            unsafe_allow_html=True,
        )

        dup = result["duplicate_check"]
        if dup["has_warning"]:
            dup_items = "".join(
                f"<li><strong>{_esc(m['ticket_id'])}</strong> — Similarity: <strong>{m['similarity_score']:.2f}</strong> | "
                f"Status: {_status_badge(m['status'])} | Category: {_esc(m['final_category'])}<br/>"
                f"<span style='color:#475569;'>\"{_esc(_truncate(m['message'], 115))}\"</span></li>"
                for m in dup["matches"]
            )
            st.markdown(
                f"""
                <div class="ch-alert warning">
                    <strong>Similar Existing Ticket Warning:</strong> {_esc(dup['message'])}
                    <ul style="margin:8px 0 0 18px;">{dup_items}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="ch-card">
                    <h3>Duplicate Ticket Check (TF-IDF Cosine Similarity)</h3>
                    <p style="margin:0; color:#475569;">{_esc(dup['message'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    primary_items = "".join(f"<li>{_esc(item)}</li>" for item in result["resolution_suggestions"])
    secondary_block = ""
    if result.get("secondary_resolution_suggestions") and sec_cat:
        sec_items = "".join(
            f"<li>{_esc(item)}</li>" for item in result["secondary_resolution_suggestions"]
        )
        secondary_block = (
            f"<p style='margin:10px 0 4px 0;'><strong>Additional Suggestions ({_esc(sec_cat)}):</strong></p>"
            f"<ul style='margin:0 0 8px 18px;'>{sec_items}</ul>"
        )
    st.markdown(
        f"""
        <div class="ch-card">
            <h3>Suggested Immediate Resolution ({_esc(result['predicted_category'])})</h3>
            <ul style="margin:0 0 8px 18px;">{primary_items}</ul>
            {secondary_block}
            <p class="ch-note">{_esc(result['resolution_disclaimer'])}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# PAGE 3 — TICKET HISTORY
# ============================================================================
def page_ticket_history(service: TicketService) -> None:
    st.markdown(
        """
        <div class="ch-alert info">
            <strong>Demonstration Staff Controls:</strong> Search, filter, inspect, update, and export tickets stored in SQLite. Staff controls are open for educational demonstration without authentication.
        </div>
        """,
        unsafe_allow_html=True,
    )

    f1, f2, f3, f4, f5 = st.columns([3, 2, 2, 2, 2])
    search_q = f1.text_input("Search Ticket ID or Message", placeholder="e.g., CH-0001 or notebook")
    cat_f = f2.selectbox("Category", ["All"] + CATEGORIES)
    dept_f = f3.selectbox("Department", ["All"] + DEPARTMENTS)
    prio_f = f4.selectbox("Priority", ["All"] + VALID_PRIORITIES)
    stat_f = f5.selectbox("Status", ["All"] + VALID_STATUSES)

    tickets = service.list_tickets(
        search=search_q,
        category=cat_f,
        department=dept_f,
        priority=prio_f,
        status=stat_f,
    )

    act1, act2, _ = st.columns([1.8, 2.2, 6])
    if act1.button("Refresh Tickets", use_container_width=True):
        st.rerun()
    act2.download_button(
        label="Export Filtered CSV",
        data=_tickets_to_csv_bytes(tickets),
        file_name="campus_helpdesk_tickets.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if not tickets:
        st.markdown(
            "<div class='ch-card'><p style='color:#64748B; margin:0;'>No tickets match the current filters. Submit a ticket in <strong>Raise Ticket</strong> or broaden your search criteria.</p></div>",
            unsafe_allow_html=True,
        )
        return

    df_view = pd.DataFrame(
        [
            {
                "Ticket ID": t["ticket_id"],
                "Created At": t["created_at"],
                "Message": _truncate(t["message"], 68),
                "Final Category": t["final_category"],
                "Department": t["assigned_department"],
                "Priority": t["priority"],
                "Status": t["status"],
                "Model Score": f"{float(t['model_score']):.1%}",
                "Manual Review": "Yes" if t["manual_review_flag"] else "No",
            }
            for t in tickets
        ]
    )
    st.dataframe(df_view, use_container_width=True, hide_index=True)

    st.markdown("### Ticket Details & Staff Management")
    ticket_ids = [t["ticket_id"] for t in tickets]
    selected_id = st.selectbox("Select Ticket ID to Inspect / Update", ticket_ids, key="hist_selected_id")
    selected_ticket = service.get_ticket(selected_id)

    if st.session_state.get("hist_feedback"):
        fb = st.session_state["hist_feedback"]
        cls = "success" if fb["type"] == "success" else "error"
        st.markdown(f"<div class='ch-alert {cls}'>{_esc(fb['message'])}</div>", unsafe_allow_html=True)
        st.session_state["hist_feedback"] = None

    if selected_ticket:
        c_det, c_form = st.columns([6, 6], gap="large")
        with c_det:
            _render_ticket_detail_card(selected_ticket)

        with c_form:
            with st.form(key=f"hist_update_form_{selected_id}"):
                st.markdown("**Update Ticket Routing & Resolution**")
                fc1, fc2 = st.columns(2)
                new_cat = fc1.selectbox(
                    "Final Category (original prediction preserved)",
                    CATEGORIES,
                    index=CATEGORIES.index(selected_ticket["final_category"]),
                )
                new_dept = fc2.selectbox(
                    "Assigned Department",
                    DEPARTMENTS,
                    index=DEPARTMENTS.index(selected_ticket["assigned_department"]),
                )
                fc3, fc4 = st.columns(2)
                new_prio = fc3.selectbox(
                    "Priority",
                    VALID_PRIORITIES,
                    index=VALID_PRIORITIES.index(selected_ticket["priority"]),
                )
                new_status = fc4.selectbox(
                    "Ticket Status",
                    VALID_STATUSES,
                    index=VALID_STATUSES.index(selected_ticket["status"]),
                )
                remarks = st.text_area(
                    "Staff Remarks",
                    value=selected_ticket.get("staff_remarks", ""),
                    height=80,
                    placeholder="Add triage observations or routing justification...",
                )
                res_notes = st.text_area(
                    "Resolution Notes",
                    value=selected_ticket.get("resolution_notes", ""),
                    height=80,
                    placeholder="Document actions taken to resolve the student's issue...",
                )
                align_dept = st.checkbox(
                    "Auto-align department if category changed",
                    value=True,
                )
                saved = st.form_submit_button("Save Ticket Updates", type="primary", use_container_width=True)

            if saved:
                target_dept = (
                    CATEGORY_TO_DEPARTMENT[new_cat]
                    if (align_dept and new_cat != selected_ticket["final_category"])
                    else new_dept
                )
                try:
                    updated = service.update_ticket_workflow(
                        ticket_id=selected_id,
                        final_category=new_cat,
                        assigned_department=target_dept,
                        priority=new_prio,
                        status=new_status,
                        staff_remarks=remarks,
                        resolution_notes=res_notes,
                    )
                    st.session_state["hist_feedback"] = {
                        "type": "success",
                        "message": f"{updated['ticket_id']} updated: Category={updated['final_category']}, Department={updated['assigned_department']}, Status={updated['status']}.",
                    }
                    st.rerun()
                except Exception as exc:
                    st.session_state["hist_feedback"] = {
                        "type": "error",
                        "message": f"Update failed: {exc}",
                    }
                    st.rerun()


# ============================================================================
# PAGE 4 — MANUAL REVIEW
# ============================================================================
def page_manual_review(service: TicketService) -> None:
    st.markdown(
        """
        <div class="ch-alert warning">
            <strong>Human-in-the-Loop Manual Review Queue (Demonstration Staff Controls):</strong>
            Tickets flagged for low model probability or mixed-category ambiguity appear here. Staff decisions preserve the original AI prediction and log corrections separately for auditing (the model is never automatically retrained).
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.get("mr_feedback"):
        fb = st.session_state["mr_feedback"]
        cls = "success" if fb["type"] == "success" else "error"
        st.markdown(f"<div class='ch-alert {cls}'>{_esc(fb['message'])}</div>", unsafe_allow_html=True)
        st.session_state["mr_feedback"] = None

    c_scope, c_ref = st.columns([5, 1.5])
    scope = c_scope.radio(
        "Queue Filter",
        ["Pending Manual Review", "All Tickets (Inspect / Re-review)"],
        horizontal=True,
        key="mr_queue_scope",
    )
    if c_ref.button("Refresh Queue", use_container_width=True):
        st.rerun()

    mr_tickets = service.list_tickets(
        manual_review_only=(scope == "Pending Manual Review")
    )

    if not mr_tickets:
        if scope == "Pending Manual Review":
            st.markdown(
                """
                <div class="ch-alert success">
                    <strong>Queue Clear — 0 Pending Manual Review Tickets:</strong>
                    All flagged tickets have been reviewed. To test manual review, submit a mixed or low-score query in
                    <em>Raise Ticket</em> (e.g., click <strong>Mixed / Ambiguous → Analyze Ticket → Submit Ticket</strong>),
                    or switch Queue Filter above to <strong>All Tickets (Inspect / Re-review)</strong>.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='ch-alert info'><strong>No Tickets Yet:</strong> Submit a ticket in <em>Raise Ticket</em> to inspect it here.</div>",
                unsafe_allow_html=True,
            )
        return

    df_mr = pd.DataFrame(
        [
            {
                "Ticket ID": t["ticket_id"],
                "Created At": t["created_at"],
                "Message": _truncate(t["message"], 64),
                "Predicted Category": t["predicted_category"],
                "Model Score": f"{float(t['model_score']):.1%}",
                "Secondary Category": t.get("secondary_category") or "None",
                "Priority": t["priority"],
                "Status": t["status"],
                "Review Reason": _truncate(t.get("manual_review_reason") or "", 64),
            }
            for t in mr_tickets
        ]
    )
    st.dataframe(df_mr, use_container_width=True, hide_index=True)

    mr_ids = [t["ticket_id"] for t in mr_tickets]
    selected_mr_id = st.selectbox("Select Ticket to Review", mr_ids, key="mr_selected_ticket_id")
    ticket = service.get_ticket(selected_mr_id)

    if not ticket:
        return

    col_info, col_action = st.columns([6, 6], gap="large")
    with col_info:
        _render_ticket_detail_card(ticket)
        st.plotly_chart(
            build_probability_chart(ticket.get("probabilities") or {}),
            use_container_width=True,
            key=f"mr_prob_chart_{selected_mr_id}",
        )

    with col_action:
        with st.form(key=f"mr_approve_form_{selected_mr_id}"):
            st.markdown("**Coordinator Routing Decision**")
            new_cat = st.selectbox(
                "Approved / Corrected Category",
                CATEGORIES,
                index=CATEGORIES.index(ticket["final_category"]),
            )
            new_dept = st.selectbox(
                "Target Support Department",
                DEPARTMENTS,
                index=DEPARTMENTS.index(ticket["assigned_department"]),
            )
            new_prio = st.selectbox(
                "Priority",
                VALID_PRIORITIES,
                index=VALID_PRIORITIES.index(ticket["priority"]),
            )
            remarks = st.text_area(
                "Coordinator Review Remarks",
                value=ticket.get("staff_remarks", ""),
                height=110,
                placeholder="Explain why the category/department was confirmed or corrected...",
            )
            align_dept = st.checkbox(
                "Auto-align department if category changed",
                value=True,
            )
            approved = st.form_submit_button(
                "Approve & Route Ticket", type="primary", use_container_width=True
            )

        if approved:
            target_dept = (
                CATEGORY_TO_DEPARTMENT[new_cat]
                if (align_dept and new_cat != ticket["final_category"])
                else new_dept
            )
            try:
                updated = service.update_ticket_workflow(
                    ticket_id=selected_mr_id,
                    final_category=new_cat,
                    assigned_department=target_dept,
                    priority=new_prio,
                    status="Assigned",
                    staff_remarks=remarks,
                    approve_manual_review=True,
                )
                st.session_state["mr_feedback"] = {
                    "type": "success",
                    "message": (
                        f"{updated['ticket_id']} approved & routed to {updated['assigned_department']} "
                        f"({updated['final_category']}). Original prediction ({updated['predicted_category']}) preserved for audit."
                    ),
                }
                st.rerun()
            except Exception as exc:
                st.session_state["mr_feedback"] = {
                    "type": "error",
                    "message": f"Approval failed: {exc}",
                }
                st.rerun()


# ============================================================================
# PAGE 5 — ANALYTICS DASHBOARD
# ============================================================================
def page_analytics(service: TicketService) -> None:
    if st.button("Refresh Analytics"):
        st.rerun()

    summary = compute_analytics_summary(service.db_path)
    figs = build_analytics_figures(summary)

    if summary["total_tickets"] == 0:
        st.markdown(
            """
            <div class="ch-alert info">
                <strong>No Tickets Stored Yet:</strong> Submit tickets from <em>Raise Ticket</em> to populate real-time database metrics and charts. No fabricated or placeholder statistics are displayed.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="ch-kpi-grid">
            <div class="ch-kpi-card"><div class="ch-kpi-label">Total Tickets</div><div class="ch-kpi-value">{summary['total_tickets']}</div></div>
            <div class="ch-kpi-card blue"><div class="ch-kpi-label">Open</div><div class="ch-kpi-value">{summary['open_tickets']}</div></div>
            <div class="ch-kpi-card"><div class="ch-kpi-label">Assigned</div><div class="ch-kpi-value">{summary['assigned_tickets']}</div></div>
            <div class="ch-kpi-card"><div class="ch-kpi-label">In Progress</div><div class="ch-kpi-value">{summary['in_progress_tickets']}</div></div>
            <div class="ch-kpi-card green"><div class="ch-kpi-label">Resolved</div><div class="ch-kpi-value">{summary['resolved_tickets']}</div></div>
            <div class="ch-kpi-card amber"><div class="ch-kpi-label">Manual Review</div><div class="ch-kpi-value">{summary['manual_review_tickets']}</div></div>
            <div class="ch-kpi-card green"><div class="ch-kpi-label">Resolution Rate</div><div class="ch-kpi-value">{summary['resolution_rate_label']}</div></div>
            <div class="ch-kpi-card"><div class="ch-kpi-label">Avg Resolution Time</div><div class="ch-kpi-value" style="font-size:20px;">{_esc(summary['avg_resolution_time_label'])}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    r1c1, r1c2 = st.columns(2, gap="large")
    with r1c1:
        st.plotly_chart(figs["category"], use_container_width=True, key="an_cat")
    with r1c2:
        st.plotly_chart(figs["department"], use_container_width=True, key="an_dept")

    r2c1, r2c2 = st.columns(2, gap="large")
    with r2c1:
        st.plotly_chart(figs["priority"], use_container_width=True, key="an_prio")
    with r2c2:
        st.plotly_chart(figs["status"], use_container_width=True, key="an_status")

    st.plotly_chart(figs["trend"], use_container_width=True, key="an_trend")

    st.markdown("### Staff Correction Audit Log (Stored Separately — No Auto-Retraining)")
    corrections = service.list_corrections()
    if corrections:
        corr_df = pd.DataFrame(
            [
                {
                    "Ticket ID": c["ticket_id"],
                    "Original Prediction": c["original_predicted_category"],
                    "Corrected Category": c["corrected_category"],
                    "Original Dept": c["original_department"],
                    "Corrected Dept": c["corrected_department"],
                    "Priority": c["corrected_priority"],
                    "Staff Remarks": _truncate(c.get("staff_remarks") or "", 55),
                    "Timestamp": c["created_at"],
                }
                for c in corrections
            ]
        )
        st.dataframe(corr_df, use_container_width=True, hide_index=True)
    else:
        st.markdown(
            "<div class='ch-card'><p style='color:#64748B; margin:0;'>No staff category, department, or priority overrides have been recorded yet.</p></div>",
            unsafe_allow_html=True,
        )


# ============================================================================
# PAGE 6 — MODEL INSIGHTS
# ============================================================================
def _show_artifact_image(img_path: Path, caption: str) -> None:
    if img_path.exists():
        st.image(str(img_path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Chart artifact not found at `{img_path.name}`. Run `python train.py` to regenerate visual outputs.")


def page_model_insights(service: TicketService) -> None:
    meta = service.engine.metadata
    ds = meta["dataset_summary"]
    ml = meta["models"]["logistic_regression"]
    dl = meta["models"]["lstm"]
    sel_key = meta["selected_model_key"]
    sel_name = meta["selected_model_name"]
    conf = meta["selected_confusion_analysis"]

    st.markdown(
        f"""
        <div class="ch-card">
            <h3>1. Dataset Summary &amp; Leakage Prevention</h3>
            <p><strong>Records:</strong> {ds['rows']} fictional student queries &nbsp;|&nbsp;
            <strong>Columns:</strong> {', '.join(ds['column_names'])} &nbsp;|&nbsp;
            <strong>Missing Values:</strong> {sum(ds['null_counts'].values())} &nbsp;|&nbsp;
            <strong>Duplicates (Exact / Normalized):</strong> {ds['duplicate_exact_messages']} / {ds['duplicate_norm_messages']} &nbsp;|&nbsp;
            <strong>Cross-Split Overlaps:</strong> {sum(ds['cross_split_overlaps'].values())}</p>
            <p><strong>Message Length:</strong> Words min={ds['message_length_overall']['word_min']}, mean={ds['message_length_overall']['word_mean']}, max={ds['message_length_overall']['word_max']} &nbsp;|&nbsp; Characters mean={ds['message_length_overall']['char_mean']}.</p>
            <p><strong>Handling Strategy:</strong> {_esc(ds['handling_strategy'])} All preprocessing (TF-IDF vocabulary and LSTM word index) was fitted strictly on the 160-record training split.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    split_rows = []
    for sp in ("train", "validation", "test"):
        row = ds["split_by_category"].get(sp, {})
        split_rows.append(
            {
                "Predefined Split": sp.title(),
                "Assessment": row.get("Assessment", 0),
                "Attendance": row.get("Attendance", 0),
                "Schedule": row.get("Schedule", 0),
                "Technical": row.get("Technical", 0),
                "Total": sum(row.values()),
            }
        )
    st.dataframe(pd.DataFrame(split_rows), use_container_width=True, hide_index=True)

    e1, e2 = st.columns(2, gap="large")
    with e1:
        _show_artifact_image(EDA_CATEGORY_SPLIT_PNG, "Category & Split Distribution (EDA)")
    with e2:
        _show_artifact_image(EDA_MESSAGE_LENGTH_PNG, "Category-Wise Message Length Analysis (EDA)")

    st.markdown(
        f"""
        <div class="ch-card">
            <h3>2. Model Architectures</h3>
            <p><strong>Machine Learning Baseline:</strong> {_esc(ml['architecture_summary'])}</p>
            <p><strong>Deep Learning Model:</strong> {_esc(dl['architecture_summary'])}</p>
        </div>
        <div class="ch-card">
            <h3>3. Validation vs Held-Out Test Comparison</h3>
            <div class="ch-alert info" style="margin-bottom:10px;">
                <strong>Selected Model:</strong> {_esc(sel_name)}<br/>
                <strong>Selection Rule:</strong> {_esc(meta['selection_criterion'])}<br/>
                <strong>Justification:</strong> {_esc(meta['selection_justification'])}
            </div>
            <p style="margin:6px 0 0 0;"><strong>Confusion Analysis ({_esc(sel_name)}):</strong> {_esc(conf['summary'])}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    comp_df = pd.DataFrame(
        [
            {
                "Model": ml["model_name"],
                "Val Accuracy (n=32)": ml["val_accuracy"],
                "Val Macro F1 (Selection)": ml["val_macro_f1"],
                "Test Accuracy (n=48)": ml["test_accuracy"],
                "Test Macro F1": ml["test_macro_f1"],
                "Test Precision": ml["test_macro_precision"],
                "Test Recall": ml["test_macro_recall"],
                "Selected": "Yes" if sel_key == "logistic_regression" else "No",
            },
            {
                "Model": dl["model_name"],
                "Val Accuracy (n=32)": dl["val_accuracy"],
                "Val Macro F1 (Selection)": dl["val_macro_f1"],
                "Test Accuracy (n=48)": dl["test_accuracy"],
                "Test Macro F1": dl["test_macro_f1"],
                "Test Precision": dl["test_macro_precision"],
                "Test Recall": dl["test_macro_recall"],
                "Selected": "Yes" if sel_key == "lstm" else "No",
            },
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    v1, v2 = st.columns(2, gap="large")
    with v1:
        _show_artifact_image(MODEL_COMPARISON_PNG, "Validation vs Held-Out Test Performance")
    with v2:
        _show_artifact_image(CONFUSION_MATRIX_PNG, f"Held-Out Test Confusion Matrix ({sel_name})")

    _show_artifact_image(TRAINING_CURVES_PNG, "LSTM Training vs Validation Accuracy & Loss Curves (10 Epochs)")

    sel_report_text = (
        f"=== VALIDATION CLASSIFICATION REPORT ({sel_name}, n=32) ===\n"
        + meta["models"][sel_key]["val_classification_report_text"]
        + f"\n=== HELD-OUT TEST CLASSIFICATION REPORT ({sel_name}, n=48) ===\n"
        + meta["models"][sel_key]["test_classification_report_text"]
    )
    st.markdown("### Actual Classification Reports (Validation & Held-Out Test)")
    st.code(sel_report_text, language=None)

    lim_items = "".join(f"<li>{_esc(item)}</li>" for item in meta.get("limitations", []))
    st.markdown(
        f"""
        <div class="ch-card">
            <h3>4. Manual-Review Threshold &amp; Model Limitations</h3>
            <p><strong>Manual-Review Threshold ({meta['manual_review_threshold']:.2f} default):</strong> Queries scoring below the configured threshold (or flagged by multi-issue ambiguity heuristics) are routed to <em>Manual Review</em>. Probabilities are uncalibrated scores and never guarantee a correct prediction.</p>
            <ul style="margin:4px 0 0 18px;">{lim_items}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# MAIN ENTRYPOINT
# ============================================================================
def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()

    try:
        service = load_ticket_service()
    except Exception as exc:
        st.markdown(
            """
            <div class="ch-hero">
                <div>
                    <h1>Campus Helpdesk AI</h1>
                    <p>Understand. Classify. Route. Resolve.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.error(f"Could not load trained model artifacts: {exc}")
        st.info(
            "Ensure `models/` artifacts (`selected_model.json`, `logistic_regression.joblib`, "
            "`lstm_model.keras`, `vocabulary.json`, `label_mapping.json`) are present in the repository, "
            "or run `python train.py` locally to generate them before starting the app."
        )
        return

    meta = service.engine.metadata
    summary = compute_analytics_summary(service.db_path)

    with st.sidebar:
        st.markdown(
            """
            <div class="ch-sidebar-brand">
                <h2>🎓 Campus Helpdesk AI</h2>
                <p>Understand. Classify. Route. Resolve.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        selected_page = st.radio(
            "Navigation",
            NAV_PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )
        st.markdown(
            f"""
            <div class="ch-sidebar-meta">
                <div><strong>Active Model:</strong><br/>{_esc(meta['selected_model_name'])}</div>
                <div style="margin-top:8px;"><strong>Live Queue:</strong><br/>
                Total: {summary['total_tickets']} · Review: {summary['manual_review_tickets']} · Resolved: {summary['resolved_tickets']}</div>
                <div style="margin-top:8px; font-size:11.5px; color:#CBD5E1 !important;">
                Educational prototype · Fictional data only · Ephemeral SQLite on Cloud
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    _render_hero(meta["selected_model_name"])

    if selected_page == "Home":
        page_home(service)
    elif selected_page == "Raise Ticket":
        page_raise_ticket(service)
    elif selected_page == "Ticket History":
        page_ticket_history(service)
    elif selected_page == "Manual Review":
        page_manual_review(service)
    elif selected_page == "Analytics Dashboard":
        page_analytics(service)
    elif selected_page == "Model Insights":
        page_model_insights(service)


if __name__ == "__main__":
    main()
