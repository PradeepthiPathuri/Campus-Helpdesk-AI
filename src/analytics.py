"""Real-time analytics and Plotly visualizations computed strictly from SQLite ticket records."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import plotly.graph_objects as go

from src.config import (
    CATEGORIES,
    DB_PATH,
    DEPARTMENTS,
    VALID_PRIORITIES,
    VALID_STATUSES,
)
from src.database import list_corrections, list_tickets

NAVY_PALETTE = ["#1E3A5F", "#2B5B84", "#3B82F6", "#0F766E"]
PRIORITY_COLORS = {
    "Low": "#64748B",
    "Medium": "#2563EB",
    "High": "#D97706",
    "Urgent": "#DC2626",
}
STATUS_COLORS = {
    "Open": "#2563EB",
    "Manual Review": "#D97706",
    "Assigned": "#1E3A5F",
    "In Progress": "#7C3AED",
    "Resolved": "#0F766E",
}


def _parse_ts(ts: str) -> datetime | None:
    if not ts:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S UTC", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(ts, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def compute_analytics_summary(db_path: Path | str = DB_PATH) -> Dict[str, Any]:
    """Compute genuine ticket database metrics without fabricating statistics on empty DBs."""
    tickets = list_tickets(db_path=db_path)
    corrections = list_corrections(db_path=db_path)
    total = len(tickets)

    status_counts = Counter(t["status"] for t in tickets)
    category_counts = Counter(t["final_category"] for t in tickets)
    department_counts = Counter(t["assigned_department"] for t in tickets)
    priority_counts = Counter(t["priority"] for t in tickets)

    open_count = status_counts.get("Open", 0)
    assigned_count = status_counts.get("Assigned", 0)
    in_progress_count = status_counts.get("In Progress", 0)
    resolved_count = status_counts.get("Resolved", 0)
    manual_review_count = sum(
        1 for t in tickets if t.get("manual_review_flag") or t.get("status") == "Manual Review"
    )
    active_unresolved = total - resolved_count

    resolution_rate = round((resolved_count / total) * 100.0, 1) if total > 0 else None

    resolution_durations_min: List[float] = []
    for t in tickets:
        if t.get("status") == "Resolved" and t.get("resolved_at"):
            start_dt = _parse_ts(t.get("created_at", ""))
            end_dt = _parse_ts(t.get("resolved_at", ""))
            if start_dt and end_dt and end_dt >= start_dt:
                resolution_durations_min.append((end_dt - start_dt).total_seconds() / 60.0)

    if resolution_durations_min:
        avg_min = sum(resolution_durations_min) / len(resolution_durations_min)
        if avg_min < 60:
            avg_res_label = f"{avg_min:.1f} min"
        else:
            avg_res_label = f"{avg_min / 60.0:.2f} hrs"
    else:
        avg_res_label = "Insufficient data"

    # Creation trend by date (YYYY-MM-DD)
    date_counts = Counter()
    for t in tickets:
        dt = _parse_ts(t.get("created_at", ""))
        if dt:
            date_counts[dt.strftime("%Y-%m-%d")] += 1
    trend = sorted(date_counts.items())

    return {
        "total_tickets": total,
        "active_unresolved": active_unresolved,
        "open_tickets": open_count,
        "assigned_tickets": assigned_count,
        "in_progress_tickets": in_progress_count,
        "resolved_tickets": resolved_count,
        "manual_review_tickets": manual_review_count,
        "staff_corrections_count": len(corrections),
        "resolution_rate": resolution_rate,
        "resolution_rate_label": f"{resolution_rate:.1f}%" if resolution_rate is not None else "N/A",
        "avg_resolution_time_label": avg_res_label,
        "by_category": {c: category_counts.get(c, 0) for c in CATEGORIES},
        "by_department": {d: department_counts.get(d, 0) for d in DEPARTMENTS},
        "by_priority": {p: priority_counts.get(p, 0) for p in VALID_PRIORITIES},
        "by_status": {s: status_counts.get(s, 0) for s in VALID_STATUSES},
        "creation_trend": trend,
    }


def _empty_figure(title: str, subtitle: str = "No tickets recorded yet.") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=subtitle,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="#64748B"),
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0F172A")),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=310,
        margin=dict(l=24, r=24, t=48, b=24),
    )
    return fig


def _style_figure(fig: go.Figure, title: str, height: int = 310) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0F172A")),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#1E293B", size=12),
        height=height,
        margin=dict(l=36, r=20, t=48, b=40),
        xaxis=dict(showgrid=False, linecolor="#CBD5E1"),
        yaxis=dict(gridcolor="#E2E8F0", zeroline=True, zerolinecolor="#CBD5E1"),
    )
    return fig


def build_probability_chart(probabilities: Dict[str, float]) -> go.Figure:
    """Horizontal probability bar chart for Tab 2 (Raise Ticket)."""
    if not probabilities:
        return _empty_figure("Category Probability Distribution", "Analyze a query to view scores.")

    cats = list(CATEGORIES)
    vals = [float(probabilities.get(c, 0.0)) for c in cats]
    max_val = max(vals) if vals else 0.0
    colors = ["#1E3A5F" if v == max_val else "#94A3B8" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=cats,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1%}" for v in vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=dict(text="Predicted Class Probabilities (Uncalibrated)", font=dict(size=14, color="#0F172A")),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#1E293B", size=12),
        height=240,
        margin=dict(l=90, r=48, t=42, b=28),
        xaxis=dict(range=[0, 1.12], tickformat=".0%", gridcolor="#E2E8F0"),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def build_analytics_figures(summary: Dict[str, Any]) -> Dict[str, go.Figure]:
    """Build all Plotly figures for Tab 5 (Analytics Dashboard)."""
    if summary["total_tickets"] == 0:
        return {
            "category": _empty_figure("Tickets by Category"),
            "department": _empty_figure("Tickets by Department"),
            "priority": _empty_figure("Tickets by Priority"),
            "status": _empty_figure("Ticket Status Distribution"),
            "trend": _empty_figure("Ticket Creation Trend"),
        }

    # 1. Category
    cat_keys = list(summary["by_category"].keys())
    cat_vals = list(summary["by_category"].values())
    fig_cat = go.Figure(
        go.Bar(x=cat_keys, y=cat_vals, marker_color=NAVY_PALETTE, text=cat_vals, textposition="auto")
    )
    _style_figure(fig_cat, "Tickets by Category")
    fig_cat.update_yaxes(dtick=1)

    # 2. Department
    dept_keys = list(summary["by_department"].keys())
    dept_vals = list(summary["by_department"].values())
    fig_dept = go.Figure(
        go.Bar(x=dept_keys, y=dept_vals, marker_color=NAVY_PALETTE, text=dept_vals, textposition="auto")
    )
    _style_figure(fig_dept, "Tickets by Assigned Department")
    fig_dept.update_yaxes(dtick=1)

    # 3. Priority
    prio_keys = list(summary["by_priority"].keys())
    prio_vals = list(summary["by_priority"].values())
    fig_prio = go.Figure(
        go.Bar(
            x=prio_keys,
            y=prio_vals,
            marker_color=[PRIORITY_COLORS[p] for p in prio_keys],
            text=prio_vals,
            textposition="auto",
        )
    )
    _style_figure(fig_prio, "Tickets by Priority (Rule-Based)")
    fig_prio.update_yaxes(dtick=1)

    # 4. Status
    status_items = [(k, v) for k, v in summary["by_status"].items() if v > 0]
    fig_status = go.Figure(
        go.Pie(
            labels=[k for k, _ in status_items],
            values=[v for _, v in status_items],
            hole=0.45,
            marker=dict(colors=[STATUS_COLORS[k] for k, _ in status_items]),
            textinfo="label+value",
        )
    )
    fig_status.update_layout(
        title=dict(text="Ticket Status Distribution", font=dict(size=15, color="#0F172A")),
        paper_bgcolor="#FFFFFF",
        height=310,
        margin=dict(l=20, r=20, t=48, b=24),
        legend=dict(orientation="h", y=-0.12),
    )

    # 5. Creation Trend
    dates = [d for d, _ in summary["creation_trend"]]
    counts = [c for _, c in summary["creation_trend"]]
    fig_trend = go.Figure(
        go.Scatter(
            x=dates,
            y=counts,
            mode="lines+markers+text",
            text=counts,
            textposition="top center",
            line=dict(color="#1E3A5F", width=2.5),
            marker=dict(size=8, color="#0F766E"),
        )
    )
    _style_figure(fig_trend, "Ticket Creation Trend (Daily)")
    fig_trend.update_yaxes(dtick=1)

    return {
        "category": fig_cat,
        "department": fig_dept,
        "priority": fig_prio,
        "status": fig_status,
        "trend": fig_trend,
    }
