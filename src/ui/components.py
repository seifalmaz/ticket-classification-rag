"""
components.py
-------------
Reusable enterprise SaaS UI primitives:
- Semantic status pills (always icon + text, never color alone)
- KPI card grids and 3-column metadata grids
- Empty states and numbered resolution step lists
- Theme-aware Altair bar, line, and donut charts with tooltips
"""

from __future__ import annotations

import html
from typing import Iterable, Mapping, Sequence

import altair as alt
import pandas as pd
import streamlit as st

from .theme import get_chart_style


def status_pill(label: str, variant: str = "neutral", icon: str = "") -> str:
    safe = html.escape(str(label))
    prefix = f"{html.escape(icon)} " if icon else ""
    return f'<span class="saas-pill saas-pill-{variant}">{prefix}{safe}</span>'


def priority_variant(priority: str) -> str:
    return {"High": "danger", "Medium": "warning", "Low": "ice"}.get(priority, "neutral")


def urgency_variant(urgency: str) -> str:
    return {"Critical": "danger", "High": "warning", "Medium": "ice"}.get(urgency, "neutral")


def ticket_status_pill(status: str) -> str:
    mapping = {
        "Open": ("warning", "●"),
        "In Progress": ("ice", "◐"),
        "Resolved": ("success", "✓"),
    }
    variant, icon = mapping.get(status, ("neutral", "•"))
    return status_pill(status, variant, icon)


def sentiment_pill(sentiment: str) -> str:
    if sentiment == "Positive":
        return status_pill(f"Sentiment: {sentiment}", "success", "😊")
    if sentiment == "Negative":
        return status_pill(f"Sentiment: {sentiment}", "danger", "😠")
    return status_pill(f"Sentiment: {sentiment}", "neutral", "😐")


def render_kpi_grid(items: Sequence[Mapping[str, str]]) -> None:
    """Render a responsive grid of KPI cards with tabular numerals."""
    cards = []
    for item in items:
        label = html.escape(str(item["label"]))
        value = html.escape(str(item["value"]))
        sub = item.get("sub", "")
        sub_html = f'<div class="saas-kpi-sub">{html.escape(str(sub))}</div>' if sub else ""
        cards.append(
            f'<div class="saas-kpi-card">'
            f'<div class="saas-kpi-label">{label}</div>'
            f'<div class="saas-kpi-value">{value}</div>'
            f'{sub_html}'
            f'</div>'
        )
    st.markdown(f'<div class="saas-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_meta_grid(items: Sequence[tuple[str, str]]) -> None:
    """Render structured key/value metadata boxes (e.g., Department, Assignee, ETA)."""
    boxes = "".join(
        f'<div class="saas-meta-box">'
        f'<div class="saas-meta-label">{html.escape(label)}</div>'
        f'<div class="saas-meta-value">{html.escape(str(value))}</div>'
        f'</div>'
        for label, value in items
    )
    st.markdown(f'<div class="saas-meta-grid">{boxes}</div>', unsafe_allow_html=True)


def render_empty_state(icon: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="saas-empty">
            <div class="saas-empty-icon">{html.escape(icon)}</div>
            <div class="saas-empty-title">{html.escape(title)}</div>
            <div class="saas-empty-desc">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_step_list(steps: Iterable[str]) -> None:
    items_html = "".join(
        f'<li class="saas-step-item">'
        f'<span class="saas-step-num">{idx}</span>'
        f'<span>{html.escape(str(step))}</span>'
        f'</li>'
        for idx, step in enumerate(steps, start=1)
    )
    st.markdown(f'<ul class="saas-step-list">{items_html}</ul>', unsafe_allow_html=True)


def render_bar_chart(
    counts: Mapping[str, int],
    x_label: str,
    y_label: str = "Tickets",
    color_hex: str | None = None,
    height: int = 240,
) -> None:
    """Render a clean, theme-aware horizontal/vertical Altair bar chart with tooltips."""
    if not counts:
        render_empty_state("📊", f"No {x_label} Data", "Records will chart here once tickets are logged.")
        return

    style = get_chart_style()
    df = pd.DataFrame({x_label: list(counts.keys()), y_label: list(counts.values())})
    fill = color_hex or str(style["primary"])

    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color=fill)
        .encode(
            x=alt.X(f"{x_label}:N", sort="-y", axis=alt.Axis(labelAngle=0, title=None)),
            y=alt.Y(f"{y_label}:Q", axis=alt.Axis(tickMinStep=1, title=y_label)),
            tooltip=[alt.Tooltip(x_label, title=x_label), alt.Tooltip(y_label, title=y_label)],
        )
        .properties(height=height, background="transparent")
        .configure_view(strokeOpacity=0)
        .configure_axis(
            labelColor=str(style["muted"]),
            titleColor=str(style["muted"]),
            gridColor=str(style["grid"]),
            domainColor=str(style["grid"]),
            tickColor=str(style["grid"]),
            labelFontSize=12,
        )
    )
    st.altair_chart(chart, use_container_width=True)


def render_line_chart(
    counts: Mapping[str, int],
    x_label: str = "Date",
    y_label: str = "Tickets",
    height: int = 230,
) -> None:
    """Render a clean, theme-aware trend line + point chart."""
    if not counts:
        return

    style = get_chart_style()
    ordered = sorted(counts.items())
    df = pd.DataFrame({x_label: [k for k, _ in ordered], y_label: [v for _, v in ordered]})

    line = (
        alt.Chart(df)
        .mark_line(point=True, strokeWidth=2.5, color=str(style["secondary"]))
        .encode(
            x=alt.X(f"{x_label}:N", axis=alt.Axis(labelAngle=0, title=None)),
            y=alt.Y(f"{y_label}:Q", axis=alt.Axis(tickMinStep=1, title=y_label)),
            tooltip=[alt.Tooltip(x_label), alt.Tooltip(y_label)],
        )
        .properties(height=height, background="transparent")
        .configure_view(strokeOpacity=0)
        .configure_axis(
            labelColor=str(style["muted"]),
            titleColor=str(style["muted"]),
            gridColor=str(style["grid"]),
            domainColor=str(style["grid"]),
            tickColor=str(style["grid"]),
            labelFontSize=12,
        )
    )
    st.altair_chart(line, use_container_width=True)


def render_donut_chart(counts: Mapping[str, int], title_col: str, height: int = 270) -> None:
    """Render a clean theme-aware donut distribution chart with legend & tooltips."""
    if not counts:
        return

    style = get_chart_style()
    df = pd.DataFrame({title_col: list(counts.keys()), "Count": list(counts.values())})
    total = max(sum(counts.values()), 1)
    df["Share"] = (df["Count"] / total * 100).round(1).astype(str) + "%"

    palette = list(style["palette"])  # type: ignore[arg-type]

    chart = (
        alt.Chart(df)
        .mark_arc(innerRadius=48, outerRadius=78, stroke=str(style["surface"]), strokeWidth=2)
        .encode(
            theta=alt.Theta("Count:Q"),
            color=alt.Color(
                f"{title_col}:N",
                scale=alt.Scale(range=palette),
                legend=alt.Legend(
                    orient="bottom",
                    columns=2,
                    labelColor=str(style["text"]),
                    titleColor=str(style["muted"]),
                ),
            ),
            tooltip=[title_col, "Count", "Share"],
        )
        .properties(height=height, padding={"top": 12, "bottom": 4, "left": 4, "right": 4}, background="transparent")
        .configure_view(strokeOpacity=0)
    )
    st.altair_chart(chart, use_container_width=True)
