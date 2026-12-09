"""
theme.py
--------
Centralized design tokens (Midnight Blue Dark & complementary Light palettes)
with Vercel-inspired surface hierarchy, Violet + Ice Blue accents, and
WCAG AA contrast across HTML components, Streamlit controls, and charts.
"""

from __future__ import annotations

import os
import streamlit as st

THEME_TOKENS: dict[str, dict[str, str]] = {
    "dark": {
        "bg-main": "#080D19",
        "bg-surface": "#101B32",
        "bg-secondary": "#16233B",
        "bg-elevated": "#1C2C49",
        "border-subtle": "rgba(165, 190, 225, 0.13)",
        "border-strong": "rgba(165, 190, 225, 0.24)",
        "text-primary": "#F4F7FC",
        "text-secondary": "#A5B3C8",
        "accent-violet": "#A78BFA",
        "accent-violet-soft": "rgba(167, 139, 250, 0.15)",
        "accent-violet-border": "rgba(167, 139, 250, 0.35)",
        "accent-ice": "#A5D8FF",
        "accent-ice-soft": "rgba(165, 216, 255, 0.14)",
        "accent-ice-border": "rgba(165, 216, 255, 0.32)",
        "btn-primary-bg": "#7C3AED",
        "btn-primary-hover": "#6D28D9",
        "btn-primary-fg": "#F8FAFC",
        "success-bg": "rgba(52, 211, 153, 0.14)",
        "success-fg": "#6EE7B7",
        "success-border": "rgba(52, 211, 153, 0.30)",
        "warning-bg": "rgba(251, 191, 36, 0.15)",
        "warning-fg": "#FCD34D",
        "warning-border": "rgba(251, 191, 36, 0.30)",
        "danger-bg": "rgba(248, 113, 113, 0.15)",
        "danger-fg": "#FCA5A5",
        "danger-border": "rgba(248, 113, 113, 0.30)",
        "chart-grid": "rgba(165, 190, 225, 0.12)",
        "gdg-bg-cell": "#101B32",
        "gdg-bg-cell-medium": "#16233B",
        "gdg-bg-header": "#16233B",
        "gdg-bg-header-has-focus": "#1C2C49",
        "gdg-bg-header-hovered": "#1C2C49",
        "gdg-text-dark": "#F4F7FC",
        "gdg-text-medium": "#A5B3C8",
        "gdg-text-light": "#A5B3C8",
        "gdg-text-header": "#F4F7FC",
        "gdg-border-color": "rgba(165, 190, 225, 0.14)",
        "gdg-accent-color": "#A78BFA",
    },
    "light": {
        "bg-main": "#F5F7FB",
        "bg-surface": "#FFFFFF",
        "bg-secondary": "#EDF2F8",
        "bg-elevated": "#FFFFFF",
        "border-subtle": "rgba(23, 36, 58, 0.11)",
        "border-strong": "rgba(23, 36, 58, 0.22)",
        "text-primary": "#17243A",
        "text-secondary": "#4B5B73",
        "accent-violet": "#6D4AFF",
        "accent-violet-soft": "rgba(115, 85, 217, 0.11)",
        "accent-violet-border": "rgba(115, 85, 217, 0.28)",
        "accent-ice": "#1D6FA8",
        "accent-ice-soft": "rgba(40, 124, 184, 0.11)",
        "accent-ice-border": "rgba(40, 124, 184, 0.28)",
        "btn-primary-bg": "#6D4AFF",
        "btn-primary-hover": "#5B3AE0",
        "btn-primary-fg": "#FFFFFF",
        "success-bg": "rgba(16, 185, 129, 0.12)",
        "success-fg": "#047857",
        "success-border": "rgba(16, 185, 129, 0.30)",
        "warning-bg": "rgba(217, 119, 6, 0.12)",
        "warning-fg": "#B45309",
        "warning-border": "rgba(217, 119, 6, 0.30)",
        "danger-bg": "rgba(220, 38, 38, 0.11)",
        "danger-fg": "#B91C1C",
        "danger-border": "rgba(220, 38, 38, 0.28)",
        "chart-grid": "rgba(23, 36, 58, 0.10)",
        "gdg-bg-cell": "#FFFFFF",
        "gdg-bg-cell-medium": "#F8FAFC",
        "gdg-bg-header": "#EDF2F8",
        "gdg-bg-header-has-focus": "#E2E8F0",
        "gdg-bg-header-hovered": "#E2E8F0",
        "gdg-text-dark": "#17243A",
        "gdg-text-medium": "#4B5B73",
        "gdg-text-light": "#52627A",
        "gdg-text-header": "#17243A",
        "gdg-border-color": "rgba(23, 36, 58, 0.12)",
        "gdg-accent-color": "#6D4AFF",
    },
}

CHART_PALETTE_DARK = ["#A78BFA", "#A5D8FF", "#6EE7B7", "#FCD34D", "#FCA5A5", "#818CF8"]
CHART_PALETTE_LIGHT = ["#7355D9", "#287CB8", "#059669", "#D97706", "#DC2626", "#4F46E5"]


def get_active_theme() -> str:
    theme = st.session_state.get("ui_theme", "dark")
    return theme if theme in THEME_TOKENS else "dark"


def get_chart_style(theme: str | None = None) -> dict[str, object]:
    active = theme or get_active_theme()
    tokens = THEME_TOKENS[active]
    return {
        "theme": active,
        "text": tokens["text-primary"],
        "muted": tokens["text-secondary"],
        "surface": tokens["bg-surface"],
        "grid": tokens["chart-grid"],
        "palette": CHART_PALETTE_DARK if active == "dark" else CHART_PALETTE_LIGHT,
        "primary": tokens["accent-violet"],
        "secondary": tokens["accent-ice"],
    }


def inject_design_system(root_dir: str) -> None:
    """Inject active theme CSS custom properties and global style.css."""
    active = get_active_theme()
    tokens = THEME_TOKENS[active]
    vars_css = "\n".join(f"    --{k}: {v};" for k, v in tokens.items())

    css_path = os.path.join(root_dir, "style.css")
    base_css = ""
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            base_css = f.read()

    # Set color-scheme so native scrollbars/inputs match the manual theme toggle
    scheme = "dark" if active == "dark" else "light"
    st.markdown(
        f"""
        <style>
        :root {{
            color-scheme: {scheme};
        {vars_css}
        }}
        {base_css}
        </style>
        """,
        unsafe_allow_html=True,
    )
