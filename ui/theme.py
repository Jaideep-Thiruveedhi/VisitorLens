"""Centralised visual system for VisitorLens (palette, fonts, CSS, Plotly theme).

The application uses a midnight-blue/black canvas with hot-magenta accents
(locked palette: Midnight Blue / Black / Hot Magenta), spacious cards and a
Sora / Inter typography pairing. All Streamlit chrome is
styled from this module so the views stay focused on content and interaction.
"""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = PROJECT_ROOT / "assets" / "fonts"

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
BG = "#050816"
BG_DEEP = "#050816"
SIDEBAR_BG = "#070B1D"
SURFACE = "#0B1026"
SURFACE_2 = "#111736"
SURFACE_3 = "#18204A"
BORDER = "rgba(255, 255, 255, 0.075)"
BORDER_STRONG = "rgba(122, 162, 255, 0.30)"
TEXT = "#EEF2FF"
TEXT_SECONDARY = "#B9C2E8"
MUTED = "#8792BD"
FAINT = "#5B6690"
ACCENT = "#FF2FB3"
LAVENDER = "#7AA2FF"
VIOLET = "#B14BF4"
MINT = "#4CC9F0"
SKY = "#4361EE"
AMBER = "#F72585"
ROSE = "#FF2FB3"
DANGER = "#F87171"
GRID = "rgba(255, 255, 255, 0.055)"

BODY_FONT_STACK = "'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif"
HEADING_FONT_STACK = "'Sora', 'Inter', 'Segoe UI', system-ui, sans-serif"

# One stable colour per ordered segment (low -> high observed purchase rate).
SEGMENT_COLORS: dict[int, str] = {
    0: "#5A6B8A",
    1: "#4361EE",
    2: "#5E60CE",
    3: "#7B2FF7",
    4: "#B14BF4",
    5: "#F72585",
    6: "#FF2FB3",
}

MEAN_COLOR = "#FF2FB3"
MEDIAN_COLOR = "#4CC9F0"

# Categorical mix palettes.
CATEGORY_COLORS: dict[str, dict[str, str]] = {
    "VisitorType": {
        "Returning_Visitor": "#8B7CF6",
        "New_Visitor": "#4CC9F0",
        "Other": "#F72585",
    },
    "Weekend": {"False": "#6E6A8F", "True": "#FF2FB3"},
    "Month": {
        "Jan": "#6D5BD0",
        "Feb": "#7C6FD8",
        "Mar": "#8B7CF6",
        "Apr": "#9B8AFB",
        "May": "#FF2FB3",
        "June": "#B79CFC",
        "Jul": "#6EA8FF",
        "Aug": "#4CC9F0",
        "Sep": "#F72585",
        "Oct": "#FB923C",
        "Nov": "#FF2FB3",
        "Dec": "#E879F9",
    },
}

CATEGORY_LABELS = {
    "VisitorType": "Visitor type",
    "Weekend": "Weekend visit",
    "Month": "Month",
}

PLOTLY_CONFIG: dict[str, Any] = {
    "displayModeBar": False,
    "responsive": True,
    "scrollZoom": False,
}


def segment_color(segment_id: int | str) -> str:
    return SEGMENT_COLORS.get(int(segment_id), ACCENT)


def rgba(hex_color: str, alpha: float) -> str:
    """Convert ``#RRGGBB`` to an ``rgba(...)`` string."""

    color = hex_color.lstrip("#")
    if len(color) != 6:
        return f"rgba(255, 47, 179, {alpha})"
    red, green, blue = (int(color[index : index + 2], 16) for index in (0, 2, 4))
    return f"rgba({red}, {green}, {blue}, {alpha})"


def category_color(feature: str, level: str) -> str:
    palette = CATEGORY_COLORS.get(feature, {})
    if level in palette:
        return palette[level]
    fallback = ["#FF2FB3", "#4CC9F0", "#6EA8FF", "#F72585", "#FF2FB3", "#7AA2FF"]
    return fallback[sum(ord(char) for char in str(level)) % len(fallback)]


# ---------------------------------------------------------------------------
# Embedded fonts (OFL: Inter, Sora) - keeps typography offline-safe
# ---------------------------------------------------------------------------
def _font_face(family: str, filename: str, weights: str) -> str:
    path = FONT_DIR / filename
    if not path.is_file():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        "@font-face {"
        f"font-family: '{family}';"
        "font-style: normal;"
        f"font-weight: {weights};"
        "font-display: swap;"
        f"src: url(data:font/woff2;base64,{encoded}) format('woff2');"
        "}"
    )


@lru_cache(maxsize=1)
def _font_faces() -> str:
    return "\n".join(
        filter(
            None,
            (
                _font_face("Inter", "Inter-latin.woff2", "400 700"),
                _font_face("Sora", "Sora-latin.woff2", "500 700"),
            ),
        )
    )


# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------
_BASE_CSS = r"""
:root {
  --vl-bg: #050816;
  --vl-sidebar: #070B1D;
  --vl-surface: #0B1026;
  --vl-surface-2: #111736;
  --vl-surface-3: #18204A;
  --vl-border: rgba(255, 255, 255, 0.075);
  --vl-border-strong: rgba(122, 162, 255, 0.30);
  --vl-text: #EEF2FF;
  --vl-text-2: #B9C2E8;
  --vl-muted: #8792BD;
  --vl-faint: #5B6690;
  --vl-accent: #FF2FB3;
  --vl-lavender: #7AA2FF;
  --vl-mint: #4CC9F0;
  --vl-rose: #FF2FB3;
  --vl-amber: #F72585;
  --vl-sky: #4361EE;
  --vl-danger: #F87171;
  --vl-radius: 20px;
  --vl-radius-sm: 14px;
  --vl-font-body: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
  --vl-font-head: 'Sora', 'Inter', 'Segoe UI', system-ui, sans-serif;
  --vl-mono: 'Consolas', 'SFMono-Regular', 'Menlo', monospace;
}

html, body {
  background: var(--vl-bg) !important;
  color: var(--vl-text);
  font-family: var(--vl-font-body);
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  text-rendering: optimizeLegibility;
}

.stApp {
  background:
    radial-gradient(1100px 520px at 88% -8%, rgba(177, 75, 244, 0.055), transparent 62%),
    radial-gradient(800px 420px at 30% 0%, rgba(76, 201, 240, 0.018), transparent 60%),
    var(--vl-bg) !important;
  color: var(--vl-text);
  font-family: var(--vl-font-body);
}

[data-testid="stAppViewContainer"] { background: transparent !important; }
[data-testid="stMain"] { background: transparent !important; }
[data-testid="stHeader"] {
  background: transparent !important;
  backdrop-filter: none !important;
  height: 2.8rem !important;
}
[data-testid="stDecoration"], [data-testid="stStatusWidget"] {
  display: none !important;
}
/* Keep the toolbar element itself (it hosts the "expand sidebar" button when
   the sidebar is collapsed) but hide every toolbar action inside it. */
[data-testid="stToolbar"] {
  display: flex !important;
  background: transparent !important;
  padding: 0 !important;
}
[data-testid="stToolbar"] > div > div > div > *:not([data-testid="stExpandSidebarButton"]):not(:has([data-testid="stExpandSidebarButton"])) {
  display: none !important;
}
[data-testid="stExpandSidebarButton"] {
  display: inline-flex !important;
  align-items: center;
  justify-content: center;
  width: 36px !important;
  height: 36px !important;
  min-height: 36px !important;
  border-radius: 11px !important;
  color: var(--vl-text-2) !important;
  background: var(--vl-surface) !important;
  border: 1px solid var(--vl-border) !important;
  /* Soft dark halo keeps the floating control legible over scrolling content
     without painting a hard header bar across the subtle page glow. */
  box-shadow:
    0 0 0 7px rgba(5, 8, 22, 0.72),
    0 0 0 16px rgba(5, 8, 22, 0.34),
    0 10px 22px -16px rgba(0, 0, 0, 0.85);
  cursor: pointer;
  transition: border-color 0.15s ease, background 0.15s ease, color 0.15s ease;
}
[data-testid="stExpandSidebarButton"]:hover {
  border-color: rgba(122, 162, 255, 0.42) !important;
  background: #111736 !important;
  color: #FFFFFF !important;
}
footer { display: none !important; }

[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1440px !important;
  padding: 3.35rem 2.6rem 4.5rem 2.6rem !important;
}

::selection { background: rgba(255, 47, 179, 0.35); color: #FFFFFF; }

::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.10); border-radius: 999px; border: 3px solid transparent; background-clip: content-box; }
::-webkit-scrollbar-thumb:hover { background: rgba(122, 162, 255, 0.28); border: 3px solid transparent; background-clip: content-box; }

/* ------------------------------------------------------------------ */
/* Sidebar                                                             */
/* ------------------------------------------------------------------ */
section[data-testid="stSidebar"] {
  background: var(--vl-sidebar) !important;
  border-right: 1px solid rgba(255, 255, 255, 0.06);
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  background: var(--vl-sidebar) !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
  padding: 0.65rem 0.9rem 0 0.9rem;
  height: auto;
}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
  padding: 0.35rem 1.1rem 1.35rem 1.1rem;
}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {
  /* Streamlit hides the collapse control until the sidebar is hovered. Keep it
     visible so the sidebar can be tucked away on desktop as well as mobile. */
  visibility: visible !important;
  display: inline-flex !important;
  align-items: center;
  justify-content: center;
}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
  display: inline-flex !important;
  align-items: center;
  justify-content: center;
  width: 30px !important;
  height: 30px !important;
  min-height: 30px !important;
  padding: 0 !important;
  border-radius: 10px !important;
  border: 1px solid transparent !important;
  background: rgba(255, 255, 255, 0.03) !important;
  color: var(--vl-muted) !important;
  cursor: pointer;
  transition: border-color 0.15s ease, background 0.15s ease, color 0.15s ease;
}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover {
  border-color: rgba(122, 162, 255, 0.32) !important;
  background: rgba(255, 255, 255, 0.06) !important;
  color: #FFFFFF !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button span {
  font-size: 18px !important;
}

.vl-brand {
  display: flex;
  align-items: center;
  gap: 0.72rem;
  padding: 0.55rem 0.25rem 1.25rem 0.25rem;
}
.vl-brand-mark {
  position: relative;
  width: 38px;
  height: 38px;
  flex: 0 0 38px;
  border-radius: 12px;
  background: linear-gradient(145deg, #7AA2FF 0%, #B14BF4 100%);
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 8px 24px -10px rgba(177, 75, 244, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.28);
}
.vl-brand-mark .vl-mark-lens {
  position: relative;
  display: block;
  width: 13px;
  height: 13px;
  margin: -3px 0 0 -3px;
  border: 2.2px solid #050816;
  border-radius: 50%;
}
.vl-brand-mark .vl-mark-lens::after {
  content: "";
  position: absolute;
  left: 10px;
  top: 11px;
  width: 8.5px;
  height: 2.4px;
  border-radius: 2px;
  background: #050816;
  transform: rotate(45deg);
  transform-origin: left center;
}
.vl-brand-mark .vl-mark-lens::before {
  content: "";
  position: absolute;
  left: 3.4px;
  top: 3.4px;
  width: 3px;
  height: 3px;
  border-radius: 50%;
  background: #050816;
}
.vl-brand-name {
  font-family: var(--vl-font-head);
  font-size: 1.18rem;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: #FFFFFF;
  line-height: 1.1;
}
.vl-brand-name span { color: var(--vl-lavender); }
.vl-brand-tag {
  margin-top: 0.24rem;
  font-size: 0.6rem;
  font-weight: 500;
  letter-spacing: 0.115em;
  text-transform: uppercase;
  white-space: nowrap;
  color: var(--vl-faint);
}

.vl-side-label {
  padding: 0.3rem 0.3rem 0.55rem 0.3rem;
  font-size: 0.64rem;
  font-weight: 600;
  letter-spacing: 0.17em;
  text-transform: uppercase;
  color: var(--vl-faint);
}

section[data-testid="stSidebar"] [data-testid="stRadio"] { margin-bottom: 0.2rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] {
  display: flex;
  flex-direction: column;
  gap: 0.3rem;
  counter-reset: nav;
}
section[data-testid="stSidebar"] label[data-baseweb="radio"] {
  position: relative;
  display: flex;
  align-items: center;
  width: 100%;
  margin: 0 !important;
  padding: 0.68rem 2.35rem 0.68rem 1.55rem;
  border-radius: 12px;
  border: 1px solid transparent;
  background: transparent;
  cursor: pointer;
  counter-increment: nav;
  transition: background 0.16s ease, border-color 0.16s ease;
}
section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover {
  background: rgba(255, 255, 255, 0.035);
}
section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {
  display: none !important;
}
section[data-testid="stSidebar"] label[data-baseweb="radio"] p {
  margin: 0 !important;
  font-family: var(--vl-font-body);
  font-size: 0.9rem !important;
  font-weight: 500 !important;
  line-height: 1.25 !important;
  color: var(--vl-text-2) !important;
  letter-spacing: 0.005em;
}
section[data-testid="stSidebar"] label[data-baseweb="radio"]::before {
  content: "";
  position: absolute;
  left: 0.72rem;
  top: 50%;
  width: 6px;
  height: 6px;
  border-radius: 999px;
  background: var(--vl-faint);
  transform: translateY(-50%);
  transition: background 0.16s ease, box-shadow 0.16s ease;
}
section[data-testid="stSidebar"] label[data-baseweb="radio"]::after {
  content: "0" counter(nav);
  position: absolute;
  right: 0.78rem;
  top: 50%;
  transform: translateY(-50%);
  font-family: var(--vl-font-body);
  font-size: 0.62rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  color: var(--vl-faint);
}
section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {
  background: rgba(255, 47, 179, 0.13);
  border-color: rgba(122, 162, 255, 0.26);
}
section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p {
  color: #FFFFFF !important;
  font-weight: 600 !important;
}
section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked)::before {
  background: var(--vl-accent);
  box-shadow: 0 0 0 4px rgba(255, 47, 179, 0.16);
}
section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked)::after {
  color: var(--vl-lavender);
}

.vl-side-card {
  margin-top: 1.75rem;
  padding: 1rem 0.95rem 0.9rem 0.95rem;
  border-radius: 16px;
  background: rgba(255, 255, 255, 0.025);
  border: 1px solid var(--vl-border);
}
.vl-side-card-label {
  font-size: 0.61rem;
  font-weight: 600;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--vl-faint);
  margin-bottom: 0.7rem;
}
.vl-side-row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.6rem;
  padding: 0.32rem 0;
  font-size: 0.75rem;
}
.vl-side-row span { color: var(--vl-muted); }
.vl-side-row strong {
  color: var(--vl-text);
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  text-align: right;
}
.vl-side-rule {
  height: 1px;
  background: rgba(255, 255, 255, 0.06);
  margin: 0.55rem 0 0.6rem 0;
}
.vl-privacy {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.68rem;
  font-weight: 500;
  color: #A5F3FC;
  background: rgba(76, 201, 240, 0.07);
  border: 1px solid rgba(76, 201, 240, 0.16);
  border-radius: 999px;
  padding: 0.28rem 0.6rem;
}
.vl-privacy::before {
  content: "";
  width: 5px;
  height: 5px;
  border-radius: 999px;
  background: var(--vl-mint);
}
.vl-side-foot {
  margin: 0.8rem 0.25rem 0 0.25rem;
  font-size: 0.66rem;
  line-height: 1.55;
  color: var(--vl-faint);
}

.vl-setup-side {
  margin: 0.9rem 0.2rem 0 0.2rem;
  padding: 0.9rem 0.95rem;
  border-radius: 14px;
  border: 1px solid rgba(248, 113, 113, 0.22);
  background: rgba(248, 113, 113, 0.06);
  font-size: 0.78rem;
  line-height: 1.5;
  color: #FCA5A5;
}

/* ------------------------------------------------------------------ */
/* Typography & page header                                            */
/* ------------------------------------------------------------------ */
.vl-page-head { padding: 0.2rem 0 0.65rem 0; }
.vl-topbar {
  display: flex;
  align-items: center;
  gap: 0.55rem;
  padding-bottom: 0.85rem;
  margin-bottom: 1.15rem;
  border-bottom: 1px solid rgba(255, 255, 255, 0.06);
}
.vl-topbar-brand {
  font-family: var(--vl-font-head);
  font-size: 0.92rem;
  font-weight: 600;
  letter-spacing: -0.018em;
  color: #FFFFFF;
}
.vl-topbar-sep { color: var(--vl-faint); font-size: 0.82rem; }
.vl-topbar-crumb {
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--vl-muted);
}
.vl-demo-badge {
  margin-left: auto;
  display: inline-flex;
  align-items: center;
  padding: 0.28rem 0.62rem;
  border-radius: 999px;
  border: 1px solid rgba(76, 201, 240, 0.24);
  background: rgba(76, 201, 240, 0.07);
  color: #A5F3FC;
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  white-space: nowrap;
}

/* Landing product entry */
.vl-landing-hero {
  padding: 2.4rem 2.2rem 2.1rem 2.2rem;
  border-radius: 24px;
  border: 1px solid var(--vl-border);
  background:
    radial-gradient(720px 300px at 88% -10%, rgba(255, 47, 179, 0.13), transparent 62%),
    linear-gradient(180deg, rgba(255, 255, 255, 0.035), rgba(255, 255, 255, 0.0) 58%),
    var(--vl-surface);
  margin-bottom: 1.1rem;
}
.vl-landing-badges { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 1.35rem; }
.vl-landing-hero .vl-demo-badge { margin-left: 0; }
.vl-landing-badge-soft {
  display: inline-flex; align-items: center; padding: 0.28rem 0.62rem; border-radius: 999px;
  border: 1px solid var(--vl-border); background: rgba(255,255,255,0.025);
  color: var(--vl-text-2); font-size: 0.68rem; font-weight: 500; white-space: nowrap;
}
.vl-landing-title {
  margin: 0.2rem 0 0 0;
  font-family: var(--vl-font-head);
  font-size: clamp(2.15rem, 4.2vw, 3.55rem);
  font-weight: 600;
  line-height: 1.04;
  letter-spacing: -0.035em;
  color: #FFFFFF;
  max-width: 980px;
}
.vl-landing-sub {
  margin: 1.15rem 0 0 0;
  max-width: 820px;
  font-size: 1.02rem;
  line-height: 1.7;
  color: var(--vl-text-2);
}
.vl-landing-points { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 1.35rem; }
.vl-landing-points span {
  padding: 0.38rem 0.68rem; border-radius: 999px; border: 1px solid rgba(255,255,255,0.07);
  background: rgba(255,255,255,0.025); color: var(--vl-muted); font-size: 0.72rem; font-weight: 500;
}
.vl-feature-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.85rem; margin-top: 0.35rem; }
.vl-feature-card {
  padding: 1.15rem 1.1rem 1.05rem 1.1rem;
  border-radius: 18px;
  border: 1px solid var(--vl-border);
  background: linear-gradient(180deg, rgba(255,255,255,0.026), rgba(255,255,255,0)), var(--vl-surface);
  min-height: 142px;
}
.vl-feature-kicker { font-size: 0.62rem; font-weight: 600; letter-spacing: 0.16em; text-transform: uppercase; color: var(--vl-faint); margin-bottom: 0.55rem; }
.vl-feature-title { margin: 0; font-family: var(--vl-font-head); font-size: 1rem; font-weight: 600; letter-spacing: -0.014em; color: #EEF2FF; }
.vl-feature-text { margin: 0.55rem 0 0 0; font-size: 0.8rem; line-height: 1.6; color: var(--vl-muted); }
.vl-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 0.55rem;
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.19em;
  text-transform: uppercase;
  color: var(--vl-lavender);
  margin-bottom: 0.85rem;
}
.vl-eyebrow::before {
  content: "";
  width: 18px;
  height: 1px;
  background: rgba(122, 162, 255, 0.55);
}
.vl-title {
  margin: 0;
  font-family: var(--vl-font-head);
  font-size: clamp(1.85rem, 2.9vw, 2.7rem);
  font-weight: 600;
  line-height: 1.08;
  letter-spacing: -0.032em;
  color: #FFFFFF;
}
.vl-subtitle {
  margin: 0.85rem 0 0 0;
  max-width: 760px;
  font-size: 0.98rem;
  line-height: 1.65;
  color: var(--vl-text-2);
}
.vl-chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-top: 1.05rem;
}
.vl-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.42rem;
  padding: 0.34rem 0.68rem;
  border-radius: 999px;
  border: 1px solid var(--vl-border);
  background: rgba(255, 255, 255, 0.025);
  font-size: 0.72rem;
  font-weight: 500;
  color: var(--vl-text-2);
  white-space: nowrap;
}
.vl-chip.is-accent {
  border-color: rgba(122, 162, 255, 0.24);
  background: rgba(255, 47, 179, 0.09);
  color: var(--vl-lavender);
}
.vl-chip.is-mint {
  border-color: rgba(76, 201, 240, 0.2);
  background: rgba(76, 201, 240, 0.06);
  color: #A5F3FC;
}
.vl-chip code {
  font-family: var(--vl-mono);
  font-size: 0.7rem;
  color: var(--vl-lavender);
  background: transparent;
}

.vl-section { margin-top: 1.55rem; }
.vl-section-head { margin-bottom: 0.85rem; }
.vl-section-kicker {
  font-size: 0.64rem;
  font-weight: 600;
  letter-spacing: 0.17em;
  text-transform: uppercase;
  color: var(--vl-faint);
  margin-bottom: 0.38rem;
}
.vl-section-title {
  margin: 0;
  font-family: var(--vl-font-head);
  font-size: 1.18rem;
  font-weight: 600;
  letter-spacing: -0.016em;
  color: #EEF2FF;
}
.vl-section-sub {
  margin: 0.36rem 0 0 0;
  max-width: 820px;
  font-size: 0.86rem;
  line-height: 1.6;
  color: var(--vl-muted);
}

/* ------------------------------------------------------------------ */
/* KPI cards                                                           */
/* ------------------------------------------------------------------ */
.vl-kpi-grid {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 0.85rem;
  margin-top: 0.65rem;
}
.vl-kpi-grid.is-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.vl-kpi-grid.is-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.vl-kpi {
  position: relative;
  padding: 1.05rem 1.05rem 0.98rem 1.05rem;
  border-radius: 18px;
  background: linear-gradient(180deg, rgba(255, 255, 255, 0.028) 0%, rgba(255, 255, 255, 0) 55%), var(--vl-surface);
  border: 1px solid var(--vl-border);
  min-height: 126px;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  transition: border-color 0.18s ease, background 0.18s ease;
}
.vl-kpi:hover { border-color: rgba(122, 162, 255, 0.24); background-color: #111736; }
.vl-kpi::after {
  content: "";
  position: absolute;
  left: 1.05rem;
  top: 0;
  width: 26px;
  height: 2px;
  border-radius: 0 0 2px 2px;
  background: var(--kpi-accent, var(--vl-accent));
  opacity: 0.9;
}
.vl-kpi-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
}
.vl-kpi-label {
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.095em;
  text-transform: uppercase;
  color: var(--vl-muted);
  line-height: 1.4;
}
.vl-kpi-dot {
  width: 6px;
  height: 6px;
  border-radius: 999px;
  background: var(--kpi-accent, var(--vl-accent));
  box-shadow: 0 0 0 4px rgba(255, 255, 255, 0.055);
  flex: 0 0 6px;
}
.vl-kpi-value {
  margin-top: auto;
  padding-top: 0.7rem;
  font-family: var(--vl-font-head);
  font-size: clamp(1.55rem, 2.15vw, 2.0rem);
  font-weight: 600;
  line-height: 1.05;
  letter-spacing: -0.035em;
  color: #FFFFFF;
  font-variant-numeric: tabular-nums;
}
.vl-kpi-value.is-text { font-size: clamp(1.05rem, 1.3vw, 1.24rem); line-height: 1.25; letter-spacing: -0.02em; }
.vl-kpi-detail {
  margin-top: 0.46rem;
  font-size: 0.74rem;
  line-height: 1.5;
  color: var(--vl-muted);
}
.vl-kpi-detail strong { color: var(--vl-text-2); font-weight: 600; }

/* ------------------------------------------------------------------ */
/* Panels, callouts, lists                                             */
/* ------------------------------------------------------------------ */
.vl-panel {
  background: var(--vl-surface);
  border: 1px solid var(--vl-border);
  border-radius: var(--vl-radius);
  padding: 1.2rem 1.3rem 1.15rem 1.3rem;
}
.vl-panel.is-tight { padding: 1rem 1.05rem; }
.vl-panel.is-accent {
  border-color: rgba(122, 162, 255, 0.2);
  background: linear-gradient(160deg, rgba(255, 47, 179, 0.085) 0%, rgba(11, 16, 38, 0) 46%), var(--vl-surface);
}
.vl-panel-eyebrow {
  font-size: 0.63rem;
  font-weight: 600;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--vl-faint);
  margin-bottom: 0.55rem;
}
.vl-panel-title {
  margin: 0;
  font-family: var(--vl-font-head);
  font-size: 1.02rem;
  font-weight: 600;
  letter-spacing: -0.015em;
  color: #EEF2FF;
}
.vl-panel-sub {
  margin: 0.35rem 0 0 0;
  font-size: 0.83rem;
  line-height: 1.6;
  color: var(--vl-muted);
}
.vl-panel-text {
  margin: 0;
  font-size: 0.86rem;
  line-height: 1.68;
  color: var(--vl-text-2);
}
.vl-panel-text + .vl-panel-text { margin-top: 0.7rem; }
.vl-panel-text strong { color: #FFFFFF; font-weight: 600; }

.vl-grid-2, .vl-grid-3, .vl-grid-4 { display: grid; gap: 0.85rem; }
.vl-grid-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.vl-grid-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.vl-grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.vl-grid-2.is-wide-left { grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr); }
.vl-grid-2.is-wide-right { grid-template-columns: minmax(0, 1fr) minmax(0, 1.55fr); }

.vl-insight-list { display: grid; gap: 0.2rem; }
.vl-insight-list.is-two-col { grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: 1.6rem; }
.vl-insight {
  display: flex;
  gap: 0.7rem;
  padding: 0.62rem 0;
  border-bottom: 1px solid rgba(255, 255, 255, 0.055);
}
.vl-insight:last-child { border-bottom: none; padding-bottom: 0.15rem; }
.vl-insight:first-child { padding-top: 0.15rem; }
.vl-insight-mark {
  margin-top: 0.36rem;
  width: 6px;
  height: 6px;
  flex: 0 0 6px;
  border-radius: 999px;
  background: var(--vl-accent);
  box-shadow: 0 0 0 3px rgba(255, 47, 179, 0.12);
}
.vl-insight-text {
  font-size: 0.83rem;
  line-height: 1.62;
  color: var(--vl-text-2);
}
.vl-insight-text strong { color: #FFFFFF; font-weight: 600; }
.vl-insight-text em { font-style: normal; color: var(--vl-lavender); }

.vl-callout {
  display: flex;
  gap: 0.8rem;
  align-items: flex-start;
  padding: 0.9rem 1.05rem;
  border-radius: 16px;
  border: 1px solid rgba(122, 162, 255, 0.17);
  background: rgba(255, 47, 179, 0.055);
}
.vl-callout.is-warning {
  border-color: rgba(247, 37, 133, 0.2);
  background: rgba(247, 37, 133, 0.055);
}
.vl-callout.is-danger {
  border-color: rgba(248, 113, 113, 0.24);
  background: rgba(248, 113, 113, 0.065);
}
.vl-callout-icon {
  flex: 0 0 auto;
  width: 22px;
  height: 22px;
  border-radius: 8px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 0.72rem;
  font-weight: 700;
  color: var(--vl-lavender);
  background: rgba(255, 47, 179, 0.14);
  border: 1px solid rgba(122, 162, 255, 0.2);
  margin-top: 0.05rem;
}
.vl-callout.is-warning .vl-callout-icon { color: var(--vl-amber); background: rgba(247, 37, 133, 0.1); border-color: rgba(247, 37, 133, 0.2); }
.vl-callout.is-danger .vl-callout-icon { color: #FCA5A5; background: rgba(248, 113, 113, 0.12); border-color: rgba(248, 113, 113, 0.22); }
.vl-callout-body { min-width: 0; }
.vl-callout-label {
  font-size: 0.64rem;
  font-weight: 600;
  letter-spacing: 0.15em;
  text-transform: uppercase;
  color: var(--vl-lavender);
  margin-bottom: 0.26rem;
}
.vl-callout.is-warning .vl-callout-label { color: var(--vl-amber); }
.vl-callout.is-danger .vl-callout-label { color: #FCA5A5; }
.vl-callout-text {
  font-size: 0.83rem;
  line-height: 1.62;
  color: var(--vl-text-2);
}
.vl-callout-text strong { color: #FFFFFF; font-weight: 600; }
.vl-callout-text code, .vl-code {
  font-family: var(--vl-mono);
  font-size: 0.78rem;
  color: var(--vl-lavender);
  background: rgba(255, 255, 255, 0.05);
  padding: 0.1rem 0.36rem;
  border-radius: 6px;
  word-break: break-all;
}

/* ------------------------------------------------------------------ */
/* Tables                                                              */
/* ------------------------------------------------------------------ */
.vl-table-wrap {
  border: 1px solid var(--vl-border);
  border-radius: 16px;
  overflow-x: auto;
  background: rgba(255, 255, 255, 0.012);
}
.vl-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.8rem;
  font-variant-numeric: tabular-nums;
}
.vl-table th {
  text-align: left;
  padding: 0.72rem 0.85rem;
  font-size: 0.62rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--vl-muted);
  background: rgba(255, 255, 255, 0.022);
  border-bottom: 1px solid var(--vl-border);
  white-space: nowrap;
}
.vl-table td {
  padding: 0.72rem 0.85rem;
  border-bottom: 1px solid rgba(255, 255, 255, 0.05);
  color: var(--vl-text-2);
  vertical-align: middle;
  white-space: nowrap;
}
.vl-table tr:last-child td { border-bottom: none; }
.vl-table tbody tr { transition: background 0.14s ease; }
.vl-table tbody tr:hover { background: rgba(255, 255, 255, 0.025); }
.vl-table th.num, .vl-table td.num { text-align: right; }
.vl-table td.strong { color: #FFFFFF; font-weight: 600; }
.vl-table td.muted { color: var(--vl-muted); }
.vl-table tr.is-selected { background: rgba(255, 47, 179, 0.105); }
.vl-table tr.is-selected td { color: #EEF2FF; border-bottom-color: rgba(122, 162, 255, 0.12); }
.vl-table tr.is-highlight { background: rgba(255, 47, 179, 0.09); }
.vl-table tr.is-highlight td { color: #FFFFFF; }
.vl-table tr.is-total td { color: #FFFFFF; font-weight: 600; background: rgba(255, 255, 255, 0.025); }
.vl-table.is-compact th, .vl-table.is-compact td { padding: 0.56rem 0.7rem; }
.vl-table-wrap.is-plain { border: none; border-radius: 0; background: transparent; }
.vl-table-note {
  margin-top: 0.65rem;
  font-size: 0.72rem;
  line-height: 1.55;
  color: var(--vl-faint);
}

/* ------------------------------------------------------------------ */
/* Segment badges, hero, tiles, mix bars                               */
/* ------------------------------------------------------------------ */
.vl-seg {
  display: inline-flex;
  align-items: center;
  gap: 0.42rem;
  font-weight: 500;
  color: var(--vl-text);
  white-space: nowrap;
}
.vl-seg-dot {
  width: 8px;
  height: 8px;
  border-radius: 3px;
  background: var(--seg-color, var(--vl-accent));
  flex: 0 0 8px;
}
.vl-seg-id {
  font-size: 0.66rem;
  font-weight: 600;
  color: var(--vl-muted);
  font-variant-numeric: tabular-nums;
  letter-spacing: 0.04em;
}

.vl-hero {
  position: relative;
  border-radius: 24px;
  border: 1px solid rgba(122, 162, 255, 0.18);
  background:
    radial-gradient(620px 240px at 92% -30%, rgba(255, 47, 179, 0.16), transparent 70%),
    linear-gradient(180deg, rgba(255, 255, 255, 0.025) 0%, rgba(255, 255, 255, 0) 60%),
    var(--vl-surface);
  padding: 1.4rem 1.5rem 1.25rem 1.5rem;
  overflow: hidden;
}
.vl-hero-top { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: 1rem; }
.vl-hero-id {
  display: inline-flex;
  align-items: center;
  gap: 0.55rem;
  font-size: 0.66rem;
  font-weight: 600;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--seg-color, var(--vl-lavender));
  margin-bottom: 0.55rem;
}
.vl-hero-id::before {
  content: "";
  width: 8px;
  height: 8px;
  border-radius: 3px;
  background: var(--seg-color, var(--vl-accent));
}
.vl-hero-title {
  margin: 0;
  font-family: var(--vl-font-head);
  font-size: clamp(1.75rem, 3vw, 2.4rem);
  font-weight: 600;
  letter-spacing: -0.032em;
  line-height: 1.05;
  color: #FFFFFF;
}
.vl-hero-desc {
  margin: 0.8rem 0 0 0;
  max-width: 780px;
  font-size: 0.93rem;
  line-height: 1.68;
  color: var(--vl-text-2);
}
.vl-tag-row { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.9rem; }
.vl-tag {
  display: inline-flex;
  align-items: center;
  padding: 0.3rem 0.62rem;
  border-radius: 8px;
  border: 1px solid rgba(255, 255, 255, 0.085);
  background: rgba(255, 255, 255, 0.035);
  font-size: 0.7rem;
  font-weight: 500;
  color: var(--vl-text-2);
}
.vl-hero-metrics {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(128px, 1fr));
  gap: 0.7rem;
  margin-top: 1.25rem;
  padding-top: 1.1rem;
  border-top: 1px solid rgba(255, 255, 255, 0.065);
}
.vl-hero-metric {
  padding: 0.75rem 0.8rem;
  border-radius: 14px;
  background: rgba(255, 255, 255, 0.028);
  border: 1px solid rgba(255, 255, 255, 0.055);
}
.vl-hero-metric-label {
  font-size: 0.62rem;
  font-weight: 600;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: var(--vl-muted);
}
.vl-hero-metric-value {
  margin-top: 0.32rem;
  font-family: var(--vl-font-head);
  font-size: 1.34rem;
  font-weight: 600;
  letter-spacing: -0.03em;
  color: #FFFFFF;
  font-variant-numeric: tabular-nums;
  line-height: 1.15;
}
.vl-hero-metric-note {
  margin-top: 0.22rem;
  font-size: 0.69rem;
  color: var(--vl-muted);
}
.vl-hero-foot {
  margin-top: 0.95rem;
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem 1rem;
  align-items: center;
  justify-content: space-between;
  font-size: 0.71rem;
  color: var(--vl-faint);
}
.vl-hero-foot code {
  font-family: var(--vl-mono);
  font-size: 0.69rem;
  color: var(--vl-muted);
  background: rgba(255, 255, 255, 0.04);
  padding: 0.12rem 0.38rem;
  border-radius: 6px;
}

.vl-tile-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.6rem;
}
.vl-tile-grid.is-three { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.vl-tile {
  padding: 0.78rem 0.82rem 0.75rem 0.82rem;
  border-radius: 14px;
  background: rgba(255, 255, 255, 0.024);
  border: 1px solid rgba(255, 255, 255, 0.055);
}
.vl-tile-label {
  font-size: 0.62rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--vl-muted);
  line-height: 1.4;
}
.vl-tile-value {
  margin-top: 0.35rem;
  font-family: var(--vl-font-head);
  font-size: 1.2rem;
  font-weight: 600;
  letter-spacing: -0.025em;
  color: #FFFFFF;
  line-height: 1.2;
  font-variant-numeric: tabular-nums;
}
.vl-tile-sub {
  margin-top: 0.3rem;
  font-size: 0.69rem;
  line-height: 1.5;
  color: var(--vl-muted);
}
.vl-tile-sub strong { color: var(--vl-text-2); font-weight: 600; }
.vl-tile-sub .up { color: var(--vl-mint); }
.vl-tile-sub .down { color: #FDA4AF; }

.vl-mix-bar {
  display: flex;
  width: 100%;
  height: 12px;
  border-radius: 999px;
  overflow: hidden;
  background: rgba(255, 255, 255, 0.055);
  gap: 2px;
}
.vl-mix-seg { height: 100%; min-width: 3px; border-radius: 3px; }
.vl-mix-legend { display: grid; gap: 0.52rem; margin-top: 0.9rem; }
.vl-mix-legend.is-two-col { grid-template-columns: minmax(0, 1fr); column-gap: 1.1rem; }
.vl-mix-row { display: flex; align-items: center; justify-content: space-between; gap: 0.6rem; font-size: 0.78rem; color: var(--vl-text-2); }
.vl-mix-key { display: inline-flex; align-items: center; gap: 0.5rem; min-width: 0; }
.vl-mix-dot { width: 8px; height: 8px; border-radius: 3px; flex: 0 0 8px; }
.vl-mix-value { color: #FFFFFF; font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap; }
.vl-mix-value span { color: var(--vl-muted); font-weight: 400; margin-left: 0.35rem; font-size: 0.72rem; }
.vl-facts {
  display: grid;
  gap: 0.35rem;
  margin-top: 1rem;
  padding-top: 0.85rem;
  border-top: 1px solid rgba(255, 255, 255, 0.06);
}
.vl-fact { display: flex; justify-content: space-between; gap: 0.7rem; font-size: 0.75rem; color: var(--vl-muted); }
.vl-fact strong { color: var(--vl-text-2); font-weight: 600; text-align: right; }

/* ------------------------------------------------------------------ */
/* Methodology helpers                                                 */
/* ------------------------------------------------------------------ */
.vl-stepper {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.7rem;
}
.vl-step {
  position: relative;
  padding: 1rem 0.95rem 0.95rem 0.95rem;
  border-radius: 16px;
  background: var(--vl-surface);
  border: 1px solid var(--vl-border);
}
.vl-step-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border-radius: 9px;
  background: rgba(255, 47, 179, 0.12);
  border: 1px solid rgba(122, 162, 255, 0.18);
  color: var(--vl-lavender);
  font-size: 0.65rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  margin-bottom: 0.72rem;
}
.vl-step-title {
  font-family: var(--vl-font-head);
  font-size: 0.88rem;
  font-weight: 600;
  color: #FFFFFF;
  letter-spacing: -0.01em;
  line-height: 1.3;
}
.vl-step-text {
  margin-top: 0.38rem;
  font-size: 0.75rem;
  line-height: 1.58;
  color: var(--vl-muted);
}
.vl-step-text code, .vl-kv-val code, .vl-panel-text code, .vl-insight-text code {
  font-family: var(--vl-mono);
  font-size: 0.74rem;
  color: var(--vl-lavender);
  background: rgba(255, 255, 255, 0.05);
  padding: 0.08rem 0.3rem;
  border-radius: 5px;
}

.vl-kv { display: grid; }
.vl-kv-row {
  display: flex;
  justify-content: space-between;
  gap: 1rem;
  padding: 0.56rem 0;
  border-bottom: 1px solid rgba(255, 255, 255, 0.055);
  font-size: 0.79rem;
}
.vl-kv-row:last-child { border-bottom: none; padding-bottom: 0.1rem; }
.vl-kv-key { color: var(--vl-muted); flex: 0 0 auto; }
.vl-kv-val { color: var(--vl-text-2); font-weight: 500; text-align: right; min-width: 0; overflow-wrap: anywhere; }
.vl-kv-val strong { color: #FFFFFF; font-weight: 600; }
.vl-kv-val.is-mono { font-family: var(--vl-mono); font-size: 0.72rem; line-height: 1.5; }

.vl-diff-grid { display: grid; gap: 0.6rem; }
.vl-diff {
  padding: 0.85rem 0.9rem;
  border-radius: 14px;
  background: rgba(255, 255, 255, 0.024);
  border: 1px solid rgba(255, 255, 255, 0.055);
}
.vl-diff-title {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 0.8rem;
  font-weight: 600;
  color: #FFFFFF;
  margin-bottom: 0.3rem;
}
.vl-diff-index {
  font-size: 0.62rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  color: var(--vl-lavender);
  background: rgba(255, 47, 179, 0.12);
  border-radius: 6px;
  padding: 0.14rem 0.36rem;
}
.vl-diff-text { font-size: 0.77rem; line-height: 1.6; color: var(--vl-muted); }

.vl-legend-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem 0.9rem;
  margin-top: 0.15rem;
}
.vl-legend-item {
  display: inline-flex;
  align-items: center;
  gap: 0.42rem;
  font-size: 0.72rem;
  line-height: 1.4;
  color: var(--vl-muted);
  white-space: nowrap;
}
.vl-legend-item i {
  width: 8px;
  height: 8px;
  flex: 0 0 8px;
  border-radius: 3px;
  background: var(--sw, var(--vl-accent));
}
.vl-legend-item strong { color: var(--vl-text-2); font-weight: 600; }

.vl-note-inline {
  font-size: 0.7rem;
  line-height: 1.5;
  color: var(--vl-faint);
}
.vl-panel + .vl-panel { margin-top: 0; }

/* ------------------------------------------------------------------ */
/* Session explorer result                                             */
/* ------------------------------------------------------------------ */
.vl-latest {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem 0.85rem;
  padding: 0.6rem 0.95rem;
  margin: 0.35rem 0 0.85rem 0;
  border-radius: 14px;
  background: rgba(255, 47, 179, 0.055);
  border: 1px solid rgba(122, 162, 255, 0.18);
  font-size: 0.78rem;
  line-height: 1.45;
  color: var(--vl-muted);
}
.vl-latest-label {
  font-size: 0.61rem;
  font-weight: 600;
  letter-spacing: 0.15em;
  text-transform: uppercase;
  color: var(--vl-lavender);
  white-space: nowrap;
}
.vl-latest .vl-seg { font-size: 0.8rem; color: #FFFFFF; font-weight: 600; }
.vl-latest .vl-seg-id { background: rgba(255, 255, 255, 0.08); color: var(--vl-text-2); }
.vl-latest-meta { color: var(--vl-muted); }
.vl-latest-meta strong { color: var(--vl-text-2); font-weight: 600; }
.vl-latest-jump {
  margin-left: auto;
  font-size: 0.75rem;
  font-weight: 600;
  color: var(--vl-lavender) !important;
  text-decoration: none !important;
  white-space: nowrap;
  border-bottom: 1px solid rgba(122, 162, 255, 0.3);
}
.vl-latest-jump:hover { color: #FFFFFF !important; border-bottom-color: rgba(255, 255, 255, 0.55); }

.vl-result-hero {
  position: relative;
  border-radius: 24px;
  border: 1px solid rgba(122, 162, 255, 0.2);
  background:
    radial-gradient(560px 220px at 6% -30%, rgba(255, 47, 179, 0.17), transparent 70%),
    linear-gradient(180deg, rgba(255, 255, 255, 0.025) 0%, rgba(255, 255, 255, 0) 60%),
    var(--vl-surface);
  padding: 1.35rem 1.45rem 1.25rem 1.45rem;
}
.vl-result-top { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: 0.9rem; }
.vl-result-kicker {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 0.65rem;
  font-weight: 600;
  letter-spacing: 0.17em;
  text-transform: uppercase;
  color: var(--vl-muted);
  margin-bottom: 0.55rem;
}
.vl-result-title {
  margin: 0;
  font-family: var(--vl-font-head);
  font-size: clamp(1.6rem, 2.7vw, 2.15rem);
  font-weight: 600;
  letter-spacing: -0.03em;
  line-height: 1.08;
  color: #FFFFFF;
}
.vl-result-title .seg-dot {
  display: inline-block;
  width: 12px;
  height: 12px;
  border-radius: 4px;
  margin-right: 0.55rem;
  vertical-align: 0.12em;
  background: var(--seg-color, var(--vl-accent));
}
.vl-result-sub {
  margin: 0.65rem 0 0 0;
  max-width: 760px;
  font-size: 0.89rem;
  line-height: 1.65;
  color: var(--vl-text-2);
}
.vl-result-metrics {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 0.65rem;
  margin-top: 1.15rem;
}
.vl-result-metric {
  padding: 0.78rem 0.85rem;
  border-radius: 14px;
  background: rgba(255, 255, 255, 0.028);
  border: 1px solid rgba(255, 255, 255, 0.055);
}
.vl-result-metric .lbl {
  font-size: 0.61rem;
  font-weight: 600;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: var(--vl-muted);
}
.vl-result-metric .val {
  margin-top: 0.32rem;
  font-family: var(--vl-font-head);
  font-size: 1.22rem;
  font-weight: 600;
  letter-spacing: -0.025em;
  color: #FFFFFF;
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
}
.vl-result-metric .note {
  margin-top: 0.26rem;
  font-size: 0.69rem;
  line-height: 1.5;
  color: var(--vl-muted);
}

/* ------------------------------------------------------------------ */
/* Streamlit widget styling                                            */
/* ------------------------------------------------------------------ */
[data-testid="stWidgetLabel"] p {
  font-family: var(--vl-font-body) !important;
  font-size: 0.68rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.1em !important;
  text-transform: uppercase !important;
  color: var(--vl-muted) !important;
}
[data-testid="stNumberInput"] [data-testid="stWidgetLabel"] p {
  font-size: 0.8rem !important;
  font-weight: 500 !important;
  letter-spacing: 0.005em !important;
  text-transform: none !important;
  color: var(--vl-text-2) !important;
}

/* Main-content segmented pill radio (segment selector).
   Streamlit 1.69 renders React Aria radios: label[data-testid="stRadioOption"]
   inside [data-testid="stRadioGroup"], with the visual dot as the first child
   div of the label's inner wrapper. */
[data-testid="stMain"] [data-testid="stRadio"] { margin-bottom: 0.1rem; }
[data-testid="stMain"] [data-testid="stRadioGroup"] {
  display: flex !important;
  flex-wrap: wrap !important;
  flex-direction: row !important;
  gap: 0.45rem !important;
  width: 100%;
}
[data-testid="stMain"] [data-testid="stRadioGroup"] > div {
  flex: 0 0 auto;
  margin: 0 !important;
  padding: 0 !important;
}
[data-testid="stMain"] label[data-testid="stRadioOption"] {
  display: inline-flex !important;
  align-items: center;
  margin: 0 !important;
  padding: 0.52rem 0.9rem !important;
  border-radius: 999px !important;
  border: 1px solid var(--vl-border) !important;
  background: rgba(255, 255, 255, 0.025) !important;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease;
}
[data-testid="stMain"] label[data-testid="stRadioOption"] > div > div:first-child {
  display: none !important;
}
[data-testid="stMain"] label[data-testid="stRadioOption"] p {
  margin: 0 !important;
  font-family: var(--vl-font-body) !important;
  font-size: 0.79rem !important;
  font-weight: 500 !important;
  line-height: 1.2 !important;
  letter-spacing: 0 !important;
  color: var(--vl-text-2) !important;
  white-space: nowrap;
}
[data-testid="stMain"] label[data-testid="stRadioOption"]:hover {
  background: rgba(255, 255, 255, 0.045) !important;
  border-color: rgba(122, 162, 255, 0.28) !important;
}
[data-testid="stMain"] label[data-testid="stRadioOption"][data-selected="true"],
[data-testid="stMain"] label[data-testid="stRadioOption"]:has(input:checked) {
  background: rgba(255, 47, 179, 0.17) !important;
  border-color: rgba(122, 162, 255, 0.55) !important;
  box-shadow: inset 0 0 0 1px rgba(122, 162, 255, 0.12);
}
[data-testid="stMain"] label[data-testid="stRadioOption"][data-selected="true"] p,
[data-testid="stMain"] label[data-testid="stRadioOption"]:has(input:checked) p {
  color: #FFFFFF !important;
  font-weight: 600 !important;
}

/* Select boxes (Streamlit 1.69 React Aria combobox) */
[data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"] {
  background: var(--vl-surface) !important;
  border: 1px solid rgba(255, 255, 255, 0.09) !important;
  border-radius: 12px !important;
  min-height: 2.6rem;
  color: var(--vl-text) !important;
  font-family: var(--vl-font-body);
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"]:hover {
  border-color: rgba(122, 162, 255, 0.3) !important;
}
[data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"]:focus-within {
  border-color: rgba(122, 162, 255, 0.6) !important;
  box-shadow: 0 0 0 3px rgba(177, 75, 244, 0.14) !important;
}
[data-testid="stSelectbox"] .react-aria-ComboBox input {
  color: #EEF2FF !important;
  font-family: var(--vl-font-body) !important;
  font-size: 0.86rem !important;
  font-weight: 500;
  -webkit-text-fill-color: #EEF2FF !important;
}
[data-testid="stSelectbox"] .react-aria-ComboBox button svg {
  color: var(--vl-muted) !important;
  fill: var(--vl-muted) !important;
}
div[data-baseweb="popover"] div[role="listbox"],
.react-aria-Popover [role="listbox"] {
  background: #111736 !important;
  border: 1px solid rgba(255, 255, 255, 0.1) !important;
  border-radius: 12px !important;
  padding: 0.3rem !important;
}
div[data-baseweb="popover"] div[role="option"],
.react-aria-Popover [role="option"] {
  color: var(--vl-text-2) !important;
  font-family: var(--vl-font-body) !important;
  font-size: 0.84rem !important;
  border-radius: 8px !important;
}
div[data-baseweb="popover"] div[role="option"]:hover,
div[data-baseweb="popover"] div[role="option"][aria-selected="true"],
.react-aria-Popover [role="option"]:hover,
.react-aria-Popover [role="option"][data-focused],
.react-aria-Popover [role="option"][data-selected="true"] {
  background: rgba(255, 47, 179, 0.14) !important;
  color: #FFFFFF !important;
}

/* Number inputs (Streamlit 1.69 React Aria text field) */
[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"] {
  background: var(--vl-surface) !important;
  border: 1px solid rgba(255, 255, 255, 0.09) !important;
  border-radius: 12px !important;
  min-height: 2.62rem;
  overflow: hidden;
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]:hover {
  border-color: rgba(122, 162, 255, 0.3) !important;
}
[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]:focus-within {
  border-color: rgba(122, 162, 255, 0.62) !important;
  box-shadow: 0 0 0 3px rgba(177, 75, 244, 0.15) !important;
}
[data-testid="stNumberInput"] input {
  background: transparent !important;
  color: #EEF2FF !important;
  -webkit-text-fill-color: #EEF2FF !important;
  font-family: var(--vl-font-body) !important;
  font-size: 0.9rem !important;
  font-variant-numeric: tabular-nums;
  padding: 0.58rem 0.78rem !important;
}
[data-testid="stNumberInput"] input::placeholder { color: var(--vl-faint) !important; }
[data-testid="stNumberInputContainer"] button {
  background: transparent !important;
  border: none !important;
  border-left: 1px solid rgba(255, 255, 255, 0.06) !important;
  color: var(--vl-muted) !important;
  min-width: 1.9rem !important;
}
[data-testid="stNumberInputContainer"] button:hover {
  background: rgba(255, 47, 179, 0.12) !important;
  color: var(--vl-lavender) !important;
}
[data-testid="stNumberInputContainer"] button svg { fill: var(--vl-muted) !important; }
[data-testid="stNumberInput"] [data-testid="stWidgetLabel"] { align-items: center; }
[data-testid="stNumberInput"] [data-testid="stTooltipIcon"] button {
  background: transparent !important;
  border: none !important;
  color: var(--vl-faint) !important;
  padding: 0 !important;
}
[data-testid="stNumberInput"] [data-testid="stTooltipIcon"] button:hover {
  color: var(--vl-lavender) !important;
}

/* Buttons */
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"],
button[kind="primary"],
button[kind="primaryFormSubmit"] {
  background: linear-gradient(180deg, #FF7AC8 0%, #FF2FB3 100%) !important;
  color: #0B0B12 !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important;
  font-family: var(--vl-font-body) !important;
  font-weight: 600 !important;
  font-size: 0.86rem !important;
  letter-spacing: 0.005em;
  border-radius: 12px !important;
  padding: 0.62rem 1.15rem !important;
  box-shadow: 0 10px 24px -14px rgba(177, 75, 244, 0.7) !important;
  transition: filter 0.15s ease, box-shadow 0.15s ease !important;
}
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover,
button[kind="primary"]:hover,
button[kind="primaryFormSubmit"]:hover {
  filter: brightness(1.06);
  box-shadow: 0 12px 28px -12px rgba(177, 75, 244, 0.8) !important;
}
[data-testid="stBaseButton-secondary"],
[data-testid="stBaseButton-secondaryFormSubmit"],
button[kind="secondary"],
button[kind="secondaryFormSubmit"] {
  background: rgba(255, 255, 255, 0.03) !important;
  color: var(--vl-text) !important;
  border: 1px solid rgba(255, 255, 255, 0.1) !important;
  font-family: var(--vl-font-body) !important;
  font-weight: 500 !important;
  font-size: 0.8rem !important;
  border-radius: 12px !important;
  padding: 0.55rem 0.9rem !important;
  box-shadow: none !important;
  transition: border-color 0.15s ease, background 0.15s ease, color 0.15s ease !important;
}
[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stBaseButton-secondaryFormSubmit"]:hover,
button[kind="secondary"]:hover,
button[kind="secondaryFormSubmit"]:hover {
  border-color: rgba(122, 162, 255, 0.4) !important;
  background: rgba(255, 47, 179, 0.1) !important;
  color: #FFFFFF !important;
}
[data-testid="stBaseButton-secondary"]:focus-visible,
[data-testid="stBaseButton-primary"]:focus-visible,
[data-testid="stBaseButton-primaryFormSubmit"]:focus-visible {
  outline: 2px solid rgba(122, 162, 255, 0.7) !important;
  outline-offset: 2px;
}

/* Bordered containers become chart / form cards.
   Streamlit 1.69 renders st.container(border=True) as a bordered stVerticalBlock
   (no wrapper element). We tag the card containers by the .vl-card-head they
   contain as a direct child element, and keep the legacy wrapper selector. */
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .vl-card-head) {
  background: var(--vl-surface) !important;
  border: 1px solid var(--vl-border) !important;
  border-radius: var(--vl-radius) !important;
  padding: 1.15rem 1.25rem 1.0rem 1.25rem !important;
  box-shadow: none !important;
}
[data-testid="stVerticalBlockBorderWrapper"] > div,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .vl-card-head) > [data-testid="stElementContainer"],
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .vl-card-head) > [data-testid="stLayoutWrapper"] {
  gap: 0.3rem !important;
}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlock"] {
  gap: 0.3rem !important;
}

/* Expander: quiet surface instead of the default strong outline */
[data-testid="stExpander"] details {
  background: rgba(255, 255, 255, 0.02) !important;
  border: 1px solid var(--vl-border) !important;
  border-radius: 16px !important;
}
[data-testid="stExpander"] details > summary {
  padding: 0.8rem 1rem !important;
  border-radius: 16px;
  transition: background 0.15s ease;
}
[data-testid="stExpander"] details > summary:hover {
  background: rgba(255, 47, 179, 0.06);
}
[data-testid="stExpander"] details > summary p {
  font-family: var(--vl-font-body) !important;
  font-size: 0.82rem !important;
  font-weight: 500;
  color: var(--vl-text-2) !important;
}
[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
  padding: 0.25rem 1rem 0.9rem 1rem !important;
}
[data-testid="stPlotlyChart"] { width: 100%; }
[data-testid="stPlotlyChart"] > div { border-radius: 12px; overflow: hidden; }

.vl-card-head { padding: 0.1rem 0.05rem 0.3rem 0.05rem; }
.vl-card-title-row {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.35rem 0.8rem;
}
.vl-card-title {
  margin: 0;
  font-family: var(--vl-font-head);
  font-size: 0.98rem;
  font-weight: 600;
  letter-spacing: -0.014em;
  color: #EEF2FF;
}
.vl-card-kicker {
  font-size: 0.61rem;
  font-weight: 600;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--vl-faint);
  margin-bottom: 0.34rem;
}
.vl-card-sub {
  margin: 0.3rem 0 0 0;
  font-size: 0.78rem;
  line-height: 1.55;
  color: var(--vl-muted);
}
.vl-card-aside {
  font-size: 0.69rem;
  color: var(--vl-faint);
  white-space: nowrap;
}
.vl-card-foot {
  padding: 0.25rem 0.05rem 0.05rem 0.05rem;
  font-size: 0.71rem;
  line-height: 1.55;
  color: var(--vl-faint);
}
.vl-card-foot strong { color: var(--vl-text-2); font-weight: 600; }

/* Forms */
[data-testid="stForm"] {
  border: none !important;
  padding: 0 !important;
  background: transparent !important;
}
[data-testid="stForm"] [data-testid="stVerticalBlock"] { gap: 0.85rem !important; }
.vl-form-section {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  margin: 0.55rem 0 0.05rem 0;
  font-size: 0.63rem;
  font-weight: 600;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--vl-lavender);
}
.vl-form-section::after {
  content: "";
  flex: 1;
  height: 1px;
  background: rgba(255, 255, 255, 0.06);
}

/* Alerts */
[data-testid="stAlert"] {
  border-radius: 14px !important;
  border: 1px solid rgba(248, 113, 113, 0.28) !important;
  background: rgba(248, 113, 113, 0.075) !important;
  color: #FECACA !important;
  font-family: var(--vl-font-body);
}
[data-testid="stAlert"] p { color: #FECACA !important; font-size: 0.84rem !important; line-height: 1.6 !important; }

/* File / code areas */
.vl-file-list { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.65rem; }
.vl-file {
  font-family: var(--vl-mono);
  font-size: 0.69rem;
  color: var(--vl-muted);
  background: rgba(255, 255, 255, 0.03);
  border: 1px solid rgba(255, 255, 255, 0.06);
  padding: 0.24rem 0.48rem;
  border-radius: 7px;
}
.vl-command {
  display: block;
  margin-top: 0.55rem;
  padding: 0.7rem 0.85rem;
  border-radius: 12px;
  background: #050816;
  border: 1px solid rgba(255, 255, 255, 0.08);
  font-family: var(--vl-mono);
  font-size: 0.78rem;
  color: var(--vl-lavender);
  overflow-x: auto;
  white-space: nowrap;
}
.vl-setup {
  max-width: 900px;
  margin: 1.6rem auto 0 auto;
}

/* ------------------------------------------------------------------ */
/* Responsive                                                          */
/* ------------------------------------------------------------------ */
@media (max-width: 1180px) {
  .vl-feature-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .vl-kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .vl-stepper { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .vl-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 900px) {
  [data-testid="stHeader"] { height: 3.4rem !important; }
  [data-testid="stMainBlockContainer"], .block-container {
    padding: 3.55rem 1.1rem 3.5rem 1.1rem !important;
  }
  .vl-kpi-grid, .vl-kpi-grid.is-4, .vl-kpi-grid.is-3 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .vl-tile-grid.is-three { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .vl-insight-list.is-two-col { grid-template-columns: 1fr; }
  .vl-grid-2, .vl-grid-3, .vl-grid-4,
  .vl-grid-2.is-wide-left, .vl-grid-2.is-wide-right { grid-template-columns: 1fr; }
  .vl-stepper { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .vl-title { font-size: 1.75rem; }
  .vl-hero-title { font-size: 1.65rem; }
}
@media (max-width: 700px) {
  .vl-feature-grid { grid-template-columns: 1fr; }
  .vl-landing-hero { padding: 1.5rem 1.15rem 1.35rem 1.15rem; }
  .vl-topbar-crumb { display: none; }
  .vl-topbar-sep { display: none; }
}
@media (max-width: 560px) {
  .vl-kpi-grid, .vl-kpi-grid.is-4, .vl-kpi-grid.is-3 { grid-template-columns: 1fr; }
  .vl-tile-grid, .vl-tile-grid.is-three { grid-template-columns: 1fr; }
  .vl-stepper { grid-template-columns: 1fr; }
  .vl-tile-grid { grid-template-columns: 1fr; }
  .vl-hero { padding: 1.15rem 1.05rem 1.05rem 1.05rem; }
  .vl-panel { padding: 1.05rem 0.95rem; }
  .vl-title { font-size: 1.55rem; }
  .vl-chip { font-size: 0.68rem; white-space: normal; }
}
"""


@lru_cache(maxsize=1)
def build_css() -> str:
    faces = _font_faces()
    return (faces + "\n" + _BASE_CSS) if faces else _BASE_CSS


def inject_theme_css() -> None:
    """Inject the embedded fonts and the full VisitorLens stylesheet."""

    st.html(f"<style>{build_css()}</style>")


# ---------------------------------------------------------------------------
# Plotly theming helpers
# ---------------------------------------------------------------------------
def style_figure(
    fig: Any,
    *,
    height: int = 360,
    showlegend: bool = False,
    margin: dict[str, int] | None = None,
    x_grid: bool = True,
    y_grid: bool = False,
) -> Any:
    """Apply the VisitorLens Plotly look to a figure in place."""

    fig.update_layout(
        height=height,
        margin=margin or {"l": 6, "r": 14, "t": 14, "b": 8},
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font={"family": BODY_FONT_STACK, "size": 12, "color": MUTED},
        hoverlabel={
            "bgcolor": "#111736",
            "bordercolor": "rgba(122, 162, 255, 0.38)",
            "font": {"family": BODY_FONT_STACK, "size": 12, "color": TEXT},
        },
        showlegend=showlegend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "bgcolor": "rgba(0, 0, 0, 0)",
            "font": {"family": BODY_FONT_STACK, "size": 11, "color": TEXT_SECONDARY},
            "itemsizing": "constant",
        },
        dragmode=False,
        barmode="group",
        bargap=0.34,
        bargroupgap=0.08,
    )
    fig.update_xaxes(
        showgrid=x_grid,
        gridcolor=GRID,
        gridwidth=1,
        zeroline=False,
        showline=False,
        ticks="",
        tickfont={"family": BODY_FONT_STACK, "color": MUTED, "size": 11},
        title_font={"family": BODY_FONT_STACK, "color": FAINT, "size": 11},
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=y_grid,
        gridcolor=GRID,
        gridwidth=1,
        zeroline=False,
        showline=False,
        ticks="",
        tickfont={"family": BODY_FONT_STACK, "color": TEXT_SECONDARY, "size": 11},
        title_font={"family": BODY_FONT_STACK, "color": FAINT, "size": 11},
        automargin=True,
    )
    return fig
