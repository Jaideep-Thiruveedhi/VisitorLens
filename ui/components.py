"""Reusable presentation components for the VisitorLens Streamlit views.

Every component returns small, semantic HTML blocks styled by
:mod:`ui.theme`. Keeping the markup here means pages read as composition and
the visual language stays consistent across the five sections.
"""

from __future__ import annotations

from contextlib import contextmanager
from html import escape
from typing import Any, Iterator, Sequence

import streamlit as st

from .formatting import fmt_int, fmt_pct
from .theme import PLOTLY_CONFIG, SEGMENT_COLORS, rgba, segment_color

DEFAULT_ACCENT = "#A78BFA"


def esc(value: Any) -> str:
    """Escape a value for safe insertion into HTML text or attributes."""

    return escape("" if value is None else str(value), quote=True)


def write(markup: str) -> None:
    st.html(markup)


# ---------------------------------------------------------------------------
# Headings & chips
# ---------------------------------------------------------------------------
def page_header(
    kicker: str,
    title: str,
    subtitle: str,
    chips: Sequence[dict[str, str]] = (),
) -> None:
    chip_parts = []
    for chip in chips:
        tone = str(chip.get("tone", "")).strip()
        cls = "vl-chip" + (f" {tone}" if tone else "")
        chip_parts.append(f'<span class="{cls}">{chip["html"]}</span>')
    chips_html = "".join(chip_parts)
    row = f'<div class="vl-chip-row">{chips_html}</div>' if chips_html else ""
    write(
        '<header class="vl-page-head">'
        '<div class="vl-topbar">'
        '<span class="vl-topbar-brand">VisitorLens</span>'
        '<span class="vl-topbar-sep">/</span>'
        f'<span class="vl-topbar-crumb">{esc(kicker)}</span>'
        '<span class="vl-demo-badge">Public Demo</span>'
        "</div>"
        f'<h1 class="vl-title">{title}</h1>'
        f'<p class="vl-subtitle">{subtitle}</p>'
        f"{row}"
        "</header>"
    )


def section(kicker: str, title: str, subtitle: str | None = None) -> None:
    sub = f'<p class="vl-section-sub">{subtitle}</p>' if subtitle else ""
    write(
        '<div class="vl-section-head">'
        f'<div class="vl-section-kicker">{kicker}</div>'
        f'<h2 class="vl-section-title">{title}</h2>'
        f"{sub}"
        "</div>"
    )


def panel(
    eyebrow: str | None,
    title: str | None,
    body_html: str,
    *,
    sub: str | None = None,
    accent: bool = False,
    tight: bool = False,
) -> str:
    """Return the markup for a flat information panel."""

    classes = ["vl-panel"]
    if accent:
        classes.append("is-accent")
    if tight:
        classes.append("is-tight")
    head = ""
    if eyebrow:
        head += f'<div class="vl-panel-eyebrow">{eyebrow}</div>'
    if title:
        head += f'<h3 class="vl-panel-title">{title}</h3>'
    if sub:
        head += f'<p class="vl-panel-sub">{sub}</p>'
    return f'<div class="{" ".join(classes)}">{head}{body_html}</div>'


def callout(label: str, text_html: str, *, tone: str = "", icon: str = "i") -> str:
    classes = "vl-callout" + (f" {tone}" if tone else "")
    return (
        f'<div class="{classes}">'
        f'<div class="vl-callout-icon">{icon}</div>'
        '<div class="vl-callout-body">'
        f'<div class="vl-callout-label">{label}</div>'
        f'<div class="vl-callout-text">{text_html}</div>'
        "</div>"
        "</div>"
    )


def insight_list(items: Sequence[str], *, two_col: bool = False) -> str:
    cls = "vl-insight-list is-two-col" if two_col else "vl-insight-list"
    rows = "".join(
        '<div class="vl-insight">'
        '<span class="vl-insight-mark"></span>'
        f'<div class="vl-insight-text">{item}</div>'
        "</div>"
        for item in items
    )
    return f'<div class="{cls}">{rows}</div>'


def insight_panel(
    kicker: str,
    title: str,
    items: Sequence[str],
    *,
    foot: str | None = None,
    accent: bool = False,
) -> str:
    foot_html = f'<div class="vl-card-foot" style="margin-top:0.55rem">{foot}</div>' if foot else ""
    return panel(kicker, title, insight_list(items) + foot_html, accent=accent)


# ---------------------------------------------------------------------------
# Cards of KPI / tiles
# ---------------------------------------------------------------------------
def kpi_grid(cards: Sequence[dict[str, Any]], *, columns: int = 6) -> None:
    cls = {3: " is-3", 4: " is-4"}.get(columns, "")
    cards_html = []
    for card in cards:
        accent = card.get("accent", DEFAULT_ACCENT)
        value_cls = " is-text" if card.get("is_text") else ""
        cards_html.append(
            f'<div class="vl-kpi" style="--kpi-accent:{accent}">'
            '<div class="vl-kpi-top">'
            f'<div class="vl-kpi-label">{card["label"]}</div>'
            '<span class="vl-kpi-dot"></span>'
            "</div>"
            f'<div class="vl-kpi-value{value_cls}">{card["value"]}</div>'
            f'<div class="vl-kpi-detail">{card.get("detail", "")}</div>'
            "</div>"
        )
    write(f'<div class="vl-kpi-grid{cls}">{"".join(cards_html)}</div>')


def tile_grid(tiles: Sequence[dict[str, Any]], *, columns: int = 3) -> str:
    cls = "vl-tile-grid is-three" if columns == 3 else "vl-tile-grid"
    cells = "".join(
        '<div class="vl-tile">'
        f'<div class="vl-tile-label">{tile["label"]}</div>'
        f'<div class="vl-tile-value">{tile["value"]}</div>'
        f'<div class="vl-tile-sub">{tile.get("sub", "")}</div>'
        "</div>"
        for tile in tiles
    )
    return f'<div class="{cls}">{cells}</div>'


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def html_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    aligns: Sequence[str] | None = None,
    row_classes: Sequence[str] | None = None,
    compact: bool = False,
    plain: bool = False,
    note: str | None = None,
) -> str:
    """Build an HTML table. Cells are trusted HTML fragments."""

    aligns = list(aligns) if aligns is not None else ["l"] * len(headers)
    head_cells = "".join(
        f'<th scope="col" class="{"num" if align == "r" else ""}">{header}</th>'
        for header, align in zip(headers, aligns)
    )
    body_rows = []
    for index, row in enumerate(rows):
        classes = row_classes[index] if row_classes is not None else ""
        cells = "".join(
            f'<td class="{"num" if align == "r" else ""}">{cell}</td>'
            for cell, align in zip(row, aligns)
        )
        cls_attr = f' class="{classes}"' if classes else ""
        body_rows.append(f"<tr{cls_attr}>{cells}</tr>")
    table_cls = "vl-table is-compact" if compact else "vl-table"
    wrap_cls = "vl-table-wrap is-plain" if plain else "vl-table-wrap"
    note_html = f'<div class="vl-table-note">{note}</div>' if note else ""
    return (
        f'<div class="{wrap_cls}">'
        f'<table class="{table_cls}">'
        f"<thead><tr>{head_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
        "</div>"
        f"{note_html}"
    )


def segment_badge(label: str, color: str, sid: int | str | None = None) -> str:
    sid_html = f'<span class="vl-seg-id">{esc(sid)}</span>' if sid is not None else ""
    return (
        f'<span class="vl-seg" style="--seg-color:{esc(color)}">'
        f'<span class="vl-seg-dot"></span>{sid_html}<span>{esc(label)}</span>'
        "</span>"
    )


def segment_chip(segment: Any) -> str:
    return segment_badge(segment.label, segment_color(segment.segment_id), segment.segment_id)


def swatch_legend(items: Sequence[dict[str, Any]]) -> str:
    """Inline legend: each item is ``{"label", "color"}`` and optionally ``"wide": True``.

    A wide swatch is used for multi-colour or gradient keys (for example a
    segment-coloured bar); its ``color`` may be any CSS background value.
    """

    parts = []
    for item in items:
        style = f"--sw:{esc(item['color'])}"
        if item.get("wide"):
            style += ";width:22px;flex:0 0 22px"
        parts.append(
            f'<span class="vl-legend-item"><i style="{style}"></i>{item["label"]}</span>'
        )
    return f'<div class="vl-legend-row">{"".join(parts)}</div>'


# ---------------------------------------------------------------------------
# Hero blocks
# ---------------------------------------------------------------------------
def hero(
    kicker: str,
    title: str,
    description: str,
    *,
    color: str,
    tags: Sequence[str] = (),
    metrics: Sequence[dict[str, str]] = (),
    foot_left: str = "",
    foot_right: str = "",
) -> str:
    tag_html = "".join(f'<span class="vl-tag">{tag}</span>' for tag in tags)
    metrics_html = "".join(
        '<div class="vl-hero-metric">'
        f'<div class="vl-hero-metric-label">{metric["label"]}</div>'
        f'<div class="vl-hero-metric-value">{metric["value"]}</div>'
        f'<div class="vl-hero-metric-note">{metric.get("note", "")}</div>'
        "</div>"
        for metric in metrics
    )
    foot_parts = []
    if foot_left:
        foot_parts.append(f"<span>{foot_left}</span>")
    if foot_right:
        foot_parts.append(f"<span>{foot_right}</span>")
    foot = f'<div class="vl-hero-foot">{"".join(foot_parts)}</div>' if foot_parts else ""
    return (
        f'<section class="vl-hero" style="--seg-color:{esc(color)}">'
        '<div class="vl-hero-top">'
        f'<div class="vl-hero-id">{kicker}</div>'
        "</div>"
        f'<h2 class="vl-hero-title">{title}</h2>'
        f'<p class="vl-hero-desc">{description}</p>'
        f'<div class="vl-tag-row">{tag_html}</div>'
        f'<div class="vl-hero-metrics">{metrics_html}</div>'
        f"{foot}"
        "</section>"
    )


# ---------------------------------------------------------------------------
# Mix bars
# ---------------------------------------------------------------------------
def mix_bars(
    rows: Sequence[dict[str, Any]],
    facts: Sequence[tuple[str, str]] = (),
    *,
    two_col: bool = False,
) -> str:
    """Stacked share bar with an accessible legend and optional fact rows.

    Each row needs ``label``, ``share`` (fraction), ``color`` and optionally
    ``sessions`` and ``note``.
    """

    bar_segments = "".join(
        f'<span class="vl-mix-seg" style="width:{max(0.0, float(row["share"])) * 100:.2f}%;'
        f'background:{esc(row["color"])}"></span>'
        for row in rows
        if float(row.get("share", 0.0)) > 0
    )
    legend_rows = []
    for row in rows:
        sessions = (
            f'<span>{fmt_int(row["sessions"])} sessions</span>'
            if row.get("sessions") is not None
            else ""
        )
        legend_rows.append(
            '<div class="vl-mix-row">'
            '<span class="vl-mix-key">'
            f'<span class="vl-mix-dot" style="background:{esc(row["color"])}"></span>'
            f'{row["label"]}</span>'
            f'<span class="vl-mix-value">{fmt_pct(row["share"])}{sessions}</span>'
            "</div>"
        )
    facts_html = ""
    if facts:
        fact_rows = "".join(
            f'<div class="vl-fact"><span>{key}</span><strong>{value}</strong></div>'
            for key, value in facts
        )
        facts_html = f'<div class="vl-facts">{fact_rows}</div>'
    legend_cls = "vl-mix-legend is-two-col" if two_col else "vl-mix-legend"
    return (
        f'<div class="vl-mix-bar" role="img" aria-label="Share mix">{bar_segments}</div>'
        f'<div class="{legend_cls}">{"".join(legend_rows)}</div>'
        f"{facts_html}"
    )


def kv_list(rows: Sequence[tuple[str, str]], *, mono_last: bool = False) -> str:
    cells = []
    for index, (key, value) in enumerate(rows):
        cls = "vl-kv-val is-mono" if mono_last and index == len(rows) - 1 else "vl-kv-val"
        cells.append(f'<div class="vl-kv-row"><span class="vl-kv-key">{key}</span><span class="{cls}">{value}</span></div>')
    return f'<div class="vl-kv">{"".join(cells)}</div>'


# ---------------------------------------------------------------------------
# Streamlit chart / content cards
# ---------------------------------------------------------------------------
@contextmanager
def card(
    headline: str = "",
    *,
    kicker: str | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    aside: str | None = None,
    foot: str | None = None,
) -> Iterator[None]:
    """A bordered premium card containing arbitrary Streamlit elements.

    The first positional argument is a shorthand headline: it becomes the card
    title when no explicit ``title`` keyword is given, otherwise it is used as
    the eyebrow when no explicit ``kicker`` is supplied.
    """

    if title is None:
        title = headline
        eyebrow = kicker
    else:
        eyebrow = kicker or headline

    with st.container(border=True):
        head = '<div class="vl-card-head">'
        if eyebrow:
            head += f'<div class="vl-card-kicker">{eyebrow}</div>'
        head += '<div class="vl-card-title-row">'
        head += f'<h3 class="vl-card-title">{title}</h3>'
        if aside:
            head += f'<span class="vl-card-aside">{aside}</span>'
        head += "</div>"
        if subtitle:
            head += f'<p class="vl-card-sub">{subtitle}</p>'
        head += "</div>"
        st.html(head)
        yield
        if foot:
            st.html(f'<div class="vl-card-foot">{foot}</div>')


def plot(fig: Any, *, key: str) -> None:
    """Render a themed Plotly figure without Streamlit's default chrome."""

    st.plotly_chart(
        fig,
        theme=None,
        config=PLOTLY_CONFIG,
        width="stretch",
        key=key,
    )


def detail_columns() -> tuple[Any, Any]:
    return st.columns(2, gap="medium")


def under_chart_note(markup: str) -> None:
    st.html(f'<div class="vl-card-foot">{markup}</div>')


def segment_legend_items(segments: Sequence[Any]) -> list[dict[str, str]]:
    return [
        {"label": f'{segment.segment_id} · {segment.label}', "color": segment_color(segment.segment_id)}
        for segment in segments
    ]


__all__ = [
    "DEFAULT_ACCENT",
    "SEGMENT_COLORS",
    "callout",
    "card",
    "detail_columns",
    "esc",
    "hero",
    "html_table",
    "insight_list",
    "insight_panel",
    "kpi_grid",
    "kv_list",
    "mix_bars",
    "page_header",
    "panel",
    "plot",
    "rgba",
    "section",
    "segment_badge",
    "segment_chip",
    "segment_color",
    "segment_legend_items",
    "swatch_legend",
    "tile_grid",
    "under_chart_note",
    "write",
]
