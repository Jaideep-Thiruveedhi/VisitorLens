"""Plotly chart builders for the VisitorLens views.

Every figure is constructed only from validated artifact data (profiles,
diagnostics, mapping, or one nearest-centroid assignment). Charts follow the
central VisitorLens Plotly theme and carry explicit, unit-aware hover text.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import plotly.graph_objects as go

from .formatting import (
    METRIC_META,
    chart_scale_value,
    fmt_duration,
    fmt_int,
    fmt_metric,
    fmt_number,
    fmt_pct,
    fmt_ratio,
    metric_axis_title,
)
from .theme import (
    ACCENT,
    AMBER,
    BODY_FONT_STACK,
    CATEGORY_COLORS,
    FAINT,
    GRID,
    LAVENDER,
    MEAN_COLOR,
    MEDIAN_COLOR,
    MINT,
    MUTED,
    ROSE,
    SEGMENT_COLORS,
    TEXT,
    TEXT_SECONDARY,
    rgba,
    segment_color,
    style_figure,
)

if TYPE_CHECKING:  # pragma: no cover
    from src.segmentation import SegmentAssignment

    from .data import AppData, SegmentView

SURFACE_LINE = "#0B1026"
MUTED_BAR = "#3A4270"
DONUT_LEGEND_LIMIT = 7


def _segment_label(segment: "SegmentView") -> str:
    return f"{segment.segment_id} · {segment.label}"


def _kind_format(feature: str) -> tuple[str, str, float]:
    """Return (d3 format, hover suffix, scale factor) for chart-axis values.

    Values are already converted to chart units by ``chart_scale_value``; the
    returned scale factor of 1.0 simply documents that conversion happened.
    """

    kind = METRIC_META[feature]["kind"]
    if kind == "rate":
        return ".1f", "%", 1.0
    if kind == "duration":
        return ".1f", " min", 1.0
    if kind == "count":
        return ",.0f", " pages", 1.0
    if kind == "value":
        return ".2f", "", 1.0
    return ".2f", "", 1.0


def _apply_category_axis(fig: go.Figure, labels: list[str]) -> None:
    """Pin the y-axis category order so ascending lists render bottom-to-top."""

    fig.update_yaxes(categoryorder="array", categoryarray=labels, showgrid=False)


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
def segment_distribution_donut(data: "AppData") -> go.Figure:
    segments = list(data.segments)
    labels = [segment.label for segment in segments]
    values = [segment.sessions for segment in segments]
    colors = [segment_color(segment.segment_id) for segment in segments]
    customdata = [
        [segment.share * 100.0, segment.purchase_rate * 100.0, segment.buyers]
        for segment in segments
    ]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.67,
            sort=False,
            direction="clockwise",
            rotation=8,
            marker={"colors": colors, "line": {"color": SURFACE_LINE, "width": 3}},
            textinfo="none",
            customdata=customdata,
            hovertemplate=(
                "<b>%{label}</b><br>"
                "Sessions: %{value:,} (%{customdata[0]:.1f}%)<br>"
                "Observed purchase rate: %{customdata[1]:.1f}%<br>"
                "Buyers: %{customdata[2]:,}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.update_layout(
        height=292,
        margin={"l": 6, "r": 6, "t": 4, "b": 4},
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        hoverlabel={
            "bgcolor": "#111736",
            "bordercolor": "rgba(122, 162, 255, 0.38)",
            "font": {"family": BODY_FONT_STACK, "size": 12, "color": TEXT},
        },
        annotations=[
            {
                "text": f"{fmt_int(data.summary['sessions'])}",
                "x": 0.5,
                "y": 0.53,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"family": "'Sora', 'Inter', sans-serif", "size": 30, "color": "#FFFFFF"},
            },
            {
                "text": "TRAINING SESSIONS",
                "x": 0.5,
                "y": 0.415,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"family": BODY_FONT_STACK, "size": 9.5, "color": MUTED},
            },
        ],
    )
    return fig


def purchase_rate_bars(data: "AppData") -> go.Figure:
    segments = list(data.segments)  # ascending -> segment 6 at the top
    labels = [_segment_label(segment) for segment in segments]
    rates = [segment.purchase_rate * 100.0 for segment in segments]
    overall = float(data.summary["purchase_rate"]) * 100.0
    colors = [segment_color(segment.segment_id) for segment in segments]
    text = [fmt_pct(segment.purchase_rate) for segment in segments]
    customdata = [
        [segment.buyers, segment.sessions, segment.lift, segment.share * 100.0]
        for segment in segments
    ]

    fig = go.Figure(
        go.Bar(
            x=rates,
            y=labels,
            orientation="h",
            width=0.62,
            marker={"color": colors, "line": {"width": 0}},
            text=text,
            textposition="outside",
            cliponaxis=False,
            textfont={"family": BODY_FONT_STACK, "size": 11, "color": TEXT},
            customdata=customdata,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Observed purchase rate: %{x:.2f}%<br>"
                "Buyers: %{customdata[0]:,} of %{customdata[1]:,} sessions<br>"
                "Lift vs overall: %{customdata[2]:.2f}×<br>"
                "Share of sessions: %{customdata[3]:.1f}%<extra></extra>"
            ),
        )
    )
    upper = max(rates) * 1.24 if rates else 1.0
    style_figure(fig, height=330, margin={"l": 6, "r": 14, "t": 26, "b": 8})
    fig.update_layout(bargap=0.3, barcornerradius=5)
    fig.update_xaxes(
        range=[0, upper],
        ticksuffix="%",
        tickvals=[0, 15, 30, 45, 60],
        title_text="Observed purchase rate · share of training sessions (%)",
    )
    _apply_category_axis(fig, labels)
    fig.add_vline(
        x=overall,
        line={"color": "rgba(238, 242, 255, 0.55)", "width": 1.2, "dash": "dot"},
    )
    fig.add_annotation(
        x=overall,
        y=1.0,
        yref="paper",
        yanchor="bottom",
        xanchor="left",
        showarrow=False,
        text=f" Overall {fmt_pct(data.summary['purchase_rate'])}",
        font={"family": BODY_FONT_STACK, "size": 10.5, "color": TEXT_SECONDARY},
    )
    return fig


def segment_metric_bars(
    data: "AppData", feature: str, statistic: str = "mean", *, height: int = 330
) -> go.Figure:
    """Compare one metric across all segments (chart units, ordered 0..6)."""

    if statistic not in ("mean", "median"):
        raise ValueError("statistic must be 'mean' or 'median'.")
    segments = list(data.segments)
    labels = [_segment_label(segment) for segment in segments]
    values = [chart_scale_value(feature, segment.numeric[feature][statistic]) for segment in segments]
    overall_value = chart_scale_value(feature, data.overall["numeric"][feature][statistic])
    colors = [segment_color(segment.segment_id) for segment in segments]
    text = [fmt_metric(feature, segment.numeric[feature][statistic]) for segment in segments]
    customdata = [
        [
            fmt_metric(feature, segment.numeric[feature][statistic]),
            fmt_metric(feature, data.overall["numeric"][feature][statistic]),
            segment.numeric[feature][statistic],
            data.overall["numeric"][feature][statistic],
            segment.share * 100.0,
        ]
        for segment in segments
    ]
    stat_label = "Mean" if statistic == "mean" else "Median"
    kind = METRIC_META[feature]["kind"]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            width=0.62,
            marker={"color": colors, "line": {"width": 0}},
            text=text,
            textposition="outside",
            cliponaxis=False,
            textfont={"family": BODY_FONT_STACK, "size": 11, "color": TEXT},
            customdata=customdata,
            hovertemplate=(
                "<b>%{y}</b><br>"
                f"{stat_label} {METRIC_META[feature]['short']}: %{{customdata[0]}}<br>"
                f"Overall {stat_label.lower()}: %{{customdata[1]}}<br>"
                "Ratio to overall: %{x:.2f}<extra></extra>"
            ),
        )
    )
    upper = max(values) if values else 1.0
    span = upper if upper > 0 else 1.0
    style_figure(fig, height=height, margin={"l": 6, "r": 18, "t": 26, "b": 8})
    fig.update_layout(bargap=0.3, barcornerradius=5)
    fig.update_xaxes(
        range=[0, span * 1.26],
        ticksuffix="%" if kind == "rate" else "",
        title_text=f"{metric_axis_title(feature)} · {statistic}",
    )
    _apply_category_axis(fig, labels)
    fig.add_vline(
        x=overall_value,
        line={"color": "rgba(238, 242, 255, 0.55)", "width": 1.2, "dash": "dot"},
    )
    overall_text = fmt_metric(feature, data.overall["numeric"][feature][statistic])
    fig.add_annotation(
        x=overall_value,
        y=1.0,
        yref="paper",
        yanchor="bottom",
        xanchor="left",
        showarrow=False,
        text=f" Overall {stat_label.lower()} {overall_text}",
        font={"family": BODY_FONT_STACK, "size": 10.5, "color": TEXT_SECONDARY},
    )
    return fig


def share_vs_buyer_dumbbell(data: "AppData") -> go.Figure:
    segments = list(data.segments)
    labels = [_segment_label(segment) for segment in segments]
    total_buyers = int(data.summary["buyers"])
    session_share = [segment.share * 100.0 for segment in segments]
    buyer_share = [segment.buyers / total_buyers * 100.0 for segment in segments]

    line_x: list[float | None] = []
    line_y: list[str] = []
    for label, left, right in zip(labels, session_share, buyer_share):
        line_x.extend([min(left, right), max(left, right), None])
        line_y.extend([label, label, label])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=line_x,
            y=line_y,
            mode="lines",
            line={"color": "rgba(255, 255, 255, 0.13)", "width": 2},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=session_share,
            y=labels,
            mode="markers",
            name="Share of sessions",
            marker={
                "size": 9,
                "color": MUTED,
                "line": {"color": SURFACE_LINE, "width": 2},
            },
            customdata=[
                [segment.label, segment.sessions, segment.buyers, segment.lift]
                for segment in segments
            ],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Share of sessions: %{x:.1f}% (%{customdata[1]:,})<br>"
                "Share of buyer sessions: %{customdata[2]:,} buyers<extra></extra>"
            ),
            showlegend=True,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=buyer_share,
            y=labels,
            mode="markers",
            name="Share of buyer sessions",
            marker={
                "size": 13,
                "color": [segment_color(segment.segment_id) for segment in segments],
                "line": {"color": SURFACE_LINE, "width": 2},
            },
            customdata=[
                [segment.label, segment.buyers, total_buyers, segment.lift]
                for segment in segments
            ],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Share of buyer sessions: %{x:.1f}% (%{customdata[1]:,} of %{customdata[2]:,} buyers)<br>"
                "Observed purchase rate lift: %{customdata[3]:.2f}×<extra></extra>"
            ),
            showlegend=True,
        )
    )
    upper = max(max(session_share), max(buyer_share)) * 1.14 if segments else 1.0
    style_figure(
        fig,
        height=360,
        showlegend=True,
        margin={"l": 6, "r": 20, "t": 34, "b": 8},
        x_grid=True,
    )
    fig.update_layout(legend={"orientation": "h", "y": 1.06, "x": 0, "yanchor": "bottom"})
    fig.update_xaxes(
        range=[0, upper],
        ticksuffix="%",
        title_text="Share of all sessions vs share of all buyer sessions (%)",
    )
    _apply_category_axis(fig, labels)
    return fig


# ---------------------------------------------------------------------------
# Behaviour analysis
# ---------------------------------------------------------------------------
def value_rate_scatter(data: "AppData") -> go.Figure:
    segments = list(data.segments)
    max_share = max(segment.share for segment in segments)
    page_values = [float(segment.numeric["PageValues"]["mean"]) for segment in segments]
    rates = [segment.purchase_rate * 100.0 for segment in segments]
    sizes = [14.0 + 14.0 * math.sqrt(segment.share / max_share) for segment in segments]

    fig = go.Figure(
        go.Scatter(
            x=page_values,
            y=rates,
            mode="markers+text",
            text=[str(segment.segment_id) for segment in segments],
            textposition="middle center",
            textfont={"family": BODY_FONT_STACK, "size": 10.5, "color": "#0B0B12"},
            marker={
                "size": sizes,
                "color": [segment_color(segment.segment_id) for segment in segments],
                "line": {"color": "rgba(255, 255, 255, 0.55)", "width": 1.2},
                "opacity": 0.95,
            },
            customdata=[
                [
                    segment.label,
                    segment.buyers,
                    segment.sessions,
                    segment.share * 100.0,
                    segment.segment_id,
                ]
                for segment in segments
            ],
            hovertemplate=(
                "<b>%{customdata[0]}</b> (segment %{customdata[4]})<br>"
                "Mean PageValues: %{x:.2f}<br>"
                "Observed purchase rate: %{y:.2f}%<br>"
                "Buyers: %{customdata[1]:,} of %{customdata[2]:,} sessions<br>"
                "Share of sessions: %{customdata[3]:.1f}%<extra></extra>"
            ),
            cliponaxis=False,
        )
    )
    style_figure(fig, height=392, margin={"l": 6, "r": 20, "t": 12, "b": 8})
    fig.update_xaxes(
        type="log",
        range=[math.log10(0.19), math.log10(75.0)],
        tickmode="array",
        tickvals=[0.25, 0.5, 1, 2, 5, 10, 20, 50],
        ticktext=["0.25", "0.5", "1", "2", "5", "10", "20", "50"],
        title_text="Mean PageValues · log scale",
    )
    fig.update_yaxes(
        range=[-4, 74],
        ticksuffix="%",
        tickvals=[0, 20, 40, 60],
        title_text="Observed purchase rate (%)",
    )
    return fig


def quantile_distribution(data: "AppData", feature: str, *, height: int = 360) -> go.Figure:
    """Segment-level distribution from saved q10/q25/median/q75/q90 + mean."""

    segments = list(data.segments)
    labels = [_segment_label(segment) for segment in segments]
    colors = [segment_color(segment.segment_id) for segment in segments]
    keys = ("q10", "q25", "median", "q75", "q90", "mean", "max")
    stats = [
        {key: chart_scale_value(feature, segment.numeric[feature][key]) for key in keys}
        for segment in segments
    ]
    customdata = [
        [row["q10"], row["q25"], row["median"], row["q75"], row["q90"], row["mean"], row["max"]]
        for row in stats
    ]
    fmt, suffix, _ = _kind_format(feature)
    hover = (
        "<b>%{y}</b><br>"
        f"q10–q90: %{{customdata[0]:{fmt}}}{suffix} – %{{customdata[4]:{fmt}}}{suffix}<br>"
        f"Middle 50% (q25–q75): %{{customdata[1]:{fmt}}}{suffix} – %{{customdata[3]:{fmt}}}{suffix}<br>"
        f"Median: %{{customdata[2]:{fmt}}}{suffix}<br>"
        f"Mean: %{{customdata[5]:{fmt}}}{suffix}<extra></extra>"
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[v for row in stats for v in (row["q10"], row["q90"], None)],
            y=[v for y_label in labels for v in (y_label, y_label, y_label)],
            mode="lines",
            line={"color": "rgba(255, 255, 255, 0.24)", "width": 2},
            hoverinfo="skip",
            showlegend=False,
            cliponaxis=False,
        )
    )
    fig.add_trace(
        go.Bar(
            x=[row["q75"] - row["q25"] for row in stats],
            base=[row["q25"] for row in stats],
            y=labels,
            orientation="h",
            width=0.34,
            marker={"color": colors, "line": {"width": 0}},
            customdata=customdata,
            hovertemplate=hover,
            showlegend=False,
            cliponaxis=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[row["median"] for row in stats],
            y=labels,
            mode="markers",
            marker={
                "size": 8,
                "color": MEDIAN_COLOR,
                "line": {"color": "#0B0B12", "width": 1.5},
            },
            customdata=customdata,
            hovertemplate=hover,
            showlegend=False,
            cliponaxis=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[row["mean"] for row in stats],
            y=labels,
            mode="markers",
            marker={
                "size": 10,
                "symbol": "diamond",
                "color": MEAN_COLOR,
                "line": {"color": "#0B0B12", "width": 1.2},
            },
            customdata=customdata,
            hovertemplate=hover,
            showlegend=False,
            cliponaxis=False,
        )
    )

    upper = max(max(row["q90"], row["mean"], row["median"]) for row in stats)
    span = upper if upper > 0 else 1.0
    style_figure(fig, height=height, margin={"l": 6, "r": 22, "t": 8, "b": 8})
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(
        range=[-0.04 * span, 1.06 * span],
        ticksuffix="%" if METRIC_META[feature]["kind"] == "rate" else "",
        title_text=metric_axis_title(feature),
    )
    _apply_category_axis(fig, labels)
    return fig


def mean_median_dumbbell(data: "AppData", feature: str, *, height: int = 360) -> go.Figure:
    segments = list(data.segments)
    labels = [_segment_label(segment) for segment in segments]
    medians = [chart_scale_value(feature, segment.numeric[feature]["median"]) for segment in segments]
    means = [chart_scale_value(feature, segment.numeric[feature]["mean"]) for segment in segments]

    line_x: list[float | None] = []
    line_y: list[str] = []
    for label, median, mean in zip(labels, medians, means):
        line_x.extend([min(median, mean), max(median, mean), None])
        line_y.extend([label, label, label])

    fmt, suffix, _ = _kind_format(feature)
    hover = (
        "<b>%{y}</b><br>"
        f"Median: %{{customdata[0]:{fmt}}}{suffix}<br>"
        f"Mean: %{{customdata[1]:{fmt}}}{suffix}<extra></extra>"
    )
    customdata = [[median, mean] for median, mean in zip(medians, means)]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=line_x,
            y=line_y,
            mode="lines",
            line={"color": "rgba(255, 255, 255, 0.16)", "width": 2},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=medians,
            y=labels,
            mode="markers",
            name="Median",
            marker={
                "size": 9,
                "color": MEDIAN_COLOR,
                "line": {"color": "#0B0B12", "width": 1.5},
            },
            customdata=customdata,
            hovertemplate=hover,
            showlegend=True,
            cliponaxis=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=means,
            y=labels,
            mode="markers",
            name="Mean",
            marker={
                "size": 10,
                "symbol": "diamond",
                "color": MEAN_COLOR,
                "line": {"color": "#0B0B12", "width": 1.2},
            },
            customdata=customdata,
            hovertemplate=hover,
            showlegend=True,
            cliponaxis=False,
        )
    )

    upper = max(max(medians), max(means))
    span = upper if upper > 0 else 1.0
    style_figure(
        fig,
        height=height,
        showlegend=True,
        margin={"l": 6, "r": 22, "t": 34, "b": 8},
    )
    fig.update_layout(legend={"orientation": "h", "y": 1.06, "x": 0, "yanchor": "bottom"})
    fig.update_xaxes(
        range=[-0.04 * span, 1.06 * span],
        ticksuffix="%" if METRIC_META[feature]["kind"] == "rate" else "",
        title_text=metric_axis_title(feature),
    )
    _apply_category_axis(fig, labels)
    return fig


def stacked_pages(data: "AppData", *, height: int = 340) -> go.Figure:
    segments = list(data.segments)
    labels = [_segment_label(segment) for segment in segments]
    series = [
        ("ProductRelated", "Product pages", LAVENDER),
        ("Administrative", "Administrative pages", MINT),
        ("Informational", "Informational pages", AMBER),
    ]
    totals = [sum(float(s.numeric[field]["mean"]) for field, _, _ in series) for s in segments]

    fig = go.Figure()
    for field, name, color in series:
        fig.add_trace(
            go.Bar(
                x=[float(segment.numeric[field]["mean"]) for segment in segments],
                y=labels,
                orientation="h",
                name=name,
                marker={"color": color, "line": {"width": 0}},
                customdata=totals,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    f"{name}: %{{x:.1f}} pages<br>"
                    "All three types: %{customdata:.1f} pages<extra></extra>"
                ),
            )
        )
    style_figure(
        fig,
        height=height,
        showlegend=True,
        margin={"l": 6, "r": 18, "t": 34, "b": 8},
        x_grid=True,
    )
    fig.update_layout(barmode="stack", bargap=0.42)
    fig.update_layout(legend={"orientation": "h", "y": 1.05, "x": 0, "yanchor": "bottom"})
    fig.update_xaxes(title_text="Mean pages per session", rangemode="tozero")
    _apply_category_axis(fig, labels)
    return fig


def stacked_time(data: "AppData", *, height: int = 340) -> go.Figure:
    segments = list(data.segments)
    labels = [_segment_label(segment) for segment in segments]
    series = [
        ("ProductRelated_Duration", "Product browsing", LAVENDER),
        ("Administrative_Duration", "Administrative", MINT),
        ("Informational_Duration", "Informational", AMBER),
    ]
    totals = [
        sum(float(s.numeric[field]["mean"]) / 60.0 for field, _, _ in series) for s in segments
    ]

    fig = go.Figure()
    for field, name, color in series:
        fig.add_trace(
            go.Bar(
                x=[float(segment.numeric[field]["mean"]) / 60.0 for segment in segments],
                y=labels,
                orientation="h",
                name=name,
                marker={"color": color, "line": {"width": 0}},
                customdata=totals,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    f"{name}: %{{x:.1f}} min<br>"
                    "All three types: %{customdata:.1f} min<extra></extra>"
                ),
            )
        )
    style_figure(
        fig,
        height=height,
        showlegend=True,
        margin={"l": 6, "r": 18, "t": 34, "b": 8},
        x_grid=True,
    )
    fig.update_layout(barmode="stack", bargap=0.42)
    fig.update_layout(legend={"orientation": "h", "y": 1.05, "x": 0, "yanchor": "bottom"})
    fig.update_xaxes(title_text="Mean minutes per session", rangemode="tozero")
    _apply_category_axis(fig, labels)
    return fig


def bounce_exit_scatter(data: "AppData") -> go.Figure:
    segments = list(data.segments)
    max_share = max(segment.share for segment in segments)
    exits = [float(segment.numeric["ExitRates"]["mean"]) * 100.0 for segment in segments]
    bounces = [float(segment.numeric["BounceRates"]["mean"]) * 100.0 for segment in segments]
    sizes = [11.0 + 13.0 * math.sqrt(segment.share / max_share) for segment in segments]
    colors = [segment_color(segment.segment_id) for segment in segments]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0.45, 21.0],
            y=[0.45, 21.0],
            mode="lines",
            line={"color": "rgba(255, 255, 255, 0.20)", "width": 1.2, "dash": "dot"},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=exits,
            y=bounces,
            mode="markers+text",
            text=[str(segment.segment_id) for segment in segments],
            textposition="middle center",
            textfont={"family": BODY_FONT_STACK, "size": 10, "color": "#0B0B12"},
            marker={
                "size": sizes,
                "color": colors,
                "line": {"color": "rgba(255, 255, 255, 0.5)", "width": 1.1},
                "opacity": 0.95,
            },
            customdata=[
                [
                    segment.label,
                    segment.segment_id,
                    segment.lift,
                    segment.purchase_rate * 100.0,
                    segment.sessions,
                ]
                for segment in segments
            ],
            hovertemplate=(
                "<b>%{customdata[0]}</b> (segment %{customdata[1]})<br>"
                "Mean bounce rate: %{y:.2f}%<br>"
                "Mean exit rate: %{x:.2f}%<br>"
                "Sessions: %{customdata[4]:,}<br>"
                "Observed purchase rate: %{customdata[3]:.1f}% (%{customdata[2]:.2f}× overall)<extra></extra>"
            ),
            cliponaxis=False,
        )
    )
    style_figure(fig, height=382, margin={"l": 6, "r": 20, "t": 12, "b": 8})
    fig.update_xaxes(
        type="log",
        range=[math.log10(1.5), math.log10(19.5)],
        tickmode="array",
        tickvals=[2, 3, 5, 8, 12, 18],
        ticktext=["2%", "3%", "5%", "8%", "12%", "18%"],
        title_text="Mean exit rate · log scale (%)",
    )
    fig.update_yaxes(
        type="log",
        range=[math.log10(0.45), math.log10(27.0)],
        tickmode="array",
        tickvals=[0.5, 1, 2, 5, 10, 20],
        ticktext=["0.5%", "1%", "2%", "5%", "10%", "20%"],
        title_text="Mean bounce rate · log scale (%)",
    )
    return fig


def visitor_type_mix(data: "AppData", *, height: int = 392) -> go.Figure:
    levels = [
        ("Returning_Visitor", "Returning visitor", CATEGORY_COLORS["VisitorType"]["Returning_Visitor"]),
        ("New_Visitor", "New visitor", CATEGORY_COLORS["VisitorType"]["New_Visitor"]),
        ("Other", "Other", CATEGORY_COLORS["VisitorType"]["Other"]),
    ]
    labels = [_segment_label(segment) for segment in data.segments] + ["Overall · benchmark"]

    def shares(container: Any) -> dict[str, dict[str, float]]:
        categorical = getattr(container, "categorical", None)
        if categorical is None:
            categorical = container["categorical"]
        return {level: categorical.get("VisitorType", {}).get(level, {}) for level, _, _ in levels}

    rows = [shares(segment) for segment in data.segments] + [shares(data.overall)]

    fig = go.Figure()
    for level, name, color in levels:
        fig.add_trace(
            go.Bar(
                x=[float(row[level].get("share", 0.0)) * 100.0 for row in rows],
                y=labels,
                orientation="h",
                name=name,
                marker={"color": color, "line": {"width": 0}},
                customdata=[int(row[level].get("sessions", 0)) for row in rows],
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    f"{name}: %{{x:.1f}}% (%{{customdata:,}} sessions)<extra></extra>"
                ),
            )
        )
    style_figure(
        fig,
        height=height,
        showlegend=True,
        margin={"l": 6, "r": 18, "t": 34, "b": 8},
        x_grid=True,
    )
    fig.update_layout(barmode="stack", bargap=0.36)
    fig.update_layout(legend={"orientation": "h", "y": 1.05, "x": 0, "yanchor": "bottom"})
    fig.update_xaxes(
        range=[0, 100],
        ticksuffix="%",
        tickvals=[0, 25, 50, 75, 100],
        title_text="Share of sessions within each segment (%)",
    )
    _apply_category_axis(fig, labels)
    return fig


# ---------------------------------------------------------------------------
# Segment explorer: fingerprint vs overall
# ---------------------------------------------------------------------------
FINGERPRINT_FIELDS: tuple[str, ...] = (
    "ProductRelated",
    "Administrative",
    "Informational",
    "ProductRelated_Duration",
    "PageValues",
    "BounceRates",
    "ExitRates",
)


def fingerprint_vs_overall(data: "AppData", segment: "SegmentView") -> go.Figure:
    overall = data.overall["numeric"]
    rows: list[dict[str, Any]] = []
    for field in FINGERPRINT_FIELDS:
        seg_mean = float(segment.numeric[field]["mean"])
        overall_mean = float(overall[field]["mean"])
        ratio = seg_mean / overall_mean if overall_mean > 0 else 0.0
        rows.append(
            {
                "field": field,
                "label": METRIC_META[field]["short"],
                "ratio": ratio,
                "seg_fmt": fmt_metric(field, seg_mean),
                "overall_fmt": fmt_metric(field, overall_mean),
            }
        )
    rows.sort(key=lambda row: (row["ratio"], row["label"]))  # largest ratio -> top
    labels = [row["label"] for row in rows]
    ratios = [row["ratio"] for row in rows]
    colors = [segment_color(segment.segment_id) if row["ratio"] >= 1 else MUTED_BAR for row in rows]
    max_ratio = max(ratios) if ratios else 1.0

    fig = go.Figure(
        go.Bar(
            x=ratios,
            y=labels,
            orientation="h",
            width=0.58,
            marker={"color": colors, "line": {"width": 0}},
            text=[f"{row['ratio']:.2f}×" for row in rows],
            textposition="outside",
            cliponaxis=False,
            textfont={"family": BODY_FONT_STACK, "size": 10.5, "color": TEXT_SECONDARY},
            customdata=[[row["seg_fmt"], row["overall_fmt"]] for row in rows],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Segment mean: %{customdata[0]}<br>"
                "Overall mean: %{customdata[1]}<br>"
                "Ratio: %{x:.2f}× overall<extra></extra>"
            ),
        )
    )
    style_figure(fig, height=328, margin={"l": 6, "r": 18, "t": 28, "b": 8})
    fig.update_layout(bargap=0.32, barcornerradius=5)
    fig.update_xaxes(
        range=[0, max(max_ratio * 1.24, 1.5)],
        tickvals=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        ticksuffix="×",
        tickformat=".1f",
        title_text="Segment mean ÷ overall mean (1.0× = overall mean)",
    )
    _apply_category_axis(fig, labels)
    fig.add_vline(
        x=1.0,
        line={"color": "rgba(238, 242, 255, 0.5)", "width": 1.1, "dash": "dot"},
    )
    fig.add_annotation(
        x=1.0,
        y=1.0,
        yref="paper",
        yanchor="bottom",
        xanchor="center",
        showarrow=False,
        text="Overall = 1.0×",
        font={"family": BODY_FONT_STACK, "size": 10.5, "color": TEXT_SECONDARY},
    )
    return fig


# ---------------------------------------------------------------------------
# Methodology diagnostics
# ---------------------------------------------------------------------------
def silhouette_chart(data: "AppData") -> go.Figure:
    rows = list(data.bundle.diagnostics.get("k_selection", []))
    ks = [int(row["k"]) for row in rows]
    values = [float(row["silhouette"]) for row in rows]
    selected = int(data.bundle.diagnostics.get("selected_k", 0))
    best_k = int(data.bundle.diagnostics.get("silhouette_best_k", selected))
    best_value = values[ks.index(best_k)] if best_k in ks else max(values, default=0.0)
    colors = [ACCENT if k == selected else MUTED_BAR for k in ks]
    y_max = max(max(values, default=0.0) * 1.24, 0.4)

    fig = go.Figure(
        go.Bar(
            x=ks,
            y=values,
            width=0.62,
            marker={"color": colors, "line": {"width": 0}},
            text=[f"{value:.3f}" for value in values],
            textposition="outside",
            cliponaxis=False,
            textfont={
                "family": BODY_FONT_STACK,
                "size": 10.5,
                "color": TEXT,
            },
            customdata=[float(row["inertia"]) for row in rows],
            hovertemplate=(
                "<b>k = %{x}</b><br>"
                "Sampled silhouette: %{y:.4f}<br>"
                "Inertia: %{customdata:,.0f}<extra></extra>"
            ),
        )
    )
    style_figure(
        fig,
        height=304,
        margin={"l": 6, "r": 14, "t": 30, "b": 8},
        x_grid=False,
        y_grid=True,
    )
    fig.update_layout(bargap=0.38, barcornerradius=5)
    fig.update_xaxes(
        tickmode="array",
        tickvals=ks,
        range=[1.4, 10.6],
        title_text="Number of clusters (k)",
    )
    fig.update_yaxes(
        range=[0, y_max],
        title_text="Sampled silhouette score",
        tickformat=".2f",
        tickvals=[round(index * 0.1, 1) for index in range(int(y_max / 0.1) + 1)],
    )
    fig.add_annotation(
        x=best_k,
        y=min(best_value + 0.045, y_max - 0.012),
        showarrow=False,
        text=f"Best silhouette · k={best_k}",
        font={"family": BODY_FONT_STACK, "size": 10.5, "color": LAVENDER},
    )
    return fig


def inertia_drop_chart(data: "AppData") -> go.Figure:
    rows = [row for row in data.bundle.diagnostics.get("k_selection", []) if row.get("inertia_drop_pct") is not None]
    ks = [int(row["k"]) for row in rows]
    drops = [float(row["inertia_drop_pct"]) for row in rows]
    selected = int(data.bundle.diagnostics.get("selected_k", 0))
    colors = [ACCENT if k == selected else MUTED_BAR for k in ks]
    y_max = max(max(drops, default=0.0) * 1.24, 1.0)
    tick_step = 10 if y_max >= 15 else 5

    fig = go.Figure(
        go.Bar(
            x=ks,
            y=drops,
            width=0.62,
            marker={"color": colors, "line": {"width": 0}},
            text=[f"{value:.1f}%" for value in drops],
            textposition="outside",
            cliponaxis=False,
            textfont={"family": BODY_FONT_STACK, "size": 10.5, "color": TEXT},
            customdata=[float(row["inertia"]) for row in rows],
            hovertemplate=(
                "<b>k = %{x}</b><br>"
                "Inertia drop vs previous k: %{y:.1f}%<br>"
                "Inertia: %{customdata:,.0f}<extra></extra>"
            ),
        )
    )
    style_figure(
        fig,
        height=304,
        margin={"l": 6, "r": 14, "t": 30, "b": 8},
        x_grid=False,
        y_grid=True,
    )
    fig.update_layout(bargap=0.38, barcornerradius=5)
    fig.update_xaxes(
        tickmode="array",
        tickvals=ks,
        range=[min(ks) - 0.6, max(ks) + 0.6],
        title_text="Number of clusters (k)",
    )
    fig.update_yaxes(
        range=[0, y_max],
        ticksuffix="%",
        title_text="Inertia drop vs previous k",
        tickvals=list(range(0, int(y_max) + 1, tick_step)),
    )
    return fig


# ---------------------------------------------------------------------------
# Session explorer
# ---------------------------------------------------------------------------
def centroid_distance_bars(data: "AppData", assignment: "SegmentAssignment") -> go.Figure:
    nearest = int(assignment.segment_id)
    runner = int(assignment.runner_up_segment)
    rows = sorted(
        data.segments,
        key=lambda segment: float(assignment.distance_by_segment[segment.segment_id]),
        reverse=True,  # farthest at the bottom -> nearest at the top
    )
    labels = [_segment_label(segment) for segment in rows]
    distances = [float(assignment.distance_by_segment[segment.segment_id]) for segment in rows]
    colors = []
    roles = []
    text = []
    for segment in rows:
        sid = segment.segment_id
        if sid == nearest:
            colors.append(segment_color(sid))
            roles.append("Nearest centroid")
            text.append(f"{float(assignment.distance_by_segment[sid]):.2f} · nearest")
        elif sid == runner:
            colors.append(rgba(segment_color(sid), 0.5))
            roles.append("Runner-up centroid")
            text.append(f"{float(assignment.distance_by_segment[sid]):.2f} · runner-up")
        else:
            colors.append("rgba(122, 162, 255, 0.16)")
            roles.append("More distant centroid")
            text.append(f"{float(assignment.distance_by_segment[sid]):.2f}")
    max_distance = max(distances) if distances else 1.0

    fig = go.Figure(
        go.Bar(
            x=distances,
            y=labels,
            orientation="h",
            width=0.58,
            marker={"color": colors, "line": {"width": 0}},
            text=text,
            textposition="outside",
            cliponaxis=False,
            textfont={"family": BODY_FONT_STACK, "size": 10.5, "color": TEXT},
            customdata=[
                [
                    float(assignment.distance_by_segment[segment.segment_id]),
                    role,
                    segment.label,
                    segment.sessions,
                ]
                for segment, role in zip(rows, roles)
            ],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Centroid distance: %{customdata[0]:.3f}<br>"
                "Role: %{customdata[1]}<br>"
                "Training sessions in segment: %{customdata[3]:,}<extra></extra>"
            ),
        )
    )
    style_figure(fig, height=340, margin={"l": 6, "r": 22, "t": 8, "b": 8})
    fig.update_layout(bargap=0.34, barcornerradius=5)
    fig.update_xaxes(
        range=[0, max(max_distance * 1.42, 1.0)],
        title_text="Euclidean distance in standardised feature space (lower = closer)",
    )
    _apply_category_axis(fig, labels)
    return fig


__all__ = [
    "bounce_exit_scatter",
    "centroid_distance_bars",
    "fingerprint_vs_overall",
    "inertia_drop_chart",
    "mean_median_dumbbell",
    "purchase_rate_bars",
    "quantile_distribution",
    "segment_distribution_donut",
    "segment_metric_bars",
    "share_vs_buyer_dumbbell",
    "silhouette_chart",
    "stacked_pages",
    "stacked_time",
    "value_rate_scatter",
    "visitor_type_mix",
]
