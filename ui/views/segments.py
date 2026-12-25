"""Segment Explorer: inspect one segment in depth and compare all seven."""

from __future__ import annotations

import streamlit as st

from src.config import NUMERIC_FEATURES

from .. import charts
from .. import components as c
from ..content import PAGE_BY_KEY, segment_description, segment_tags
from ..data import (
    AppData,
    category_share,
    overall_category_share,
    overall_mean,
    overall_median,
    peak_silhouette,
    segment_by_id,
)
from ..formatting import (
    METRIC_META,
    fmt_int,
    fmt_metric,
    fmt_pct,
    fmt_ratio,
    fmt_timestamp,
)
from ..theme import (
    CATEGORY_COLORS,
    LAVENDER,
    MINT,
    ROSE,
    SKY,
    category_color,
    rgba,
    segment_color,
)

SELECTION_KEY = "vl_segment_choice"
DEFAULT_SEGMENT = 5
METRIC_KEY = "vl_segment_metric"
STAT_KEY = "vl_segment_stat"


def _mix_rows(segment: object, data: AppData) -> list[dict[str, object]]:
    levels = [
        ("Returning_Visitor", "Returning visitor"),
        ("New_Visitor", "New visitor"),
        ("Other", "Other"),
    ]
    rows = []
    for level, label in levels:
        mix = segment.categorical.get("VisitorType", {}).get(level, {})  # type: ignore[attr-defined]
        rows.append(
            {
                "label": label,
                "share": float(mix.get("share", 0.0)),
                "sessions": int(mix.get("sessions", 0)),
                "color": CATEGORY_COLORS["VisitorType"][level],
            }
        )
    return rows


def _profile_rows(segment: object, data: AppData) -> list[list[str]]:
    rows: list[list[str]] = []
    for feature in NUMERIC_FEATURES:
        meta = METRIC_META[feature]
        seg_numeric = segment.numeric[feature]  # type: ignore[attr-defined]
        overall_numeric = data.overall["numeric"][feature]
        seg_mean = float(seg_numeric["mean"])
        overall = float(overall_numeric["mean"])
        ratio = seg_mean / overall if overall > 0 else 0.0
        ratio_html = f"{ratio:.2f}×"
        if ratio >= 1.25 or (0 < ratio <= 0.8):
            ratio_html = f"<strong>{ratio_html}</strong>"
        rows.append(
            [
                f"{meta['label']}",
                f'<span class="muted">{meta["group"]}</span>',
                fmt_metric(feature, seg_mean),
                fmt_metric(feature, seg_numeric["median"]),
                fmt_metric(feature, overall),
                fmt_metric(feature, overall_numeric["median"]),
                ratio_html,
            ]
        )
    return rows


def _scorecard(data: AppData, selected_id: int) -> str:
    headers = [
        "Segment",
        "Sessions",
        "Share",
        "Obs. rate",
        "Product pages",
        "Product time",
        "Admin pages",
        "Admin time",
        "Info pages",
        "Info time",
        "PageValues",
        "Bounce rate",
        "Exit rate",
    ]
    aligns = ["l"] + ["r"] * (len(headers) - 1)

    def cells_for(container: object, badge: str, *, overall_row: bool = False) -> list[str]:
        # Segments are SegmentView records; the overall row is a plain profile dict
        # whose totals live in the reconciled overall summary.
        if overall_row:
            n = container["numeric"]  # type: ignore[index]
            sessions = int(data.summary["sessions"])
            share_value = 1.0
            rate_value = float(data.summary["purchase_rate"])
        else:
            n = container.numeric  # type: ignore[attr-defined]
            sessions = int(container.sessions)  # type: ignore[attr-defined]
            share_value = float(container.share)  # type: ignore[attr-defined]
            rate_value = float(container.purchase_rate)  # type: ignore[attr-defined]

        return [
            badge,
            fmt_int(sessions),
            fmt_pct(share_value),
            f"<strong>{fmt_pct(rate_value)}</strong>",
            fmt_metric("ProductRelated", n["ProductRelated"]["mean"]),
            fmt_metric("ProductRelated_Duration", n["ProductRelated_Duration"]["mean"]),
            fmt_metric("Administrative", n["Administrative"]["mean"]),
            fmt_metric("Administrative_Duration", n["Administrative_Duration"]["mean"]),
            fmt_metric("Informational", n["Informational"]["mean"]),
            fmt_metric("Informational_Duration", n["Informational_Duration"]["mean"]),
            fmt_metric("PageValues", n["PageValues"]["mean"]),
            fmt_metric("BounceRates", n["BounceRates"]["mean"]),
            fmt_metric("ExitRates", n["ExitRates"]["mean"]),
        ]

    rows: list[list[str]] = []
    row_classes: list[str] = []
    for segment in data.segments:
        rows.append(cells_for(segment, c.segment_badge(segment.label, segment_color(segment.segment_id), segment.segment_id)))
        row_classes.append("is-selected" if segment.segment_id == selected_id else "")
    rows.append(cells_for(data.overall, "Overall · all sessions", overall_row=True))
    row_classes.append("is-total")
    return c.html_table(
        headers,
        rows,
        aligns=aligns,
        row_classes=row_classes,
        compact=True,
        note="Means across training sessions unless stated. Observed rate = buyer sessions ÷ sessions. "
        "Visitor-type and visit-context mixes are shown in the visitor profile panel above and in Behaviour "
        "Analysis. The selected segment is highlighted; scroll horizontally if the table extends beyond the card.",
    )


def render(data: AppData, *, segment_choice: int | None = None) -> None:
    page = PAGE_BY_KEY["Segment Explorer"]
    segments = list(data.segments)
    best_k, best_silhouette = peak_silhouette(data)
    summary = data.summary

    c.page_header(
        page["kicker"],
        page["title"],
        "Seven exploratory behavioural segments, ordered by their observed purchase rate. Pick a segment to see "
        "its verified profile against the overall baseline, or compare any metric across all seven.",
        chips=[
            {"html": f"<strong>{len(segments)}</strong>&nbsp;segments · k={best_k}"},
            {"html": f"<strong>{fmt_int(summary['sessions'])}</strong>&nbsp;sessions · {fmt_int(summary['buyers'])} buyers"},
            {"html": "Exploratory behavioural segments — not definitive customer personas", "tone": "is-accent"},
            {"html": f"Artifacts built {fmt_timestamp(data.generated_at)}"},
        ],
    )

    options = [segment.segment_id for segment in segments]
    if segment_choice is None:
        key = SELECTION_KEY
        default_id = DEFAULT_SEGMENT
    else:
        key = f"vl_seg_choice_widget_{segment_choice}"
        default_id = int(segment_choice)

    def _format(sid: int) -> str:
        return f"{sid} · {segments[sid].label}"

    chosen = st.radio(
        "Choose a segment",
        options=options,
        index=options.index(default_id),
        format_func=_format,
        horizontal=True,
        key=key,
    )
    selected_id = int(chosen)
    segment = segment_by_id(data, selected_id)

    st.html(
        c.hero(
            f"Segment {segment.segment_id} · {fmt_pct(segment.share)} of sessions",
            segment.label,
            segment_description(segment, data.overall),
            color=segment_color(segment.segment_id),
            tags=segment_tags(segment),
            metrics=[
                {
                    "label": "Sessions",
                    "value": fmt_int(segment.sessions),
                    "note": f"{fmt_pct(segment.share)} of all training sessions",
                },
                {
                    "label": "Observed purchase rate",
                    "value": fmt_pct(segment.purchase_rate),
                    "note": f"{fmt_ratio(segment.lift)} the overall rate",
                },
                {
                    "label": "Buyer sessions",
                    "value": fmt_int(segment.buyers),
                    "note": f"of {fmt_int(segment.sessions)} sessions · descriptive only",
                },
                {
                    "label": "Mean PageValues",
                    "value": fmt_metric("PageValues", segment.numeric["PageValues"]["mean"]),
                    "note": f"median {fmt_metric('PageValues', segment.numeric['PageValues']['median'])}",
                },
                {
                    "label": "New visitors",
                    "value": fmt_pct(category_share(segment, "VisitorType", "New_Visitor")),
                    "note": f"overall {fmt_pct(overall_category_share(data, 'VisitorType', 'New_Visitor'))}",
                },
                {
                    "label": "Weekend visits",
                    "value": fmt_pct(category_share(segment, "Weekend", "True")),
                    "note": f"overall {fmt_pct(overall_category_share(data, 'Weekend', 'True'))}",
                },
            ],
            foot_left="Exploratory behavioural segment — not a definitive customer persona.",
            foot_right=f"Raw KMeans cluster <code>{segment.raw_cluster}</code> → ordered segment <code>{segment.segment_id}</code>",
        )
    )

    left, right = st.columns([1.5, 1], gap="medium")
    with left:
        with c.card(
            "Profile vs overall",
            title="Behavioural fingerprint",
            subtitle="How this segment's mean compares with the overall mean across the seven most interpretable "
            "inputs. 1.0× = overall mean.",
            foot="Bars above 1.0× use the segment colour; bars below are muted. Hover for segment and overall means.",
        ):
            c.plot(charts.fingerprint_vs_overall(data, segment), key=f"segment_fingerprint_{selected_id}")
    with right:
        top_months = sorted(
            segment.categorical.get("Month", {}).items(),
            key=lambda item: (-float(item[1].get("share", 0.0)), item[0]),
        )[:3]
        top_month_name, top_month_values = top_months[0]
        top_month_share = float(top_month_values.get("share", 0.0))
        overall_month_share = float(
            data.overall["categorical"].get("Month", {}).get(top_month_name, {}).get("share", 0.0)
        )
        facts = [
            (
                "Weekend visits",
                f"{fmt_pct(category_share(segment, 'Weekend', 'True'))} vs "
                f"{fmt_pct(overall_category_share(data, 'Weekend', 'True'))} overall",
            ),
            (
                "Top month",
                f"{top_month_name} · {fmt_pct(top_month_share)} (vs {fmt_pct(overall_month_share)} overall)",
            ),
            (
                "Special-day closeness",
                f"mean {fmt_metric('SpecialDay', segment.numeric['SpecialDay']['mean'])} vs "
                f"{fmt_metric('SpecialDay', overall_mean(data, 'SpecialDay'))} overall",
            ),
            (
                "Other visitor type",
                f"{fmt_pct(category_share(segment, 'VisitorType', 'Other'))} vs "
                f"{fmt_pct(overall_category_share(data, 'VisitorType', 'Other'))} overall",
            ),
        ]
        st.html(
            c.panel(
                "Visitor profile",
                "Visitor type and visit context",
                c.mix_bars(_mix_rows(segment, data), facts),
                sub="Proportions are computed within this segment from saved profile counts.",
                tight=True,
            )
        )

    profile_table = c.html_table(
        [
            "Metric",
            "Group",
            "Segment mean",
            "Segment median",
            "Overall mean",
            "Overall median",
            "Mean vs overall",
        ],
        _profile_rows(segment, data),
        aligns=["l", "l", "r", "r", "r", "r", "r"],
        compact=True,
        note=f"Saved profile values for segment {segment.segment_id} · {segment.label}. "
        "Bold ratios mark a mean at least 25% above or below the overall mean.",
    )
    st.html(
        c.panel(
            "Metric detail",
            f"{segment.label} — every clustering input",
            profile_table,
            sub="Segment mean and median against the overall profile. Percentages are shown for rates; "
            "durations are shown in minutes and seconds.",
        )
    )

    c.section(
        "Cross-segment comparison",
        "Compare all seven segments",
        "Choose one of the ten clustering inputs and compare segment means or medians. The selected segment "
        "stays highlighted in the scorecard below.",
    )
    with c.card(
        "Metric controls",
        kicker="Interactive comparison",
        subtitle="The dotted line on the chart marks the overall mean or median for the chosen statistic.",
    ):
        col_metric, col_stat = st.columns([1.7, 1], gap="medium")
        metric_default = NUMERIC_FEATURES.index("PageValues")
        with col_metric:
            feature = st.selectbox(
                "Metric",
                options=list(NUMERIC_FEATURES),
                index=metric_default,
                format_func=lambda name: METRIC_META[name]["option"],
                key=METRIC_KEY,
            )
        with col_stat:
            statistic_label = st.radio(
                "Statistic",
                options=["Mean", "Median"],
                index=0,
                horizontal=True,
                key=STAT_KEY,
            )
    statistic = "mean" if statistic_label == "Mean" else "median"
    meta = METRIC_META[feature]
    with c.card(
        f"{meta['label']} · segment {statistic}s",
        kicker="Cross-segment comparison",
        subtitle=f"{meta['description']} Bars show each segment's {statistic}; the dotted line marks the overall "
        f"{statistic}.",
        foot=f"<strong>Selected segment:</strong> {c.segment_badge(segment.label, segment_color(segment.segment_id), segment.segment_id)} "
        f"&nbsp;·&nbsp; <strong>Selected metric:</strong> {meta['label']} &nbsp;·&nbsp; values use the chart's natural "
        "display units (minutes for durations, percent for rates). Hover for exact formatted values and ratios.",
    ):
        c.plot(
            charts.segment_metric_bars(data, feature, statistic),
            key=f"segment_metric_{feature}_{statistic}",
        )

    st.html(
        c.panel(
            "Scorecard",
            "All seven segments at a glance",
            _scorecard(data, selected_id),
            sub="Every value is a saved training-data summary. Rates are observed purchase rates, not predicted "
            "probabilities.",
            tight=True,
        )
    )
