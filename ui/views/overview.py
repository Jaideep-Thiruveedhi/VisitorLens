"""Overview Dashboard: landscape, outcomes and behavioural baseline."""

from __future__ import annotations

import streamlit as st

from .. import charts
from .. import components as c
from ..content import PAGE_BY_KEY, segment_description  # noqa: F401  (re-export safety)
from ..data import AppData, overall_mean, overall_median, peak_silhouette, selected_silhouette
from ..formatting import (
    fmt_duration,
    fmt_int,
    fmt_metric,
    fmt_pct,
    fmt_ratio,
    fmt_timestamp,
)
from ..theme import AMBER, LAVENDER, MINT, ROSE, SKY, segment_color


def render(data: AppData) -> None:
    page = PAGE_BY_KEY["Overview"]
    summary = data.summary
    sessions = int(summary["sessions"])
    buyers = int(summary["buyers"])
    rate = float(summary["purchase_rate"])
    segments = list(data.segments)
    best_k, best_silhouette = peak_silhouette(data)
    chosen_silhouette = selected_silhouette(data)
    dataset_columns = int(data.bundle.metadata.get("dataset", {}).get("columns", 18))

    largest = max(segments, key=lambda segment: segment.sessions)
    highest = max(segments, key=lambda segment: segment.purchase_rate)
    buyer_leader = max(segments, key=lambda segment: segment.buyers)
    buyer_share_leader = buyer_leader.buyers / buyers if buyers else 0.0

    c.page_header(
        page["kicker"],
        page["title"],
        "Public Demo — UCI Online Shoppers Purchasing Intention Dataset: how the seven exploratory "
        "segments are sized, how their observed purchase rates differ, and which browsing signals move "
        "with them.",
        chips=[
            {"html": f"<strong>{fmt_int(sessions)}</strong>&nbsp;UCI sessions · {dataset_columns} columns"},
            {
                "html": f"<strong>{fmt_pct(rate)}</strong>&nbsp;overall observed purchase rate",
                "tone": "is-mint",
            },
            {"html": f"<strong>{len(segments)}</strong>&nbsp;public-demo segments · k=7 silhouette {chosen_silhouette:.3f}"},
            {"html": f"Artifacts built {fmt_timestamp(data.generated_at)}"},
        ],
    )

    c.kpi_grid(
        [
            {
                "label": "Total sessions",
                "value": fmt_int(sessions),
                "detail": "Every historical session in the training file, split across seven segments.",
                "accent": LAVENDER,
            },
            {
                "label": "Observed purchase rate",
                "value": fmt_pct(rate),
                "detail": f"<strong>{fmt_int(buyers)}</strong> buyer sessions out of {fmt_int(sessions)}.",
                "accent": MINT,
            },
            {
                "label": "Segments",
                "value": str(len(segments)),
                "detail": f"Public KMeans fixed at k=7 · selected silhouette <strong>{chosen_silhouette:.3f}</strong> "
                f"(diagnostic best k={best_k}: {best_silhouette:.3f}).",
                "accent": "#A78BFA",
            },
            {
                "label": "Largest segment",
                "value": fmt_pct(largest.share),
                "detail": f"<strong>{largest.label}</strong> · {fmt_int(largest.sessions)} sessions · "
                f"{fmt_pct(largest.purchase_rate)} observed rate.",
                "accent": segment_color(largest.segment_id),
            },
            {
                "label": "Highest observed rate",
                "value": fmt_pct(highest.purchase_rate),
                "detail": f"<strong>{highest.label}</strong> · {fmt_ratio(highest.lift)} the overall rate.",
                "accent": segment_color(highest.segment_id),
            },
            {
                "label": "Buyer concentration",
                "value": fmt_pct(buyer_share_leader),
                "detail": f"Share of buyer sessions in <strong>{buyer_leader.label}</strong> "
                f"({fmt_int(buyer_leader.buyers)} of {fmt_int(buyers)}).",
                "accent": SKY,
            },
        ],
        columns=6,
    )

    st.html(
        c.callout(
            "How to read this dashboard",
            "Every rate here is an <strong>observed purchase rate</strong> — the share of historical training "
            "sessions in a group that ended in a purchase. The seven groups are <strong>exploratory behavioural "
            "segments</strong> from KMeans on browsing features; they are not definitive customer personas, and no "
            "figure on this page is a predicted probability for an individual visit.",
            icon="i",
        )
    )

    c.section(
        "Distribution & outcomes",
        "Who is in the data, and where purchases appear",
        "Segment sizes and the observed purchase rate that sets their display order (0 → 6). "
        "Hover any chart element for counts, shares and lift.",
    )
    left, right = st.columns([1, 1.42], gap="medium")
    with left:
        with c.card(
            "Segment distribution",
            title="Share of training sessions",
            subtitle="Donut sized by sessions; slices follow the ordered segment IDs 0 → 6.",
            foot="Hover a slice for sessions, share and observed purchase rate. Colors are fixed per segment across the app.",
        ):
            c.plot(charts.segment_distribution_donut(data), key="overview_donut")
            st.html(
                c.mix_bars(
                    [
                        {
                            "label": segment.label,
                            "share": segment.share,
                            "sessions": segment.sessions,
                            "color": segment_color(segment.segment_id),
                        }
                        for segment in segments
                    ],
                    two_col=True,
                )
            )
    with right:
        with c.card(
            "Outcome comparison",
            title="Observed purchase rate by segment",
            subtitle="Share of training sessions within each segment that ended in a purchase. "
            "The dotted line marks the overall rate.",
            foot="<strong>Lift</strong> = segment observed rate ÷ overall rate. Hover bars for buyer counts and "
            "session share.",
        ):
            c.plot(charts.purchase_rate_bars(data), key="overview_rate_bars")

    c.section(
        "Behavioural baseline",
        "What an average training session looks like",
        "Overall mean and median for each clustering input across all sessions. These are descriptive "
        "baselines for comparison, not targets.",
    )
    baseline_tiles = [
        {
            "label": "Product pages",
            "value": fmt_metric("ProductRelated", overall_mean(data, "ProductRelated")),
            "sub": f"median <strong>{fmt_metric('ProductRelated', overall_median(data, 'ProductRelated'))}</strong> pages per session",
        },
        {
            "label": "Product browsing time",
            "value": fmt_duration(overall_mean(data, "ProductRelated_Duration")),
            "sub": f"median <strong>{fmt_duration(overall_median(data, 'ProductRelated_Duration'))}</strong>",
        },
        {
            "label": "PageValues",
            "value": fmt_metric("PageValues", overall_mean(data, "PageValues")),
            "sub": f"mean · median <strong>{fmt_metric('PageValues', overall_median(data, 'PageValues'))}</strong> "
            f"(right-skewed)",
        },
        {
            "label": "Administrative pages",
            "value": fmt_metric("Administrative", overall_mean(data, "Administrative")),
            "sub": f"median <strong>{fmt_metric('Administrative', overall_median(data, 'Administrative'))}</strong> · "
            f"mean time {fmt_duration(overall_mean(data, 'Administrative_Duration'))}",
        },
        {
            "label": "Informational pages",
            "value": fmt_metric("Informational", overall_mean(data, "Informational")),
            "sub": f"median <strong>{fmt_metric('Informational', overall_median(data, 'Informational'))}</strong> · "
            f"mean time {fmt_duration(overall_mean(data, 'Informational_Duration'))}",
        },
        {
            "label": "Bounce rate",
            "value": fmt_metric("BounceRates", overall_mean(data, "BounceRates")),
            "sub": f"mean · median <strong>{fmt_metric('BounceRates', overall_median(data, 'BounceRates'))}</strong>",
        },
        {
            "label": "Exit rate",
            "value": fmt_metric("ExitRates", overall_mean(data, "ExitRates")),
            "sub": f"mean · median <strong>{fmt_metric('ExitRates', overall_median(data, 'ExitRates'))}</strong>",
        },
        {
            "label": "Special-day closeness",
            "value": fmt_metric("SpecialDay", overall_mean(data, "SpecialDay")),
            "sub": f"mean · median <strong>{fmt_metric('SpecialDay', overall_median(data, 'SpecialDay'))}</strong> "
            f"· 0 = not close, 1 = close",
        },
        {
            "label": "New-visitor share",
            "value": fmt_pct(data.overall["categorical"]["VisitorType"]["New_Visitor"]["share"]),
            "sub": f"of sessions · weekend visits <strong>{fmt_pct(data.overall['categorical']['Weekend']['True']['share'])}</strong>",
        },
    ]
    st.html(
        c.panel(
            "Overall training profile",
            "Nine indicators to keep in view",
            c.tile_grid(baseline_tiles, columns=3),
            sub="Means and medians are taken directly from the verified overall profile artifact.",
            tight=True,
        )
    )

    c.section(
        "Who converts vs who browses",
        "Session share against buyer share",
        "Session share measures presence in the dataset; buyer share measures where the buyer sessions sit. "
        "A wide gap either way shows where observed purchases concentrate.",
    )
    left, right = st.columns([1.38, 1], gap="medium")
    with left:
        with c.card(
            "Outcome concentration",
            title="Session share vs buyer share",
            subtitle="Each row compares a segment's share of all sessions with its share of all buyer sessions.",
            foot="Grey dot = share of all sessions; coloured dot = share of all buyer sessions. "
            "Hover for counts and lift.",
        ):
            c.plot(charts.share_vs_buyer_dumbbell(data), key="overview_share_dumbbell")
    with right:
        high_value = highest
        engaged = max(
            (segment for segment in segments if segment.segment_id != high_value.segment_id),
            key=lambda segment: segment.numeric["PageValues"]["mean"],
        )
        bouncers = segments[0]
        window = max(segments, key=lambda segment: segment.sessions)
        light = segments[2]
        insights = [
            f"<strong>{high_value.label} concentrate outcomes.</strong> They are {fmt_pct(high_value.share)} of "
            f"sessions but {fmt_pct(buyer_share_leader)} of buyer sessions ({fmt_int(high_value.buyers)} buyers), "
            f"with a {fmt_pct(high_value.purchase_rate)} observed purchase rate — {fmt_ratio(high_value.lift)} the overall rate.",
            f"<strong>{engaged.label} add broad effort.</strong> {fmt_pct(engaged.share)} of sessions, "
            f"{fmt_pct(engaged.purchase_rate)} observed purchase rate ({fmt_ratio(engaged.lift)} overall) and the "
            f"highest mean PageValues outside segment {high_value.segment_id} "
            f"({fmt_metric('PageValues', engaged.numeric['PageValues']['mean'])}).",
            f"<strong>{window.label} are the biggest group, not the buying group.</strong> "
            f"{fmt_pct(window.share)} of sessions but {fmt_pct(window.buyers / buyers)} of buyer sessions; "
            f"observed purchase rate {fmt_pct(window.purchase_rate)}, close to {light.label} "
            f"({fmt_pct(light.purchase_rate)}).",
            f"<strong>{bouncers.label} exit fast.</strong> Mean bounce rate {fmt_metric('BounceRates', bouncers.numeric['BounceRates']['mean'])} "
            f"and exit rate {fmt_metric('ExitRates', bouncers.numeric['ExitRates']['mean'])} "
            f"({fmt_ratio(bouncers.numeric['BounceRates']['mean'] / overall_mean(data, 'BounceRates'))} and "
            f"{fmt_ratio(bouncers.numeric['ExitRates']['mean'] / overall_mean(data, 'ExitRates'))} overall), with "
            f"{bouncers.buyers} buyer sessions out of {fmt_int(bouncers.sessions)} ({fmt_pct(bouncers.purchase_rate)}).",
            f"<strong>Low silhouette means soft boundaries.</strong> The best sampled silhouette is "
            f"{best_silhouette:.3f} (k={best_k}); the groups sit on a behavioural continuum, so labels are shorthand "
            "rather than fixed personas.",
        ]
        st.html(
            c.insight_panel(
                "What stands out",
                "Five evidence-based takeaways",
                insights,
                accent=True,
                foot="Observed rates describe training sessions; they are not causal effects or individual probabilities.",
            )
        )
