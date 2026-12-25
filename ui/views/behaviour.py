"""Behaviour Analysis: browsing, value, exit friction and visitor-type differences."""

from __future__ import annotations

import streamlit as st

from src.config import NUMERIC_FEATURES

from .. import charts
from .. import components as c
from ..content import PAGE_BY_KEY
from ..data import (
    AppData,
    category_share,
    overall_category_share,
    overall_mean,
    overall_median,
    peak_silhouette,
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
    MEAN_COLOR,
    MEDIAN_COLOR,
    MINT,
    ROSE,
    SKY,
    segment_color,
)

FOCUS_KEY = "vl_focus_metric"
DEFAULT_FOCUS = "ProductRelated_Duration"


def _extreme(items: list[tuple[int, float]], *, largest: bool = True) -> tuple[int, float]:
    chooser = max if largest else min
    return chooser(items, key=lambda item: (item[1], -item[0]))


def render(data: AppData) -> None:
    page = PAGE_BY_KEY["Behaviour Analysis"]
    segments = list(data.segments)
    by_id = {segment.segment_id: segment for segment in segments}
    bouncers, quick, light, window, researchers, engaged, high_value = segments
    overall = data.overall
    best_k, best_silhouette = peak_silhouette(data)

    c.page_header(
        page["kicker"],
        page["title"],
        "Interactive comparisons of browsing depth, time allocation, PageValues, exit friction and visitor mix. "
        "Every chart is built from the saved segment profiles — no raw session rows are loaded at runtime.",
        chips=[
            {"html": "Distributions from saved q10–q90 quantiles, not raw rows", "tone": "is-accent"},
            {"html": f"<strong>{len(segments)}</strong>&nbsp;segments · {fmt_int(data.summary['sessions'])} sessions"},
            {"html": f"Sampled silhouette <strong>{best_silhouette:.3f}</strong> at k={best_k}"},
            {"html": f"Artifacts built {fmt_timestamp(data.generated_at)}"},
        ],
    )

    st.html(
        c.callout(
            "How these charts are built",
            "All values are reconstructed from the verified segment profiles: means, medians and "
            "q10/q25/q75/q90 quantiles. Use the <strong>focus metric</strong> selector to redraw the distribution "
            "and mean-vs-median cards for any of the ten clustering inputs. Charts are descriptive; none of them "
            "establishes causation or predicts an individual purchase.",
            icon="i",
        )
    )

    # ------------------------------------------------------------------
    # Browsing & effort
    # ------------------------------------------------------------------
    c.section(
        "Engagement · Browsing depth",
        "Where pages and time go",
        "Stacked bars sum the segment means of the three page types. The length of each bar is the average total "
        "for that segment; colours split it into product, administrative and informational activity.",
    )
    left, right = st.columns(2, gap="medium")
    with left:
        with c.card(
            "Page depth",
            title="Mean pages per session by type",
            subtitle="Product, administrative and informational pages (segment means).",
            foot=f"<strong>Product pages dominate every segment.</strong> {engaged.label} add the most "
            f"administrative depth ({fmt_metric('Administrative', engaged.numeric['Administrative']['mean'])} "
            f"admin pages on average), while {light.label} average only "
            f"{fmt_metric('Administrative', light.numeric['Administrative']['mean'])} admin pages and "
            f"{fmt_metric('Informational', light.numeric['Informational']['mean'])} informational pages.",
        ):
            c.plot(charts.stacked_pages(data), key="behaviour_stacked_pages")
    with right:
        with c.card(
            "Time allocation",
            title="Mean time per session by type",
            subtitle="Minutes spent on product, administrative and informational pages (segment means).",
            foot=f"<strong>{engaged.label} spend the most time overall</strong> — about "
            f"{engaged.numeric['ProductRelated_Duration']['mean'] / 60:.1f} min on product pages, "
            f"{engaged.numeric['Administrative_Duration']['mean'] / 60:.1f} min on administrative pages and "
            f"{engaged.numeric['Informational_Duration']['mean'] / 60:.1f} min on informational pages — while "
            f"{bouncers.label} average under a second per session type.",
        ):
            c.plot(charts.stacked_time(data), key="behaviour_stacked_time")

    # ------------------------------------------------------------------
    # Focus metric spotlight
    # ------------------------------------------------------------------
    c.section(
        "Session quality · Distribution & skew",
        "Distribution and skew for any metric",
        "Saved q10/q25/median/q75/q90 quantiles describe each segment's spread without needing raw rows. "
        "The mean-vs-median card isolates skew: when the lavender mean sits far from the mint median, a few "
        "high-value sessions pull the average up.",
    )
    with c.card(
        "Focus metric",
        kicker="Interactive selector",
        subtitle="Pick one of the ten clustering inputs. Both cards below redraw from the verified saved profiles.",
    ):
        feature = st.selectbox(
            "Focus metric",
            options=list(NUMERIC_FEATURES),
            index=NUMERIC_FEATURES.index(DEFAULT_FOCUS),
            format_func=lambda name: METRIC_META[name]["option"],
            key=FOCUS_KEY,
        )

    meta = METRIC_META[feature]
    left, right = st.columns(2, gap="medium")
    with left:
        with c.card(
            "Saved quantiles",
            title=f"{meta['label']} — spread by segment",
            subtitle="Whisker q10–q90 · thick bar middle 50% (q25–q75) · mint dot median · lavender diamond mean.",
            foot="Derived from saved per-segment quantiles. Hover any marker for q10, q25, median, q75, q90, mean "
            "and max.",
        ):
            c.plot(charts.quantile_distribution(data, feature), key=f"behaviour_quantile_{feature}")
            st.html(
                c.swatch_legend(
                    [
                        {"label": "q10–q90 range", "color": "rgba(255,255,255,0.34)"},
                        {
                            "label": "Middle 50% (q25–q75) · segment colour",
                            "color": "linear-gradient(90deg, "
                            + ", ".join(segment_color(sid) for sid in range(len(segments)))
                            + ")",
                            "wide": True,
                        },
                        {"label": "Median", "color": MEDIAN_COLOR},
                        {"label": "Mean", "color": MEAN_COLOR},
                    ]
                )
            )
    with right:
        means = [(s.segment_id, float(s.numeric[feature]["mean"])) for s in segments]
        medians = [(s.segment_id, float(s.numeric[feature]["median"])) for s in segments]
        mean_hi_id, _ = _extreme(means)
        mean_lo_id, _ = _extreme(means, largest=False)
        med_hi_id, _ = _extreme(medians)
        med_lo_id, _ = _extreme(medians, largest=False)

        def _at(segment_id: int, stat: str) -> str:
            return fmt_metric(feature, by_id[segment_id].numeric[feature][stat])

        with c.card(
            "Skew check",
            title=f"{meta['label']} — mean vs median",
            subtitle="A long connector means the mean is pulled away from the median by a skewed tail.",
            foot=f"Across segments, means range from <strong>{_at(mean_lo_id, 'mean')}</strong> "
            f"({by_id[mean_lo_id].label}) to <strong>{_at(mean_hi_id, 'mean')}</strong> "
            f"({by_id[mean_hi_id].label}); medians range from <strong>{_at(med_lo_id, 'median')}</strong> "
            f"({by_id[med_lo_id].label}) to <strong>{_at(med_hi_id, 'median')}</strong> "
            f"({by_id[med_hi_id].label}).",
        ):
            c.plot(charts.mean_median_dumbbell(data, feature), key=f"behaviour_dumbbell_{feature}")

    # ------------------------------------------------------------------
    # PageValues & outcomes
    # ------------------------------------------------------------------
    c.section(
        "Page value",
        "PageValues and the purchase-rate gradient",
        "PageValues summarises the average value of pages visited before a transaction. It is one of the ten "
        "clustering inputs, and segment averages line up with observed purchase rates — a descriptive pattern, "
        "not proof of cause.",
    )
    left, right = st.columns([1.32, 1], gap="medium")
    with left:
        with c.card(
            "PageValues vs outcomes",
            title="Value signal and observed purchase rate",
            subtitle="Each bubble is a segment: mean PageValues (log scale) against observed purchase rate; "
            "bubble size shows the segment's share of sessions.",
            foot="Observed rates are historical frequencies for training sessions, not predicted probabilities. "
            "Segment labels use the fixed colour key shown below the chart.",
        ):
            c.plot(charts.value_rate_scatter(data), key="behaviour_value_scatter")
            st.html(c.swatch_legend(c.segment_legend_items(segments)))
    with right:
        high_pv = high_value.numeric["PageValues"]
        engaged_pv = engaged.numeric["PageValues"]
        window_pv = window.numeric["PageValues"]
        st.html(
            c.insight_panel(
                "Value signal",
                "What PageValues shows",
                [
                    f"<strong>Median PageValues are zero in five of seven segments.</strong> Only "
                    f"{engaged.label} ({fmt_metric('PageValues', engaged_pv['median'])} median) and "
                    f"{high_value.label} ({fmt_metric('PageValues', high_pv['median'])} median; mean "
                    f"{fmt_metric('PageValues', high_pv['mean'])}) have non-zero medians.",
                    f"<strong>{engaged.label} are the bridge group.</strong> Mean PageValues "
                    f"{fmt_metric('PageValues', engaged_pv['mean'])} with "
                    f"{fmt_metric('PageValues', engaged_pv['q90'])} at the 90th percentile; observed purchase "
                    f"rate {fmt_pct(engaged.purchase_rate)} ({fmt_ratio(engaged.lift)} overall).",
                    f"<strong>Size is not value.</strong> {light.label} are the largest group "
                    f"({fmt_pct(light.share)} of sessions) yet average just "
                    f"{fmt_metric('PageValues', light.numeric['PageValues']['mean'])} PageValues and a "
                    f"{fmt_pct(light.purchase_rate)} observed purchase rate.",
                    f"<strong>{high_value.label} sit apart.</strong> Mean PageValues "
                    f"{fmt_metric('PageValues', high_pv['mean'])} (10th–90th percentile "
                    f"{fmt_metric('PageValues', high_pv['q10'])}–{fmt_metric('PageValues', high_pv['q90'])}) and "
                    f"{fmt_pct(high_value.purchase_rate)} observed purchase rate on "
                    f"{fmt_int(high_value.sessions)} sessions.",
                    "<strong>Association, not causation.</strong> PageValues is engineered from historical "
                    "transaction behaviour and is used as a clustering input; the ordering of segments still uses "
                    "observed Revenue only for display.",
                ],
                foot="PageValues is strongly right-skewed: means exceed medians in every segment.",
            )
        )

    # ------------------------------------------------------------------
    # Exit behaviour
    # ------------------------------------------------------------------
    c.section(
        "Session quality · Exit friction",
        "Bounce and exit rates separate two kinds of leaving",
        "Mean bounce rate and mean exit rate per segment on log scales. The dotted diagonal marks bounce = exit: "
        "points above it bounce more than they exit, points below it exit more than they bounce.",
    )
    left, right = st.columns([1.2, 1], gap="medium")
    with left:
        with c.card(
            "Bounce & exit",
            title="Exit friction by segment",
            subtitle="Each bubble is a segment (mean bounce rate vs mean exit rate); bubble size shows share of "
            "sessions.",
            foot="Bubble numbers are ordered segment IDs. Bounce and exit rates are page-level averages summarised "
            "per session in the source data.",
        ):
            c.plot(charts.bounce_exit_scatter(data), key="behaviour_bounce_exit")
            st.html(c.swatch_legend(c.segment_legend_items(segments)))
    with right:
        overall_bounce = overall_mean(data, "BounceRates")
        overall_exit = overall_mean(data, "ExitRates")
        st.html(
            c.insight_panel(
                "Exit friction",
                "Two different leaving patterns",
                [
                    f"<strong>{bouncers.label} (segment 0):</strong> mean bounce "
                    f"{fmt_metric('BounceRates', bouncers.numeric['BounceRates']['mean'])} "
                    f"({fmt_ratio(bouncers.numeric['BounceRates']['mean'] / overall_bounce)} overall) and mean exit "
                    f"{fmt_metric('ExitRates', bouncers.numeric['ExitRates']['mean'])} "
                    f"({fmt_ratio(bouncers.numeric['ExitRates']['mean'] / overall_exit)} overall); "
                    f"{fmt_int(bouncers.sessions)} sessions and {bouncers.buyers} buyer sessions.",
                    f"<strong>{quick.label} (segment 1):</strong> low mean bounce "
                    f"({fmt_metric('BounceRates', quick.numeric['BounceRates']['mean'])}) but the second-highest mean "
                    f"exit rate ({fmt_metric('ExitRates', quick.numeric['ExitRates']['mean'])}, "
                    f"{fmt_ratio(quick.numeric['ExitRates']['mean'] / overall_exit)} overall), alongside the highest "
                    f"mean SpecialDay value ({fmt_metric('SpecialDay', quick.numeric['SpecialDay']['mean'])}).",
                    f"<strong>{engaged.label} vs {high_value.label}:</strong> slightly higher mean bounce "
                    f"({fmt_metric('BounceRates', engaged.numeric['BounceRates']['mean'])} vs "
                    f"{fmt_metric('BounceRates', high_value.numeric['BounceRates']['mean'])}) and exit "
                    f"({fmt_metric('ExitRates', engaged.numeric['ExitRates']['mean'])} vs "
                    f"{fmt_metric('ExitRates', high_value.numeric['ExitRates']['mean'])}), yet both sit well below "
                    f"the overall means ({fmt_metric('BounceRates', overall_bounce)} bounce, "
                    f"{fmt_metric('ExitRates', overall_exit)} exit).",
                    f"<strong>{light.label} look ordinary on friction:</strong> bounce "
                    f"{fmt_metric('BounceRates', light.numeric['BounceRates']['mean'])} and exit "
                    f"{fmt_metric('ExitRates', light.numeric['ExitRates']['mean'])} are near the overall means — "
                    "their distinguishing signal is light administrative/informational activity at large scale, "
                    "not exit behaviour.",
                    "<strong>Descriptive only:</strong> these differences describe training sessions and do not "
                    "establish why a session ends.",
                ],
            )
        )

    # ------------------------------------------------------------------
    # Visitor-type differences
    # ------------------------------------------------------------------
    c.section(
        "Visitor behaviour",
        "New, returning and other visitors across segments",
        "Shares are computed within each segment from saved profile counts; the top bar is the overall benchmark "
        "for all sessions.",
    )
    new_shares = [(s.segment_id, category_share(s, "VisitorType", "New_Visitor")) for s in segments]
    returning_shares = [(s.segment_id, category_share(s, "VisitorType", "Returning_Visitor")) for s in segments]
    other_shares = [(s.segment_id, category_share(s, "VisitorType", "Other")) for s in segments]
    weekend_shares = [(s.segment_id, category_share(s, "Weekend", "True")) for s in segments]
    new_hi, _ = _extreme(new_shares)
    new_lo, _ = _extreme(new_shares, largest=False)
    ret_hi, _ = _extreme(returning_shares)
    ret_lo, _ = _extreme(returning_shares, largest=False)
    other_hi, _ = _extreme(other_shares)
    other_lo, _ = _extreme(other_shares, largest=False)
    weekend_hi, _ = _extreme(weekend_shares)
    weekend_lo, _ = _extreme(weekend_shares, largest=False)

    left, right = st.columns([1.35, 1], gap="medium")
    with left:
        with c.card(
            "Visitor mix",
            title="Visitor type by segment (share of sessions)",
            subtitle="100% stacked within each segment; the top bar is the overall benchmark.",
            foot=f"New-visitor share ranges from <strong>{fmt_pct(category_share(by_id[new_lo], 'VisitorType', 'New_Visitor'))}</strong> "
            f"({by_id[new_lo].label}) to <strong>{fmt_pct(category_share(by_id[new_hi], 'VisitorType', 'New_Visitor'))}</strong> "
            f"({by_id[new_hi].label}), against {fmt_pct(overall_category_share(data, 'VisitorType', 'New_Visitor'))} overall.",
        ):
            c.plot(charts.visitor_type_mix(data), key="behaviour_visitor_mix")
    with right:
        st.html(
            c.insight_panel(
                "Visitor mix",
                "What differs by visitor type",
                [
                    f"<strong>{by_id[new_hi].label} have the largest new-visitor share "
                    f"({fmt_pct(category_share(by_id[new_hi], 'VisitorType', 'New_Visitor'))})</strong> vs "
                    f"{fmt_pct(overall_category_share(data, 'VisitorType', 'New_Visitor'))} overall and "
                    f"{fmt_pct(category_share(by_id[new_lo], 'VisitorType', 'New_Visitor'))} in "
                    f"{by_id[new_lo].label}.",
                    f"<strong>Returning visitors dominate every segment</strong> — from "
                    f"{fmt_pct(category_share(by_id[ret_lo], 'VisitorType', 'Returning_Visitor'))} in "
                    f"{by_id[ret_lo].label} to "
                    f"{fmt_pct(category_share(by_id[ret_hi], 'VisitorType', 'Returning_Visitor'))} in "
                    f"{by_id[ret_hi].label}.",
                    f"<strong>Other visitor types are rare</strong> across segments "
                    f"({fmt_pct(category_share(by_id[other_lo], 'VisitorType', 'Other'))}–"
                    f"{fmt_pct(category_share(by_id[other_hi], 'VisitorType', 'Other'))}; "
                    f"{fmt_pct(overall_category_share(data, 'VisitorType', 'Other'))} overall).",
                    f"<strong>Weekend visits are fairly even</strong> ("
                    f"{fmt_pct(category_share(by_id[weekend_lo], 'Weekend', 'True'))}–"
                    f"{fmt_pct(category_share(by_id[weekend_hi], 'Weekend', 'True'))} by segment vs "
                    f"{fmt_pct(data.overall['categorical']['Weekend']['True']['share'])} overall), so visitor-type "
                    "mix is the sharper categorical difference.",
                    "<strong>Visitor type is profiling only.</strong> It is not a KMeans input; these mixes describe "
                    "who sits in each behavioural segment, not what drives purchases.",
                ],
            )
        )
