"""Narrative copy and navigation definitions for the public-demo UI.

Segment descriptions are generated from the saved UCI profile numbers so the
language matches the independently fitted public-demo artifacts. They describe
observed behavioural groups; they never claim fixed personas or causal effects.
"""

from __future__ import annotations

from typing import Any

from .formatting import (
    fmt_duration,
    fmt_metric,
    fmt_pct,
    fmt_ratio,
)

PAGE_DEFINITIONS: tuple[dict[str, str], ...] = (
    {
        "key": "Landing",
        "slug": "landing",
        "kicker": "Product overview",
        "title": "Understand Every Visit. Discover What Drives Conversion.",
        "nav_note": "Start here",
    },
    {
        "key": "Overview",
        "slug": "overview",
        "kicker": "Executive overview",
        "title": "The behavioural landscape",
        "nav_note": "Landscape & headline KPIs",
    },
    {
        "key": "Segment Explorer",
        "slug": "segment-explorer",
        "kicker": "Segment explorer",
        "title": "Inside each behavioural segment",
        "nav_note": "Seven segments in detail",
    },
    {
        "key": "Behaviour Analysis",
        "slug": "behaviour-analysis",
        "kicker": "Behaviour analysis",
        "title": "What separates the segments",
        "nav_note": "Engagement, value & friction",
    },
    {
        "key": "Session Explorer",
        "slug": "session-explorer",
        "kicker": "Session explorer",
        "title": "Where does a session sit?",
        "nav_note": "Nearest-centroid inspection",
    },
    {
        "key": "Methodology",
        "slug": "methodology",
        "kicker": "Methodology",
        "title": "How VisitorLens works",
        "nav_note": "Pipeline, validation & limits",
    },
)

PAGE_BY_KEY = {page["key"]: page for page in PAGE_DEFINITIONS}
PAGE_BY_SLUG = {page["slug"]: page for page in PAGE_DEFINITIONS}
PAGE_KEYS = tuple(page["key"] for page in PAGE_DEFINITIONS)

SEGMENT_TAGS: dict[int, tuple[str, ...]] = {
    0: ("Highest bounce & exit rates", "Lowest observed purchase rate"),
    1: ("Highest SpecialDay mean", "Moderate product browsing"),
    2: ("Largest segment", "Minimal admin & info activity"),
    3: ("Administrative-heavy", "Highest new-visitor share"),
    4: ("Informational browsing", "Higher observed rate"),
    5: ("Deepest product engagement", "Highest admin & info activity"),
    6: ("Highest PageValues", "Highest observed purchase rate"),
}


def _mean(segment: Any, feature: str) -> float:
    return float(segment.numeric[feature]["mean"])


def _median(segment: Any, feature: str) -> float:
    return float(segment.numeric[feature]["median"])


def _overall_mean(overall: dict[str, Any], feature: str) -> float:
    return float(overall["numeric"][feature]["mean"])


def _level_share(segment: Any, feature: str, level: str) -> float:
    return float(segment.categorical[feature].get(level, {}).get("share", 0.0))


def segment_description(segment: Any, overall: dict[str, Any]) -> str:
    """Return an evidence-grounded description built from the profile numbers."""

    sid = int(segment.segment_id)
    label = segment.label
    rate = fmt_pct(segment.purchase_rate)
    mean_pr = fmt_metric("ProductRelated", _mean(segment, "ProductRelated"))
    mean_pr_time = fmt_duration(_mean(segment, "ProductRelated_Duration"))
    mean_pv = fmt_metric("PageValues", _mean(segment, "PageValues"))
    mean_admin = fmt_metric("Administrative", _mean(segment, "Administrative"))
    overall_admin = fmt_metric(
        "Administrative", _overall_mean(overall, "Administrative")
    )

    if sid == 0:
        return (
            f"Sessions in this group carry the highest average exit friction: mean "
            f"BounceRates {fmt_metric('BounceRates', _mean(segment, 'BounceRates'))} "
            f"and ExitRates {fmt_metric('ExitRates', _mean(segment, 'ExitRates'))}. "
            f"Product browsing is modest (mean {mean_pr} product pages) and PageValues "
            f"are mostly absent (mean {mean_pv}). The observed purchase rate is {rate}."
        )
    if sid == 1:
        return (
            f"Special-day-tilted browsing: mean SpecialDay "
            f"{fmt_metric('SpecialDay', _mean(segment, 'SpecialDay'))} versus "
            f"{fmt_metric('SpecialDay', _overall_mean(overall, 'SpecialDay'))} overall, "
            f"with a mean of {mean_pr} product pages and {mean_pr_time} of product "
            f"browsing. Observed purchase rate is {rate}."
        )
    if sid == 2:
        return (
            f"The largest segment at {fmt_pct(segment.share)} of sessions. Product "
            f"browsing is light-to-moderate (mean {mean_pr} pages; {mean_pr_time}) "
            f"while administrative and informational activity are minimal and mean "
            f"PageValues is {mean_pv}. Observed purchase rate is {rate}."
        )
    if sid == 3:
        return (
            f"Administrative-heavy product browsing: mean {mean_admin} administrative "
            f"pages versus {overall_admin} overall, a mean of {mean_pr} product pages "
            f"and {mean_pr_time} of product browsing, with minimal informational "
            f"activity. It also has the largest new-visitor share "
            f"({fmt_pct(_level_share(segment, 'VisitorType', 'New_Visitor'))}). "
            f"Observed purchase rate is {rate}."
        )
    if sid == 4:
        return (
            f"Informational browsing alongside products: mean "
            f"{fmt_metric('Informational', _mean(segment, 'Informational'))} "
            f"informational pages and "
            f"{fmt_duration(_mean(segment, 'Informational_Duration'))} of information "
            f"browsing, plus {mean_pr} product pages. Mean PageValues is {mean_pv}; "
            f"observed purchase rate is {rate}."
        )
    if sid == 5:
        return (
            f"Deep, broad engagement: means of {mean_pr} product pages, "
            f"{mean_pr_time} of product browsing, {mean_admin} administrative pages "
            f"and {fmt_metric('Informational', _mean(segment, 'Informational'))} "
            f"informational pages, with PageValues of {mean_pv}. Observed purchase "
            f"rate is {rate} ({fmt_ratio(segment.lift)} the overall rate)."
        )
    if sid == 6:
        return (
            f"Highest PageValues (mean {mean_pv}; median "
            f"{fmt_metric('PageValues', _median(segment, 'PageValues'))}) alongside a "
            f"mean of {mean_pr} product pages and a new-visitor share of "
            f"{fmt_pct(_level_share(segment, 'VisitorType', 'New_Visitor'))}. The "
            f"observed purchase rate is {rate} — descriptive of UCI sessions, not a "
            f"probability for any single visit."
        )
    return (
        f"{label}: {fmt_int_safe(segment.sessions)} sessions "
        f"({fmt_pct(segment.share)}), observed purchase rate {rate}."
    )


def fmt_int_safe(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "—"


def segment_tags(segment: Any) -> tuple[str, ...]:
    return SEGMENT_TAGS.get(int(segment.segment_id), ("Exploratory segment",))
