"""Landing: product entry experience for the public demo."""

from __future__ import annotations

import streamlit as st

from .. import components as c
from ..content import PAGE_BY_KEY
from ..data import AppData, peak_silhouette, selected_silhouette
from ..formatting import fmt_int, fmt_pct
from ..theme import ACCENT, AMBER, LAVENDER, MINT

NAV_KEY = "vl_nav"


def _set_nav(page_key: str) -> None:
    # on_click callbacks run before widgets are instantiated on the rerun,
    # so this can safely steer the sidebar radio on the next script pass.
    st.session_state[NAV_KEY] = page_key


def render(data: AppData) -> None:
    page = PAGE_BY_KEY["Landing"]
    summary = data.summary
    segments = list(data.segments)
    largest = max(segments, key=lambda s: s.sessions)
    highest = max(segments, key=lambda s: s.purchase_rate)
    best_k, best_silhouette = peak_silhouette(data)
    chosen_silhouette = selected_silhouette(data)

    st.html(
        '<section class="vl-landing-hero">'
        '<div class="vl-landing-badges">'
        '<span class="vl-demo-badge">Public Demo</span>'
        '<span class="vl-landing-badge-soft">UCI dataset 468 · CC BY 4.0</span>'
        "</div>"
        '<div class="vl-eyebrow">VisitorLens</div>'
        '<h1 class="vl-landing-title">Understand Every Visit.<br>Discover What Drives Conversion.</h1>'
        '<p class="vl-landing-sub">VisitorLens helps businesses understand browsing '
        "behaviour, explore visitor segments, and analyse patterns associated with "
        "purchasing — in a fast, interactive workspace built for product and analytics teams.</p>"
        '<div class="vl-landing-points">'
        '<span>Segment exploration</span><span>Behaviour analysis</span><span>Session simulator</span>'
        "</div>"
        "</section>"
    )

    left, right = st.columns([1, 1], gap="medium")
    with left:
        st.button(
            "Explore Dashboard",
            key="vl_landing_explore_dashboard",
            type="primary",
            width="stretch",
            on_click=_set_nav,
            args=("Overview",),
        )
    with right:
        st.button(
            "Explore Segments",
            key="vl_landing_explore_segments",
            width="stretch",
            on_click=_set_nav,
            args=("Segment Explorer",),
        )

    c.kpi_grid(
        [
            {
                "label": "UCI sessions analysed",
                "value": fmt_int(summary["sessions"]),
                "detail": f"<strong>{fmt_int(summary['buyers'])}</strong> buyer sessions in the public demo dataset.",
                "accent": ACCENT,
            },
            {
                "label": "Observed purchase rate",
                "value": fmt_pct(summary["purchase_rate"]),
                "detail": "Descriptive UCI outcome rate — not a prediction for an individual visit.",
                "accent": MINT,
            },
            {
                "label": "Behavioural segments",
                "value": str(len(segments)),
                "detail": f"Public KMeans fixed at k=7 · selected silhouette {chosen_silhouette:.3f}.",
                "accent": LAVENDER,
            },
            {
                "label": "Highest observed rate",
                "value": fmt_pct(highest.purchase_rate),
                "detail": f"<strong>{highest.label}</strong> · {fmt_int(highest.sessions)} sessions.",
                "accent": AMBER,
            },
        ],
        columns=4,
    )

    c.section(
        "What you can do",
        "Explore behaviour like a product, not a notebook",
        "Start from the dashboard for the big picture, drill into segments to compare behaviour, "
        "then simulate a session to see where it sits.",
    )
    features = [
        (
            "01 · Overview Dashboard",
            "Business snapshot",
            "Headline KPIs, segment mix, observed purchase-rate patterns, and the behavioural baseline in one view.",
        ),
        (
            "02 · Segment Explorer",
            "Compare visitor groups",
            "Seven evidence-based segment profiles with shares, observed rates, visitor mix, and metric comparisons.",
        ),
        (
            "03 · Behaviour Analysis",
            "Find the patterns",
            "Grouped analysis across engagement, browsing depth, session quality, PageValues, and visitor behaviour.",
        ),
        (
            "04 · Session Explorer",
            "Try a visit",
            "Enter ten browsing behaviours and see the nearest segment, runner-up, distances, and why it fits — without any purchase prediction.",
        ),
    ]
    cards = "".join(
        '<article class="vl-feature-card">'
        f'<div class="vl-feature-kicker">{c.esc(kicker)}</div>'
        f'<h3 class="vl-feature-title">{c.esc(title)}</h3>'
        f'<p class="vl-feature-text">{c.esc(text)}</p>'
        "</article>"
        for kicker, title, text in features
    )
    st.html(f'<div class="vl-feature-grid">{cards}</div>')

    left, right = st.columns([1.25, 1], gap="medium")
    with left:
        steps = c.kv_list(
            [
                ("1 · Describe a visit", "Ten numeric browsing behaviours: pages, time, bounce/exit, PageValues, SpecialDay."),
                ("2 · Standardise", "Seven skewed fields are log-transformed; all ten use the saved UCI scaler."),
                ("3 · Compare centroids", "Euclidean distance to seven frozen segment centroids — similarity only, never a purchase probability."),
            ]
        )
        st.html(
            c.panel(
                "How it works",
                "From browsing signals to a segment",
                f'<p class="vl-panel-text">{steps}</p>',
                sub="Revenue is used only to order segments and describe historical UCI outcomes.",
                tight=True,
            )
        )
    with right:
        dataset_kv = c.kv_list(
            [
                ("Dataset", "UCI Online Shoppers Purchasing Intention (468)"),
                ("Licence", "CC BY 4.0 · DOI 10.24432/C5F88Q"),
                ("Sessions", f"{fmt_int(summary['sessions'])} UCI sessions"),
                ("Model", "KMeans k=7 (fixed) · diagnostic best k=3"),
                ("Largest segment", f"{largest.label} · {fmt_pct(largest.share)}"),
            ]
        )
        st.html(
            c.panel(
                "Public demo data",
                "Open, attributed, reproducible",
                f'<p class="vl-panel-text">{dataset_kv}</p>'
                '<p class="vl-panel-text">Sakar, C. &amp; Kastro, Y. (2018). UCI Machine Learning Repository.</p>',
                tight=True,
            )
        )

    st.html(
        c.callout(
            "Descriptive by design",
            "VisitorLens shows <strong>observed</strong> UCI purchase rates and nearest-centroid similarity. "
            "It does not predict whether any individual session will buy, and segment labels are exploratory "
            "shorthand — not definitive personas.",
            icon="i",
        )
    )
