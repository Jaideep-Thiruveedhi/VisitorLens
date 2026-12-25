"""VisitorLens public demo — behavioural segmentation workspace.

Run locally with::

    streamlit run app.py

The app loads the seven frozen UCI demo artifacts from
``models/public_demo/`` (override with ``VISITORLENS_MODELS_DIR``) and never
trains, refits or updates any estimator. If the artifacts are missing or
inconsistent, a setup screen explains how to rebuild them from the included
UCI dataset instead of fitting a replacement model.
"""

from __future__ import annotations

import os

import streamlit as st

from src.artifacts import ArtifactError
from ui import components as c
from ui.content import PAGE_BY_KEY, PAGE_KEYS
from ui.data import AppData, load_app_data, resolve_models_dir
from ui.formatting import fmt_int, fmt_pct, fmt_timestamp
from ui.theme import inject_theme_css, segment_color
from ui.views import behaviour, landing, methodology, overview, segments, session

APP_TITLE = "VisitorLens · Public Demo — UCI Online Shoppers"
NAV_KEY = "vl_nav"
BRAND_MARK = (
    '<div class="vl-brand-mark" aria-hidden="true">'
    '<span class="vl-mark-lens"></span>'
    "</div>"
)


def _sidebar_brand() -> None:
    st.sidebar.html(
        '<div class="vl-brand">'
        f"{BRAND_MARK}"
        "<div>"
        '<div class="vl-brand-name">Visitor<span>Lens</span></div>'
        '<div class="vl-brand-tag">Public demo · UCI dataset 468</div>'
        "</div>"
        "</div>"
    )


def _sidebar_nav() -> str:
    st.sidebar.html('<div class="vl-side-label">Workspace</div>')
    if NAV_KEY not in st.session_state:
        st.session_state[NAV_KEY] = PAGE_KEYS[0]
    return st.sidebar.radio(
        "Section",
        options=list(PAGE_KEYS),
        key=NAV_KEY,
        label_visibility="collapsed",
    )


def _sidebar_snapshot(data: AppData) -> None:
    summary = data.summary
    st.sidebar.html(
        '<div class="vl-side-card">'
        '<div class="vl-side-card-label">Public demo snapshot</div>'
        f'<div class="vl-side-row"><span>UCI sessions</span><strong>{fmt_int(summary["sessions"])}</strong></div>'
        f'<div class="vl-side-row"><span>Buyer sessions</span><strong>{fmt_int(summary["buyers"])}</strong></div>'
        f'<div class="vl-side-row"><span>Observed rate</span><strong>{fmt_pct(summary["purchase_rate"])}</strong></div>'
        f'<div class="vl-side-row"><span>Segments</span><strong>{len(data.segments)} · k={len(data.segments)}</strong></div>'
        '<div class="vl-side-rule"></div>'
        f'<div class="vl-side-row"><span>Artifacts built</span><strong>{fmt_timestamp(data.generated_at).split(" · ")[0]}</strong></div>'
        "</div>"
        '<div style="margin-top:0.85rem">'
        '<span class="vl-privacy">Public Demo — UCI · read-only runtime</span>'
        "</div>"
        '<div class="vl-side-foot">Interactive nearest-centroid lookup, never a purchase prediction. '
        "All statistics come from the included UCI demo dataset and its separately fitted public artifacts.</div>"
    )


def _sidebar_footer() -> None:
    st.sidebar.html(
        '<div class="vl-side-foot" style="margin-top:1.1rem">'
        "VisitorLens · public-demo behavioural analytics<br>"
        "KMeans (k=7) on ten standardised UCI behavioural features<br>"
        "Observed rates describe UCI demo sessions only."
        "</div>"
    )


def _render_sidebar_failure(message: str) -> None:
    st.sidebar.html(
        '<div class="vl-setup-side"><strong>Setup required.</strong><br>'
        f"{c.esc(message)}</div>"
        '<div class="vl-side-foot">Build the public-demo artifacts with the commands on this page, then reload. '
        "The UCI CSV is included under a CC BY 4.0 licence.</div>"
    )


def _render_setup_screen(message: str) -> None:
    models_dir = resolve_models_dir()
    override = os.environ.get("VISITORLENS_MODELS_DIR", "").strip()
    c.page_header(
        "Setup required",
        "VisitorLens needs its frozen artifacts",
        "The workspace could not load a complete, consistent set of saved artifacts. VisitorLens never "
        "trains a replacement model at startup — build the public-demo artifacts once from the included "
        "UCI dataset, then reload this page.",
        chips=[
            {"html": "No estimator was fitted", "tone": "is-accent"},
            {"html": "Public Demo — UCI Online Shoppers Purchasing Intention Dataset"},
        ],
    )
    st.html(
        c.callout(
            "What happened",
            f"<strong>{c.esc(message)}</strong>",
            tone="is-danger",
            icon="!",
        )
    )
    with c.card(
        "Recovery steps",
        kicker="Local setup",
        title="Build the artifacts, then reload",
        subtitle="Run these commands from the project root. The build script derives the scaler, KMeans model, "
        "profiles, mapping and diagnostics independently from the included UCI CSV and verifies invariants.",
        foot="Artifacts are written to <span class='vl-code'>models/public_demo/</span> unless "
        "<span class='vl-code'>--models-dir</span> is supplied.",
    ):
        st.html(
            '<span class="vl-command">python scripts/build_artifacts.py</span>'
            '<span class="vl-command">python scripts/verify_reproduction.py</span>'
            '<span class="vl-command">streamlit run app.py</span>'
        )
    detail_rows = c.kv_list(
        [
            ("Artifacts directory", f"<span class='vl-code'>{c.esc(models_dir)}</span>"),
            (
                "Override in use",
                f"<span class='vl-code'>VISITORLENS_MODELS_DIR</span> = <span class='vl-code'>{c.esc(override)}</span>"
                if override
                else "Not set (using the default <span class='vl-code'>models/public_demo/</span> directory)",
            ),
            (
                "Required files",
                "<span class='vl-code'>artifact_metadata.json</span> · "
                "<span class='vl-code'>diagnostics.json</span> · "
                "<span class='vl-code'>feature_schema.json</span> · "
                "<span class='vl-code'>kmeans.joblib</span> · "
                "<span class='vl-code'>scaler.joblib</span> · "
                "<span class='vl-code'>segment_mapping.json</span> · "
                "<span class='vl-code'>segment_profiles.json</span>",
            ),
        ]
    )
    st.html(
        c.panel(
            "Diagnostics",
            "Configuration",
            detail_rows,
            sub="The setup screen is generated only from local artifact-loading diagnostics.",
            tight=True,
        )
    )


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="auto",
    )
    inject_theme_css()
    _sidebar_brand()
    nav = _sidebar_nav()

    try:
        data = load_app_data()
    except ArtifactError as exc:
        _render_sidebar_failure(str(exc))
        _sidebar_footer()
        _render_setup_screen(str(exc))
        return
    except Exception as exc:  # pragma: no cover - defensive guard for unexpected load failures
        message = f"Unexpected error while loading artifacts: {exc}"
        _render_sidebar_failure(message)
        _sidebar_footer()
        _render_setup_screen(message)
        return

    _sidebar_snapshot(data)
    _sidebar_footer()

    page = PAGE_BY_KEY[nav]
    renderers = {
        "landing": landing.render,
        "overview": overview.render,
        "segment-explorer": segments.render,
        "behaviour-analysis": behaviour.render,
        "session-explorer": session.render,
        "methodology": methodology.render,
    }
    renderers[page["slug"]](data)


main()
