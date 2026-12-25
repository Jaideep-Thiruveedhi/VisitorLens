"""Session Explorer: validated nearest-centroid lookup with the frozen model."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.config import COUNT_FEATURES, NUMERIC_FEATURES
from src.preprocessing import ValidationError, validate_session_input
from src.segmentation import assign_session

from .. import charts
from .. import components as c
from ..content import PAGE_BY_KEY, segment_description
from ..demo import DEMO_ATTRIBUTION, DEMO_USAGE_NOTE, demo_session_by_key, safe_demo_sessions
from ..data import (
    SESSION_PRESETS,
    AppData,
    category_share,
    overall_category_share,
    preset_session,
    segment_by_id,
    transform_trace,
)
from ..formatting import (
    METRIC_META,
    fmt_input_value,
    fmt_int,
    fmt_metric,
    fmt_pct,
    fmt_ratio,
    fmt_timestamp,
)
from ..theme import LAVENDER, MINT, segment_color

INPUTS_KEY = "vl_session_inputs"
VERSION_KEY = "vl_session_version"
RESULT_KEY = "vl_session_result"
ERRORS_KEY = "vl_session_errors"
PRESET_NOTE_KEY = "vl_session_preset_note"
FORM_KEY = "vl_session_form"
DEMO_KEY = "vl_demo_session"
DEMO_LOAD_KEY = "vl_demo_load"

FIELD_LABELS: dict[str, str] = {
    "Administrative": "Administrative pages",
    "Administrative_Duration": "Administrative time (s)",
    "Informational": "Informational pages",
    "Informational_Duration": "Informational time (s)",
    "ProductRelated": "Product pages",
    "ProductRelated_Duration": "Product browsing time (s)",
    "BounceRates": "Bounce rate (fraction 0–1)",
    "ExitRates": "Exit rate (fraction 0–1)",
    "PageValues": "PageValues",
    "SpecialDay": "SpecialDay (0–1)",
}


def _field_step(feature: str) -> float:
    if feature in COUNT_FEATURES:
        return 1.0
    kind = METRIC_META[feature]["kind"]
    if kind == "rate":
        return 0.01
    if kind == "index":
        return 0.05
    if kind == "value":
        return 1.0
    if feature in ("Administrative_Duration", "Informational_Duration"):
        return 5.0
    return 30.0


def _field_format(feature: str) -> str:
    if feature in COUNT_FEATURES:
        return "%d"
    if METRIC_META[feature]["kind"] == "rate":
        return "%.3f"
    if METRIC_META[feature]["kind"] == "index":
        return "%.2f"
    return "%.2f"


def _field_help(data: AppData, feature: str) -> str:
    meta = METRIC_META[feature]
    observed = data.bundle.feature_schema["observed_ranges"].get(feature, {})
    low = float(observed.get("min", 0.0))
    high = float(observed.get("max", 0.0))
    if feature in COUNT_FEATURES:
        rule = "Whole number ≥ 0."
    elif "maximum" in data.bundle.feature_schema["input_rules"].get(feature, {}):
        rule = "Number between 0 and 1 (a fraction, not a percentage)."
    else:
        rule = "Number ≥ 0."
    return f"{meta['description']} {rule} Observed training range: {low:g}–{high:g}."


def _assign(data: AppData, raw_values: dict[str, Any]) -> dict[str, Any]:
    """Validate inputs and assign a segment with the frozen bundle (never fits)."""

    normalized = validate_session_input(raw_values)
    assignment = assign_session(normalized, data.bundle)
    return {"input": normalized, "assignment": assignment}


def _number_input(data: AppData, feature: str, value: Any, version: int) -> Any:
    rule = data.bundle.feature_schema["input_rules"][feature]
    is_count = rule["type"] == "integer"
    kwargs: dict[str, Any] = {
        "label": FIELD_LABELS[feature],
        "key": f"vl_input_{version}_{feature}",
        "help": _field_help(data, feature),
        "format": _field_format(feature),
        "label_visibility": "visible",
    }
    if is_count:
        kwargs.update(
            min_value=int(rule["minimum"]),
            step=1,
            value=int(value),
        )
    else:
        kwargs.update(
            min_value=float(rule["minimum"]),
            step=_field_step(feature),
            value=float(value),
        )
        if rule.get("maximum") is not None:
            kwargs["max_value"] = float(rule["maximum"])
    return st.number_input(**kwargs)


def _form_section(label: str) -> None:
    st.html(f'<div class="vl-form-section">{label}</div>')


def _latest_strip(data: AppData, result: dict[str, Any]) -> str:
    """Compact in-place confirmation of the latest assignment, shown above the form."""

    assignment = result["assignment"]
    nearest = segment_by_id(data, assignment.segment_id)
    runner = segment_by_id(data, assignment.runner_up_segment)
    color = segment_color(nearest.segment_id)
    return (
        '<div class="vl-latest">'
        '<span class="vl-latest-label">Latest assignment</span>'
        f'<span class="vl-seg" style="--seg-color:{color}">'
        '<span class="vl-seg-dot"></span>'
        f'<span class="vl-seg-id">{nearest.segment_id}</span><span>{c.esc(nearest.label)}</span></span>'
        f'<span class="vl-latest-meta">runner-up <strong>{runner.segment_id} · {c.esc(runner.label)}</strong> '
        f"(nearest centroid is {fmt_pct(assignment.relative_margin)} closer than the runner-up)</span>"
        '<a class="vl-latest-jump" href="#vl-assignment-result">Full result ↓</a>'
        "</div>"
    )


def _render_result(data: AppData, result: dict[str, Any]) -> None:
    assignment = result["assignment"]
    input_values: dict[str, Any] = result["input"]
    nearest = segment_by_id(data, assignment.segment_id)
    runner = segment_by_id(data, assignment.runner_up_segment)
    color = segment_color(nearest.segment_id)
    relative_margin_pct = float(assignment.relative_margin) * 100.0

    metrics = [
        {
            "lbl": "Nearest segment",
            "val": f"{nearest.segment_id} · {nearest.label}",
            "note": f"raw KMeans cluster {nearest.raw_cluster} → ordered segment {nearest.segment_id}",
        },
        {
            "lbl": "Centroid distance",
            "val": f"{assignment.closest_distance:.3f}",
            "note": "Euclidean, standardised feature space",
        },
        {
            "lbl": "Runner-up",
            "val": f"{runner.segment_id} · {runner.label}",
            "note": f"distance {assignment.runner_up_distance:.3f}",
        },
        {
            "lbl": "Relative margin",
            "val": f"{relative_margin_pct:.1f}%",
            "note": f"nearest centroid is {relative_margin_pct:.1f}% closer than the runner-up",
        },
        {
            "lbl": "Nearest segment observed rate",
            "val": fmt_pct(nearest.purchase_rate),
            "note": "historical training sessions — not this session's probability",
        },
        {
            "lbl": "Segment size",
            "val": fmt_int(nearest.sessions),
            "note": f"{fmt_pct(nearest.share)} of training sessions",
        },
    ]
    metric_html = "".join(
        '<div class="vl-result-metric">'
        f'<div class="lbl">{metric["lbl"]}</div>'
        f'<div class="val">{metric["val"]}</div>'
        f'<div class="note">{metric["note"]}</div>'
        "</div>"
        for metric in metrics
    )
    st.html(
        f'<section class="vl-result-hero" style="--seg-color:{color}">'
        '<div class="vl-result-top">'
        "<div>"
        '<div class="vl-result-kicker">Nearest segment · similarity lookup</div>'
        f'<h2 class="vl-result-title"><span class="seg-dot"></span>{nearest.label}</h2>'
        f'<p class="vl-result-sub">These inputs sit closest to the <strong>{nearest.label}</strong> centroid in '
        "standardised feature space. The runner-up is "
        f"<strong>{runner.label}</strong> (segment {runner.segment_id}), at distance "
        f"{assignment.runner_up_distance:.3f} versus {assignment.closest_distance:.3f} for the nearest centroid — "
        f"the nearest is {relative_margin_pct:.1f}% closer than the runner-up. This is a similarity lookup against "
        "historical training sessions — not a purchase prediction.</p>"
        "</div>"
        '<div class="vl-chip-row" style="margin-top:0.2rem">'
        f'<span class="vl-chip is-accent">Segment {nearest.segment_id}</span>'
        f'<span class="vl-chip">Raw cluster {nearest.raw_cluster}</span>'
        '<span class="vl-chip is-mint">Frozen artifacts · no retraining</span>'
        "</div>"
        "</div>"
        f'<div class="vl-result-metrics">{metric_html}</div>'
        "</section>"
    )

    st.html(
        c.callout(
            "What this result does not say",
            f"The <strong>{fmt_pct(nearest.purchase_rate)} observed purchase rate</strong> is the share of "
            f"historical training sessions in {nearest.label} that ended in a purchase. It is <strong>not a "
            "predicted probability</strong> for the session you entered. The centroid distance and relative margin "
            "(the distance gap as a share of the runner-up distance) are geometric summaries, not confidence scores, "
            "and the segment boundaries are soft.",
            tone="is-warning",
            icon="!",
        )
    )

    left, right = st.columns([1.3, 1], gap="medium")
    with left:
        with c.card(
            "Centroid distances",
            kicker="All seven segments",
            title="Distance to each segment centroid",
            subtitle="Euclidean distance after log1p and standardisation. The nearest bar uses the segment colour; "
            "the runner-up is translucent.",
            foot=f"Lower is closer. The runner-up centroid ({runner.label}) is at distance "
            f"{assignment.runner_up_distance:.3f}; the nearest centroid ({nearest.label}) is "
            f"<strong>{fmt_pct(assignment.relative_margin)}</strong> closer — the distance gap equals "
            f"{fmt_pct(assignment.relative_margin)} of the runner-up distance.",
        ):
            c.plot(charts.centroid_distance_bars(data, assignment), key="session_centroid_distances")

    with right:
        profile_rows = [
            (
                "Observed purchase rate",
                f"{fmt_pct(nearest.purchase_rate)} <span class='vl-note-inline'>(historical, descriptive)</span>",
            ),
            ("Mean PageValues", fmt_metric("PageValues", nearest.numeric["PageValues"]["mean"])),
            ("Mean product pages", fmt_metric("ProductRelated", nearest.numeric["ProductRelated"]["mean"])),
            (
                "Mean product browsing time",
                fmt_metric("ProductRelated_Duration", nearest.numeric["ProductRelated_Duration"]["mean"]),
            ),
            ("Mean bounce rate", fmt_metric("BounceRates", nearest.numeric["BounceRates"]["mean"])),
            ("Mean exit rate", fmt_metric("ExitRates", nearest.numeric["ExitRates"]["mean"])),
            ("New-visitor share", fmt_pct(category_share(nearest, "VisitorType", "New_Visitor"))),
            ("Training sessions", fmt_int(nearest.sessions)),
        ]
        st.html(
            c.panel(
                "Verified profile",
                f"Why {nearest.label}?",
                f'<p class="vl-panel-text">{segment_description(nearest, data.overall)}</p>'
                f'<div style="margin-top:0.85rem">{c.kv_list(profile_rows)}</div>',
                sub="Saved training profile of the nearest segment, shown as descriptive context for the assignment.",
                tight=True,
            )
        )

    comparison_rows: list[list[str]] = []
    for feature in NUMERIC_FEATURES:
        yours = float(input_values[feature])
        seg_median = float(nearest.numeric[feature]["median"])
        seg_mean = float(nearest.numeric[feature]["mean"])
        overall_median = float(data.overall["numeric"][feature]["median"])
        overall_mean = float(data.overall["numeric"][feature]["mean"])
        if yours > seg_median:
            reading = "Above segment median"
        elif yours < seg_median:
            reading = "Below segment median"
        else:
            reading = "At segment median"
        comparison_rows.append(
            [
                METRIC_META[feature]["label"],
                fmt_input_value(feature, yours),
                fmt_metric(feature, seg_median),
                fmt_metric(feature, seg_mean),
                fmt_metric(feature, overall_median),
                fmt_metric(feature, overall_mean),
                f'<span class="muted">{reading}</span>',
            ]
        )
    comparison = c.html_table(
        [
            "Input",
            "Your session",
            "Nearest median",
            "Nearest mean",
            "Overall median",
            "Overall mean",
            "Reading",
        ],
        comparison_rows,
        aligns=["l", "r", "r", "r", "r", "r", "l"],
        compact=True,
        note="Your inputs are shown as submitted. Nearest-segment and overall values are saved training summaries; "
        "the reading simply compares your input with the nearest segment's median.",
    )
    st.html(
        c.panel(
            "Inputs vs profile",
            "How your session compares",
            comparison,
            sub=f"Your ten inputs against the typical session in {nearest.label} and across all training sessions.",
            tight=True,
        )
    )

    trace_rows = [
        [
            f'<span class="vl-code">{row["feature"]}</span>',
            row["input"],
            row["transform"],
            row["after"],
            row["scaled"],
        ]
        for row in transform_trace(input_values, data.bundle)
    ]
    with st.expander("Show the saved preprocessing trace (log1p → StandardScaler)", expanded=False):
        st.html(
            c.html_table(
                ["Feature", "Submitted", "Transform", "After transform", "Standardised (z)"],
                trace_rows,
                aligns=["l", "r", "l", "r", "r"],
                compact=True,
                plain=True,
                note="Computed with the saved scaler and the project preprocessing helpers. No estimator was fitted "
                "or updated, and Revenue is not part of the input vector.",
            )
        )


def render(data: AppData) -> None:
    page = PAGE_BY_KEY["Session Explorer"]
    summary = data.summary

    if INPUTS_KEY not in st.session_state:
        st.session_state[INPUTS_KEY] = preset_session(data, None)
    if VERSION_KEY not in st.session_state:
        st.session_state[VERSION_KEY] = 0

    c.page_header(
        page["kicker"],
        page["title"],
        "Enter a hypothetical session's ten numeric features. VisitorLens validates the inputs, applies the saved "
        "preprocessing and returns the nearest segment centroid plus the runner-up — a similarity lookup using "
        "frozen artifacts, never a retrained model and never a purchase prediction.",
        chips=[
            {"html": "Saved log1p + StandardScaler", "tone": "is-accent"},
            {"html": "Saved KMeans · k=7 · n_init=10"},
            {"html": "Read-only inference · no retraining"},
            {"html": "No predicted purchase probability", "tone": "is-mint"},
        ],
    )

    st.html(
        c.callout(
            "How assignment works",
            "<strong>1.</strong> Validate the ten inputs against the saved feature schema. "
            "<strong>2.</strong> Apply log1p to seven skewed features, then standardise all ten with the saved "
            "StandardScaler. <strong>3.</strong> Compute Euclidean distance from the scaled session to each of the "
            "seven saved KMeans centroids. <strong>4.</strong> Map the closest raw cluster to an ordered segment "
            "(0–6) using the frozen mapping. Revenue is never an input and is never predicted.",
            icon="i",
        )
    )

    # A compact confirmation strip lives just above the presets and form. When
    # a preset is clicked (or the form is submitted) it is refilled in place in
    # the same run, so the result is visible without scrolling - including on a
    # narrow mobile screen where the preset buttons stack vertically.
    latest_slot = st.empty()
    if st.session_state.get(RESULT_KEY) is not None:
        latest_slot.html(_latest_strip(data, st.session_state[RESULT_KEY]))

    # ------------------------------------------------------------------
    # Example presets
    # ------------------------------------------------------------------
    st.html('<div class="vl-form-section" style="margin-top:0.35rem">Example sessions — rounded from saved segment medians</div>')
    preset_cols = st.columns(len(SESSION_PRESETS), gap="small")
    clicked: dict[str, Any] | None = None
    for column, preset in zip(preset_cols, SESSION_PRESETS):
        with column:
            if st.button(
                preset["label"],
                key=f"vl_preset_{preset['key']}",
                help=preset["description"],
                width="stretch",
            ):
                clicked = preset

    # ------------------------------------------------------------------
    # Optional example UCI sessions from the public dataset
    # ------------------------------------------------------------------
    demo_sessions = safe_demo_sessions()
    demo_clicked: dict[str, Any] | None = None
    if demo_sessions:
        st.html(
            '<div class="vl-form-section" style="margin-top:0.6rem">Example UCI sessions — Online Shoppers '
            "(CC BY 4.0) · form examples only</div>"
        )
        demo_cols = st.columns([3.2, 1.15], gap="small")
        with demo_cols[0]:
            demo_key = st.selectbox(
                "UCI demo session",
                options=[session["key"] for session in demo_sessions],
                format_func=lambda key: str(
                    (demo_session_by_key(demo_sessions, key) or {}).get("label", key)
                ),
                key=DEMO_KEY,
                label_visibility="collapsed",
                help=f"{DEMO_ATTRIBUTION}. {DEMO_USAGE_NOTE}",
            )
        with demo_cols[1]:
            if st.button(
                "Load demo session",
                key=DEMO_LOAD_KEY,
                width="stretch",
                help=f"{DEMO_ATTRIBUTION}. {DEMO_USAGE_NOTE}",
            ):
                demo_clicked = demo_session_by_key(demo_sessions, demo_key)
        selected_demo = demo_session_by_key(demo_sessions, demo_key) or demo_sessions[0]
        st.html(
            '<div class="vl-note-inline" style="margin:-0.35rem 0 0.55rem 0.1rem">'
            f"{c.esc(selected_demo['description'])} {c.esc(DEMO_ATTRIBUTION)}. "
            f"{c.esc(DEMO_USAGE_NOTE)}</div>"
        )

    version = int(st.session_state[VERSION_KEY])
    inputs = st.session_state[INPUTS_KEY]
    if clicked is not None:
        inputs = preset_session(data, clicked["segment_id"])
        st.session_state[INPUTS_KEY] = inputs
        version += 1
        st.session_state[VERSION_KEY] = version
        try:
            st.session_state[RESULT_KEY] = _assign(data, inputs)
            st.session_state[ERRORS_KEY] = []
            st.session_state[PRESET_NOTE_KEY] = (
                f"Preset applied: {clicked['label']} — {clicked['description']}"
            )
        except ValidationError as exc:
            st.session_state[RESULT_KEY] = None
            st.session_state[ERRORS_KEY] = list(exc.errors)
            st.session_state[PRESET_NOTE_KEY] = ""
    elif demo_clicked is not None:
        inputs = dict(demo_clicked["features"])
        st.session_state[INPUTS_KEY] = inputs
        version += 1
        st.session_state[VERSION_KEY] = version
        context = demo_clicked.get("context", {})
        context_note = ""
        if context:
            visitor = str(context.get("VisitorType", "")).replace("_", " ").lower()
            day_type = "weekend" if context.get("Weekend") else "weekday"
            context_note = (
                f" UCI row context (not a model input): {context.get('Month', '—')} · "
                f"{visitor or 'unknown visitor type'} · {day_type}."
            )
        try:
            st.session_state[RESULT_KEY] = _assign(data, inputs)
            st.session_state[ERRORS_KEY] = []
            st.session_state[PRESET_NOTE_KEY] = (
                f"UCI demo session loaded: {demo_clicked['label']} (CSV row index {demo_clicked['row_index']}). "
                "CC BY 4.0 example inputs — loading fills the form only and does not change saved profiles."
                + context_note
            )
        except ValidationError as exc:
            st.session_state[RESULT_KEY] = None
            st.session_state[ERRORS_KEY] = list(exc.errors)
            st.session_state[PRESET_NOTE_KEY] = ""

    # ------------------------------------------------------------------
    # Input form
    # ------------------------------------------------------------------
    with st.container(border=True):
        st.html(
            '<div class="vl-card-head">'
            '<div class="vl-card-kicker">Session inputs</div>'
            '<div class="vl-card-title-row"><h3 class="vl-card-title">Describe one hypothetical session</h3></div>'
            '<p class="vl-card-sub">Ten numeric features only. Each field shows the observed training range and '
            "validation rule in its tooltip. Nothing is fitted or updated.</p>"
            "</div>"
        )
        with st.form(FORM_KEY, border=False, clear_on_submit=False):
            values: dict[str, Any] = {}
            _form_section("Navigation activity")
            row = st.columns(4, gap="small")
            with row[0]:
                values["Administrative"] = _number_input(data, "Administrative", inputs["Administrative"], version)
            with row[1]:
                values["Administrative_Duration"] = _number_input(
                    data, "Administrative_Duration", inputs["Administrative_Duration"], version
                )
            with row[2]:
                values["Informational"] = _number_input(data, "Informational", inputs["Informational"], version)
            with row[3]:
                values["Informational_Duration"] = _number_input(
                    data, "Informational_Duration", inputs["Informational_Duration"], version
                )

            _form_section("Product engagement & value")
            row = st.columns(4, gap="small")
            with row[0]:
                values["ProductRelated"] = _number_input(data, "ProductRelated", inputs["ProductRelated"], version)
            with row[1]:
                values["ProductRelated_Duration"] = _number_input(
                    data, "ProductRelated_Duration", inputs["ProductRelated_Duration"], version
                )
            with row[2]:
                values["PageValues"] = _number_input(data, "PageValues", inputs["PageValues"], version)
            with row[3]:
                values["SpecialDay"] = _number_input(data, "SpecialDay", inputs["SpecialDay"], version)

            _form_section("Exit behaviour")
            row = st.columns(4, gap="small")
            with row[0]:
                values["BounceRates"] = _number_input(data, "BounceRates", inputs["BounceRates"], version)
            with row[1]:
                values["ExitRates"] = _number_input(data, "ExitRates", inputs["ExitRates"], version)
            with row[2]:
                st.html(
                    '<div class="vl-note-inline" style="padding-top:1.85rem">BounceRates and ExitRates are page '
                    "averages summarised per session. Enter fractions: <strong>0.03 = 3%</strong>.</div>"
                )

            st.html('<div style="height:0.15rem"></div>')
            submit_cols = st.columns([1.1, 3.2], gap="medium")
            with submit_cols[0]:
                submitted = st.form_submit_button("Find nearest segment", type="primary", width="stretch")
            with submit_cols[1]:
                st.html(
                    '<div class="vl-note-inline" style="padding-top:0.72rem">Uses the saved log1p → '
                    "StandardScaler → KMeans pipeline in read-only mode. The result is a nearest-centroid lookup, "
                    "not a purchase probability.</div>"
                )

    if submitted:
        try:
            st.session_state[RESULT_KEY] = _assign(data, values)
            st.session_state[ERRORS_KEY] = []
            st.session_state[PRESET_NOTE_KEY] = ""
        except ValidationError as exc:
            st.session_state[RESULT_KEY] = None
            st.session_state[ERRORS_KEY] = list(exc.errors)
            st.session_state[PRESET_NOTE_KEY] = ""

    errors = st.session_state.get(ERRORS_KEY) or []
    latest = st.session_state.get(RESULT_KEY)
    if latest is not None:
        latest_slot.html(_latest_strip(data, latest))
    elif errors:
        latest_slot.empty()

    if errors:
        error_items = "".join(f"<div>• {c.esc(error)}</div>" for error in errors)
        st.html(
            c.callout(
                "Input validation failed",
                f"The session was not assigned because {len(errors)} input(s) need attention:{error_items}",
                tone="is-danger",
                icon="!",
            )
        )

    result = st.session_state.get(RESULT_KEY)
    if result is None:
        if not errors:
            st.html(
                c.panel(
                    "Awaiting input",
                    "No session assigned yet",
                    '<p class="vl-panel-text">Load an example preset above, or adjust the ten values and press '
                    "<strong>Find nearest segment</strong>. The result shows the nearest and runner-up segments, "
                    "centroid distances, the verified profile behind the assignment, and a transparent "
                    "preprocessing trace.</p>",
                    sub=None,
                    tight=True,
                )
            )
        return

    note = st.session_state.get(PRESET_NOTE_KEY) or ""
    if note:
        st.html(f'<div class="vl-note-inline" style="margin:0.9rem 0 -0.4rem 0.1rem">{c.esc(note)}</div>')

    st.html('<div id="vl-assignment-result" style="scroll-margin-top:1.2rem"></div>')
    c.section(
        "Assignment result",
        "Nearest segment & runner-up",
        "Computed with the frozen scaler, KMeans centroids and segment mapping. Distances are geometric; they are "
        "not probabilities or confidence scores.",
    )
    _render_result(data, result)
