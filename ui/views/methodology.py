"""Methodology: dataset, features, diagnostics, ordering and responsible-use limits."""

from __future__ import annotations

import streamlit as st

from src.config import LOG1P_FEATURES, NUMERIC_FEATURES

from .. import charts
from .. import components as c
from ..content import PAGE_BY_KEY
from ..data import AppData, feature_input_rule, peak_silhouette
from ..formatting import (
    METRIC_META,
    fmt_int,
    fmt_metric,
    fmt_pct,
    fmt_ratio,
    fmt_timestamp,
)
from ..theme import (
    ACCENT,
    AMBER,
    LAVENDER,
    MINT,
    ROSE,
    SKY,
    rgba,
    segment_color,
)


def _stepper(steps: list[tuple[str, str]]) -> str:
    cells = "".join(
        '<div class="vl-step">'
        f'<div class="vl-step-num">{index:02d}</div>'
        f'<div class="vl-step-title">{title}</div>'
        f'<div class="vl-step-text">{text}</div>'
        "</div>"
        for index, (title, text) in enumerate(steps, start=1)
    )
    return f'<div class="vl-stepper">{cells}</div>'


def render(data: AppData) -> None:
    page = PAGE_BY_KEY["Methodology"]
    metadata = data.bundle.metadata
    dataset = metadata["dataset"]
    methodology = metadata["methodology"]
    diagnostics = data.bundle.diagnostics
    selected_model = diagnostics["selected_model"]
    libraries = metadata.get("libraries", {})
    segments = list(data.segments)
    best_k, best_silhouette = peak_silhouette(data)
    selected_k = int(diagnostics["selected_k"])
    total_sessions = int(data.summary["sessions"])
    total_buyers = int(data.summary["buyers"])
    overall_rate = float(data.summary["purchase_rate"])

    c.page_header(
        page["kicker"],
        page["title"],
        "How the seven behavioural segments were built, how the frozen artifacts are used at runtime, and where "
        "the analysis stops. This page separates descriptive observation from prediction and causation on purpose.",
        chips=[
            {"html": f"Artifact schema v{metadata.get('schema_version', 1)}"},
            {"html": f"KMeans · k={selected_k} · n_init={methodology['kmeans']['n_init']} · seed {methodology['kmeans']['random_state']}"},
            {"html": "Read-only at runtime · never retrained", "tone": "is-accent"},
            {"html": f"Artifacts built {fmt_timestamp(data.generated_at)}"},
        ],
    )

    st.html(
        _stepper(
            [
                (
                    "Dataset",
                    f"{fmt_int(total_sessions)} training sessions × {int(dataset['columns'])} columns; "
                    f"{fmt_int(total_buyers)} buyer sessions ({fmt_pct(overall_rate)}).",
                ),
                (
                    "Ten features",
                    "Seven skewed counts, durations and PageValues are log1p-transformed; three rates/index pass "
                    "through unchanged.",
                ),
                (
                    "StandardScaler",
                    "Each transformed feature is centred and scaled to unit variance using statistics fitted once on "
                    "the training rows.",
                ),
                (
                    "KMeans, k=7",
                    f"n_init={methodology['kmeans']['n_init']}, random_state={methodology['kmeans']['random_state']}; "
                    f"fixed by specification (diagnostic silhouette peak k={best_k}, {best_silhouette:.3f}).",
                ),
                (
                    "Order & label",
                    "Raw clusters are sorted by ascending observed purchase rate and renamed segments 0–6 with "
                    "cautious display labels.",
                ),
            ]
        )
    )

    # ------------------------------------------------------------------
    # Dataset & runtime
    # ------------------------------------------------------------------
    c.section(
        "Dataset & provenance",
        "What the model was built on, and what the app loads",
        "The public demo was fitted once by scripts/build_artifacts.py from the included UCI CSV. "
        "The Streamlit runtime reads only the seven frozen public-demo artifacts.",
    )
    left, right = st.columns(2, gap="medium")
    with left:
        source_kv = c.kv_list(
            [
                ("Dataset", c.esc(dataset.get("name", "—"))),
                ("Shape", f"{fmt_int(dataset['sessions'])} sessions × {int(dataset['columns'])} columns"),
                ("Buyer sessions", f"{fmt_int(total_buyers)} ({fmt_pct(overall_rate)} observed purchase rate)"),
                ("Source", f"<span class='vl-note-inline'>{c.esc(dataset.get('source_url', '—'))}</span>"),
                ("DOI / licence", f"{c.esc(dataset.get('doi', '—'))} · {c.esc(dataset.get('licence', '—'))}"),
                ("Dataset SHA-256", f"<span class='vl-code'>{c.esc(dataset.get('sha256', '—'))}</span>"),
            ]
        )
        st.html(
            c.panel(
                "Source & scope",
                "UCI dataset 468 (CC BY 4.0)",
                f'<p class="vl-panel-text">{source_kv}</p>'
                '<p class="vl-panel-text">Public Demo — UCI Online Shoppers Purchasing Intention Dataset. '
                "The scaler, KMeans model, profiles, mapping and diagnostics were fitted independently on "
                "this UCI file; no competition data or competition-fitted artifacts are used. Every number "
                "in the app reconciles with the saved public-demo artifact metadata.</p>",
                tight=True,
            )
        )
    with right:
        files = metadata.get("artifact_files", [])
        file_chips = "".join(f'<span class="vl-file">{c.esc(name)}</span>' for name in files)
        runtime_kv = c.kv_list(
            [
                ("Loaded from", "<span class='vl-code'>models/public_demo/</span> (override: <span class='vl-code'>VISITORLENS_MODELS_DIR</span>)"),
                ("Artifact schema", f"v{metadata.get('schema_version', 1)}"),
                ("Generated", fmt_timestamp(data.generated_at)),
                ("Inference mode", "Load frozen artifacts; never fit, refit or update"),
            ]
        )
        st.html(
            c.panel(
                "Runtime contract",
                "Read-only artifacts, no retraining",
                f'<p class="vl-panel-text">{runtime_kv}</p>'
                '<div class="vl-panel-eyebrow" style="margin-top:0.85rem">Expected artifact files</div>'
                f'<div class="vl-file-list" style="margin-top:0">{file_chips}</div>',
                tight=True,
            )
        )
    st.html(
        c.callout(
            "No training at startup",
            "StandardScaler and KMeans are loaded with joblib and used only for <code>transform</code> and centroid "
            "distances. If any artifact is missing or inconsistent, the app stops with a setup message instead of "
            "fitting a replacement model.",
            icon="i",
        )
    )

    # ------------------------------------------------------------------
    # Features & preprocessing
    # ------------------------------------------------------------------
    c.section(
        "Features & preprocessing",
        "Ten numeric behavioural inputs",
        "The clustering vector is exactly these ten numeric columns in a fixed order. log1p compresses heavy "
        "right tails and keeps zeros at zero; StandardScaler then puts every input on the same scale before "
        "Euclidean distances are computed.",
    )
    feature_rows = []
    for feature in NUMERIC_FEATURES:
        transform = "log1p → StandardScaler" if feature in LOG1P_FEATURES else "StandardScaler only"
        feature_rows.append(
            [
                f'<span class="vl-code">{feature}</span>',
                METRIC_META[feature]["description"],
                transform,
                feature_input_rule(data, feature),
            ]
        )
    feature_table = c.html_table(
        ["Feature", "What it measures", "Transform", "Input rule"],
        feature_rows,
        aligns=["l", "l", "l", "l"],
        compact=True,
        note="Input rules come from the saved feature schema and are enforced by Session Explorer before assignment. "
        "No clipping or imputation is performed.",
    )
    st.html(
        c.panel(
            "Clustering inputs",
            "Features, transforms and validation",
            feature_table,
            sub=f"log1p(x) = ln(1 + x) for {len(LOG1P_FEATURES)} features: "
            + ", ".join(LOG1P_FEATURES)
            + ".",
            tight=True,
        )
    )
    st.html(
        c.callout(
            "What is deliberately excluded from clustering",
            "<strong>Revenue</strong> is the observed purchase outcome. It is never a clustering input; it is used "
            "only after clustering to order raw clusters and compute descriptive segment purchase rates. "
            "<strong>Categorical fields</strong> (Month, VisitorType, Weekend, OperatingSystems, Browser, Region, "
            "TrafficType) are used only for profiling. No identifiers, demographics or external data enter the "
            "model.",
            tone="is-warning",
            icon="!",
        )
    )

    # ------------------------------------------------------------------
    # Why 7 clusters
    # ------------------------------------------------------------------
    c.section(
        "Choosing k",
        "Why seven clusters?",
        "k was evaluated from 2 to 10 on the scaled feature matrix. Two diagnostics guided the choice: the sampled "
        "silhouette score and the percentage drop in inertia when adding a cluster.",
    )
    sil_rows = diagnostics.get("k_selection", [])
    by_k = {int(row["k"]): row for row in sil_rows}
    drop_k7 = float(by_k[7]["inertia_drop_pct"]) if 7 in by_k else 0.0
    drop_k8 = float(by_k[8]["inertia_drop_pct"]) if 8 in by_k else 0.0
    drop_k9 = float(by_k[9]["inertia_drop_pct"]) if 9 in by_k else 0.0
    drop_k10 = float(by_k[10]["inertia_drop_pct"]) if 10 in by_k else 0.0
    sil_min = min(float(row["silhouette"]) for row in sil_rows)
    sil_max = max(float(row["silhouette"]) for row in sil_rows)

    st.html(
        c.panel(
            None,
            None,
            '<p class="vl-panel-text"><strong>Silhouette score</strong> compares each sampled session\'s average '
            "distance to its own cluster with its distance to the nearest other cluster. Values range from −1 to 1; "
            "higher means better-separated clusters. Across k=2–10 every candidate falls between "
            f"<strong>{sil_min:.2f}</strong> and <strong>{sil_max:.2f}</strong>.</p>"
            '<p class="vl-panel-text"><strong>Inertia</strong> is the sum of squared distances from sessions to '
            "their assigned centroid. It always falls as k grows, so the percentage drop shows where extra clusters "
            f"stop buying much structure: the drop is <strong>{drop_k7:.1f}%</strong> at k=7 and falls to "
            f"<strong>{drop_k8:.1f}%</strong>, <strong>{drop_k9:.1f}%</strong> and <strong>{drop_k10:.1f}%</strong> "
            "for k=8–10.</p>"
            f'<p class="vl-panel-text"><strong>Decision:</strong> the public demo fixes k=7 by specification '
            f"rather than by maximising silhouette. On UCI data the sampled silhouette peak is at k={best_k} "
            f"({best_silhouette:.4f}); k=7 records {float(selected_model['silhouette']):.4f}. The app shows the "
            "seven specified segments and never re-selects k at runtime.</p>",
            tight=True,
        )
    )
    left, right = st.columns(2, gap="medium")
    with left:
        with c.card(
            "Cluster separation",
            title="Sampled silhouette across candidate k",
            subtitle="Mean silhouette on a 5,000-row sample (seed 42, computed in memory-safe chunks). Higher is "
            "better.",
            foot=f"The diagnostic peak is at k={best_k} ({best_silhouette:.4f}); the specified public-demo "
            f"k=7 attains <strong>{float(selected_model['silhouette']):.4f}</strong>.",
        ):
            c.plot(charts.silhouette_chart(data), key="methodology_silhouette")
    with right:
        with c.card(
            "Marginal explanation",
            title="Inertia improvement tapers after k=7",
            subtitle="Percentage drop in inertia (within-cluster squared distance) versus the previous k.",
            foot=f"Adding a seventh cluster cuts inertia by <strong>{drop_k7:.1f}%</strong> on the UCI matrix; "
            f"later drops are {drop_k8:.1f}% (k=8), {drop_k9:.1f}% (k=9) and {drop_k10:.1f}% (k=10).",
        ):
            c.plot(charts.inertia_drop_chart(data), key="methodology_inertia_drop")

    diag_rows = []
    diag_classes = []
    for row in sil_rows:
        k = int(row["k"])
        is_selected = k == selected_k
        drop = row.get("inertia_drop_pct")
        diag_rows.append(
            [
                f"<strong>{k}</strong>",
                f"{float(row['silhouette']):.4f}",
                f"{float(row['inertia']):,.2f}",
                "—" if drop is None else f"{float(drop):.1f}%",
                '<span class="vl-chip is-accent" style="padding:0.14rem 0.5rem;font-size:0.66rem">Selected · k=7</span>'
                if is_selected
                else '<span class="muted">—</span>',
            ]
        )
        diag_classes.append("is-highlight" if is_selected else "")
    diag_table = c.html_table(
        ["k", "Silhouette", "Inertia", "Inertia drop vs previous k", "Status"],
        diag_rows,
        aligns=["r", "r", "r", "r", "l"],
        row_classes=diag_classes,
        compact=True,
        note=f"Selection rule: {c.esc(diagnostics.get('selection_rule', ''))}. "
        f"Silhouette method: {c.esc(diagnostics.get('silhouette_method', {}).get('sampling', ''))}.",
    )
    st.html(
        c.panel(
            "Diagnostics",
            "Every candidate k at a glance",
            diag_table,
            tight=True,
        )
    )

    # ------------------------------------------------------------------
    # Ordering & labels
    # ------------------------------------------------------------------
    c.section(
        "Ordering & labels",
        "From raw clusters to segments 0–6",
        "Raw KMeans cluster IDs are arbitrary. They are sorted once by ascending observed training purchase rate "
        "so segment 0 has the lowest observed rate and segment 6 the highest.",
    )
    left, right = st.columns([1.25, 1], gap="medium")
    with left:
        ordered_rows = [
            [
                c.segment_badge(segment.label, segment_color(segment.segment_id), segment.segment_id),
                str(segment.raw_cluster),
                fmt_int(segment.sessions),
                fmt_pct(segment.share),
                fmt_int(segment.buyers),
                f"<strong>{fmt_pct(segment.purchase_rate)}</strong>",
                fmt_ratio(segment.lift),
            ]
            for segment in segments
        ]
        ordered_table = c.html_table(
            ["Segment", "Raw cluster", "Sessions", "Share", "Buyers", "Observed rate", "Lift"],
            ordered_rows,
            aligns=["l", "r", "r", "r", "r", "r", "r"],
            compact=True,
            note="Ordering rule: ascending observed training purchase rate. Revenue is used only for ordering and "
            "profiling, never as a clustering input.",
        )
        st.html(
            c.panel(
                "Ordered segments",
                "Mapping, sizes and observed rates",
                ordered_table,
                tight=True,
            )
        )
    with right:
        raw_to_segment = list(data.bundle.raw_to_segment)
        segment_to_raw = list(data.bundle.segment_to_raw)
        st.html(
            c.panel(
                "Labels & mapping",
                "What the labels mean",
                '<p class="vl-panel-text">Raw KMeans cluster IDs carry no order. VisitorLens renumbers them as '
                "segments 0–6 by ascending observed purchase rate: segment 0 is "
                f"{segments[0].label} ({fmt_pct(segments[0].purchase_rate)}) and segment 6 is "
                f"{segments[-1].label} ({fmt_pct(segments[-1].purchase_rate)}).</p>"
                f'<p class="vl-panel-text">The display labels — '
                f"{', '.join(segment.label for segment in segments)} — are cautious shorthand "
                "for each UCI group's dominant profile. They describe <strong>exploratory behavioural "
                "segments, not definitive customer personas</strong>.</p>"
                '<p class="vl-panel-text">The mapping is frozen in <span class="vl-code">segment_mapping.json</span>: '
                f'<span class="vl-code">raw_to_segment = {raw_to_segment}</span> and '
                f'<span class="vl-code">segment_to_raw = {segment_to_raw}</span>. Session Explorer finds the nearest '
                "raw centroid and applies this mapping to report the ordered segment.</p>",
                tight=True,
            )
        )

    # ------------------------------------------------------------------
    # Observed vs predicted
    # ------------------------------------------------------------------
    c.section(
        "Interpretation",
        "Observed purchase rate is not a predicted probability",
        "These two ideas are often conflated. VisitorLens reports the first and deliberately does not produce the "
        "second.",
    )
    st.html(
        c.callout(
            "No supervised purchase model exists here",
            "Session Explorer assigns a nearest centroid only. It never outputs a purchase probability, risk score, "
            "ranking or recommendation, and no segment rate should be read as an individual's chance of buying.",
            tone="is-warning",
            icon="!",
        )
    )
    left, right = st.columns(2, gap="medium")
    with left:
        st.html(
            c.insight_panel(
                "What we report",
                "Observed purchase rate",
                [
                    "<strong>Definition:</strong> buyer sessions ÷ all sessions within a segment, computed once from "
                    "the training data.",
                    "<strong>Scope:</strong> a group-level descriptive statistic — for example, "
                    f"{fmt_pct(segments[-1].purchase_rate)} of {segments[-1].label} training sessions ended in a "
                    "purchase.",
                    "<strong>Use:</strong> comparing historical outcomes across exploratory segments and ordering "
                    "segments for display.",
                    "<strong>Limits:</strong> reflects this sample only; it is not an estimate for a new session and "
                    "is not adjusted for confounders.",
                ],
                accent=True,
            )
        )
    with right:
        st.html(
            c.insight_panel(
                "What we do not produce",
                "Predicted purchase probability",
                [
                    "<strong>Definition:</strong> a supervised estimate of P(purchase | session features) for an "
                    "individual session, normally requiring calibrated probabilities and holdout evaluation.",
                    "<strong>Status:</strong> not trained, not calibrated and not displayed anywhere in this app.",
                    "<strong>Session Explorer:</strong> returns a nearest centroid, runner-up and distances; no "
                    "probability, confidence score or risk band is derived from them.",
                    "<strong>Why it matters:</strong> presenting a segment's historical rate as an individual's "
                    "chance of buying would overstate certainty and misrepresent what clustering can do.",
                ],
            )
        )

    # ------------------------------------------------------------------
    # Limitations & model card
    # ------------------------------------------------------------------
    c.section(
        "Responsible use",
        "Non-causal nature, limitations and model card",
        "Segments are a lens for exploration, not a decision engine. The limits below are part of how the model "
        "should be read.",
    )
    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        st.html(
            c.insight_panel(
                "Non-causal by design",
                "What the analysis can and cannot support",
                [
                    "<strong>Supports:</strong> describing how browsing behaviour and observed purchase rates differ "
                    "across seven exploratory groups.",
                    "<strong>Supports:</strong> prioritising hypotheses and segments for further supervised or "
                    "experimental study, and inspecting a hypothetical session's nearest centroid.",
                    "<strong>Does not support causal claims:</strong> browsing patterns may reflect purchase intent, "
                    "seasonality or unmeasured factors; no experiment or confounding adjustment was performed.",
                    "<strong>Does not support individual predictions:</strong> observed segment rates are not "
                    "probabilities for a session, and centroid distances are not confidence scores.",
                    f"<strong>Does not support definitive personas or population estimates:</strong> sampled "
                    f"silhouettes range from {sil_min:.2f} to {sil_max:.2f} across k=2–10, groups overlap on a "
                    f"continuum, and the UCI demo covers {fmt_int(total_sessions)} sessions only.",
                    "<strong>Other limitations:</strong> clusters were fitted once at seed 42 without a stability "
                    "claim under resampling; temporal drift, seasonality and source sampling bias are not "
                    "adjusted for; the ten inputs are session-level numeric aggregates with no "
                    "demographic or experimental variables.",
                ],
                foot="Revenue never enters KMeans distances. It is used only after clustering to order raw clusters "
                "and compute descriptive segment rates — a display convention, not a causal mechanism.",
                accent=False,
            )
        )
    with right:
        model_card_kv = c.kv_list(
            [
                ("Artifact set", f"{c.esc(metadata.get('artifact_set', '—'))} · schema v{metadata.get('schema_version', 1)}"),
                ("Generated", fmt_timestamp(data.generated_at)),
                ("Clustering", f"KMeans · k={selected_k} · n_init={methodology['kmeans']['n_init']} · "
                 f"random_state={methodology['kmeans']['random_state']}"),
                ("Sampled silhouette", f"{float(selected_model['silhouette']):.4f} · 5,000-row sample · seed 42"),
                ("Selected inertia", f"{float(selected_model['inertia']):,.2f} · {int(selected_model['n_iter'])} iterations"),
                ("Dataset", f"{fmt_int(total_sessions)} sessions · {fmt_int(total_buyers)} buyers · {fmt_pct(overall_rate)}"),
                ("Libraries", "Python {python} · scikit-learn {sklearn} · NumPy {numpy} · pandas {pandas} · joblib {joblib}".format(
                    python=c.esc(libraries.get("python", "—")),
                    sklearn=c.esc(libraries.get("scikit-learn", "—")),
                    numpy=c.esc(libraries.get("numpy", "—")),
                    pandas=c.esc(libraries.get("pandas", "—")),
                    joblib=c.esc(libraries.get("joblib", "—")),
                )),
                ("Verification", "UCI reproduction script: hash/shape + invariants + independent recomputation"),
                ("Dataset SHA-256", f"<span class='vl-code'>{c.esc(dataset.get('sha256', '—'))}</span>"),
            ]
        )
        files = metadata.get("artifact_files", [])
        file_chips = "".join(f'<span class="vl-file">{c.esc(name)}</span>' for name in files)
        st.html(
            c.panel(
                "Model card",
                "Frozen artifact summary",
                f'<div style="margin-top:0.35rem">{model_card_kv}</div>'
                '<div class="vl-panel-eyebrow" style="margin-top:0.95rem">Public-demo artifacts · models/public_demo</div>'
                f'<div class="vl-file-list" style="margin-top:0">{file_chips}</div>',
                tight=True,
            )
        )
