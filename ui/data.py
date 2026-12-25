"""Application data layer: strictly read-only views over saved artifacts.

The Streamlit runtime never reads the UCI CSV. It loads the seven frozen
public-demo artifacts through :func:`src.artifacts.load_artifact_bundle` (which
validates every file and never calls ``fit``), derives display-ready segment
records with :func:`src.analytics.get_overall_summary`, and checks that the
profiles, mapping, diagnostics and metadata all reconcile.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.analytics import get_overall_summary, get_segment_profile, metric_comparison
from src.artifacts import ArtifactBundle, ArtifactError, load_artifact_bundle
from src.config import (
    ARTIFACT_FILENAMES,
    COUNT_FEATURES,
    DEFAULT_MODELS_DIR,
    K_CLUSTERS,
    LOG1P_FEATURES,
    NUMERIC_FEATURES,
)
from src.preprocessing import (
    build_cluster_matrix,
    scale_cluster_matrix,
    validate_session_input,
)

from .formatting import (
    METRIC_META,
    fmt_input_value,
    fmt_metric,
)

MODELS_DIR_ENV_VAR = "VISITORLENS_MODELS_DIR"


# ---------------------------------------------------------------------------
# Display models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SegmentView:
    """One ordered behavioural segment, ready for display."""

    segment_id: int
    label: str
    raw_cluster: int
    sessions: int
    share: float
    buyers: int
    purchase_rate: float
    lift: float
    numeric: dict[str, dict[str, float]]
    categorical: dict[str, dict[str, dict[str, float | int]]]
    profile: dict[str, Any]


@dataclass(frozen=True)
class AppData:
    """Validated artifact bundle plus derived display views."""

    bundle: ArtifactBundle
    profiles: dict[str, Any]
    overall: dict[str, Any]
    summary: dict[str, Any]
    segments: tuple[SegmentView, ...]

    @property
    def generated_at(self) -> str:
        return str(self.bundle.metadata.get("generated_at_utc", ""))

    @property
    def models_dir(self) -> Path | None:
        return self.bundle.models_dir


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def resolve_models_dir() -> Path:
    """Directory used for public-demo artifacts (overridable for local setups/tests)."""

    override = os.environ.get(MODELS_DIR_ENV_VAR)
    if override and override.strip():
        return Path(override.strip()).expanduser()
    return DEFAULT_MODELS_DIR


def _artifact_stamp(directory: Path) -> str:
    """Fingerprint file modification times so rebuilt artifacts reload cleanly."""

    try:
        return str(
            max((directory / name).stat().st_mtime_ns for name in ARTIFACT_FILENAMES)
        )
    except OSError:
        return "missing"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ArtifactError(f"Artifact consistency check failed: {message}")


def build_app_data(bundle: ArtifactBundle) -> AppData:
    """Derive display records and reconcile them against verified metadata."""

    if not isinstance(bundle, ArtifactBundle):
        raise TypeError("build_app_data expects an ArtifactBundle.")

    profiles = bundle.segment_profiles
    try:
        summary = get_overall_summary(profiles)
    except (KeyError, TypeError, ValueError) as exc:
        raise ArtifactError(f"Segment profiles could not be summarised: {exc}") from exc

    metadata = bundle.metadata
    dataset = metadata.get("dataset", {})
    diagnostics = bundle.diagnostics

    _require(
        len(bundle.segment_labels) == K_CLUSTERS,
        f"expected {K_CLUSTERS} segment labels, found {len(bundle.segment_labels)}.",
    )
    _require(
        len(bundle.segment_to_raw) == K_CLUSTERS and len(bundle.raw_to_segment) == K_CLUSTERS,
        "segment mapping lengths do not match the configured cluster count.",
    )
    _require(
        len(profiles.get("segments", [])) == K_CLUSTERS,
        f"expected {K_CLUSTERS} profile segments, found {len(profiles.get('segments', []))}.",
    )
    _require(
        int(dataset.get("sessions", -1)) == int(summary["sessions"]),
        "artifact metadata sessions do not match the overall profile.",
    )
    _require(
        int(dataset.get("buyers", -1)) == int(summary["buyers"]),
        "artifact metadata buyers do not match the overall profile.",
    )
    _require(
        math.isclose(
            float(dataset.get("purchase_rate", float("nan"))),
            float(summary["purchase_rate"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ),
        "artifact metadata purchase rate does not match the overall profile.",
    )
    _require(
        int(diagnostics.get("selected_k", -1)) == K_CLUSTERS,
        f"diagnostics selected_k is not {K_CLUSTERS}.",
    )
    _require(
        int(diagnostics.get("silhouette_best_k", -1)) >= 2,
        "diagnostics silhouette_best_k is missing or invalid.",
    )
    _require(
        int(diagnostics.get("selected_model", {}).get("k", -1)) == K_CLUSTERS,
        "selected model diagnostics do not describe the configured k.",
    )

    segments: list[SegmentView] = []
    for segment_id in range(K_CLUSTERS):
        profile = get_segment_profile(profiles, segment_id)
        mapped_raw = int(bundle.segment_to_raw[segment_id])
        _require(
            int(bundle.raw_to_segment[mapped_raw]) == segment_id,
            f"mapping for segment {segment_id} is not invertible.",
        )
        _require(
            math.isclose(
                float(profile["purchase_rate"]),
                float(bundle.segment_purchase_rates[segment_id]),
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
            f"segment {segment_id} purchase rate disagrees with segment_mapping.json.",
        )
        label = str(bundle.segment_labels[segment_id]).strip()
        _require(bool(label), f"segment {segment_id} has an empty label.")
        segments.append(
            SegmentView(
                segment_id=segment_id,
                label=label,
                raw_cluster=mapped_raw,
                sessions=int(profile["sessions"]),
                share=float(profile["share"]),
                buyers=int(profile["buyers"]),
                purchase_rate=float(profile["purchase_rate"]),
                lift=float(profile["lift_vs_overall"]),
                numeric=profile["numeric"],
                categorical=profile["categorical"],
                profile=profile,
            )
        )

    _require(
        sum(segment.sessions for segment in segments) == int(summary["sessions"]),
        "segment session counts do not sum to the dataset total.",
    )
    _require(
        sum(segment.buyers for segment in segments) == int(summary["buyers"]),
        "segment buyer counts do not sum to the dataset total.",
    )

    return AppData(
        bundle=bundle,
        profiles=profiles,
        overall=profiles["overall"],
        summary=summary,
        segments=tuple(segments),
    )


@st.cache_resource(show_spinner=False)
def _load_app_data_cached(models_dir: str, artifact_stamp: str) -> AppData:
    # ``artifact_stamp`` participates in the cache key only; it is never read
    # by the model. No scaler/KMeans fitting happens here.
    del artifact_stamp
    bundle = load_artifact_bundle(Path(models_dir))
    return build_app_data(bundle)


def load_app_data(models_dir: str | os.PathLike[str] | None = None) -> AppData:
    """Load, validate and derive app data. Never retrains."""

    directory = (
        Path(models_dir).expanduser() if models_dir is not None else resolve_models_dir()
    )
    return _load_app_data_cached(str(directory), _artifact_stamp(directory))


def clear_app_caches() -> None:
    """Clear cached artifacts (used by tests and local tooling)."""

    _load_app_data_cached.clear()


# ---------------------------------------------------------------------------
# Lookups & small derived helpers
# ---------------------------------------------------------------------------
def segment_by_id(data: AppData, segment_id: int) -> SegmentView:
    try:
        key = int(segment_id)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"segment_id must be an integer, received {segment_id!r}.") from exc
    for segment in data.segments:
        if segment.segment_id == key:
            return segment
    raise ValueError(f"Unknown segment_id {key}. Available: 0..{len(data.segments) - 1}.")


def overall_mean(data: AppData, feature: str) -> float:
    return float(data.overall["numeric"][feature]["mean"])


def overall_median(data: AppData, feature: str) -> float:
    return float(data.overall["numeric"][feature]["median"])


def category_share(segment: SegmentView, feature: str, level: str) -> float:
    return float(segment.categorical.get(feature, {}).get(level, {}).get("share", 0.0))


def overall_category_share(data: AppData, feature: str, level: str) -> float:
    return float(
        data.overall.get("categorical", {}).get(feature, {}).get(level, {}).get("share", 0.0)
    )


def new_visitor_share(segment: SegmentView) -> float:
    return category_share(segment, "VisitorType", "New_Visitor")


def comparison_rows(data: AppData, feature: str, statistic: str = "mean") -> list[dict[str, Any]]:
    """Thin wrapper over :func:`src.analytics.metric_comparison`."""

    return metric_comparison(data.profiles, feature, statistic=statistic)


def diagnostics_row(data: AppData, k: int) -> dict[str, Any] | None:
    for row in data.bundle.diagnostics.get("k_selection", []):
        if int(row["k"]) == int(k):
            return row
    return None


def peak_silhouette(data: AppData) -> tuple[int, float]:
    rows = data.bundle.diagnostics.get("k_selection", [])
    best = max(rows, key=lambda row: (float(row["silhouette"]), -int(row["k"])))
    return int(best["k"]), float(best["silhouette"])


def selected_silhouette(data: AppData) -> float:
    row = diagnostics_row(data, K_CLUSTERS)
    if row is None:
        raise ArtifactError(f"Diagnostics do not contain selected k={K_CLUSTERS}.")
    return float(row["silhouette"])


def feature_input_rule(data: AppData, feature: str) -> str:
    rule = data.bundle.feature_schema["input_rules"].get(feature, {})
    minimum = rule.get("minimum")
    maximum = rule.get("maximum")
    kind = rule.get("type")
    if kind == "integer":
        return f"integer ≥ {minimum}"
    if maximum is not None:
        return f"number in [{minimum}, {maximum}]"
    return f"number ≥ {minimum}"


def observed_range(data: AppData, feature: str) -> tuple[float, float]:
    observed = data.bundle.feature_schema["observed_ranges"].get(feature, {})
    return float(observed.get("min", 0.0)), float(observed.get("max", 0.0))


# ---------------------------------------------------------------------------
# Session Explorer presets & preprocessing transparency
# ---------------------------------------------------------------------------
SESSION_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "key": "overall",
        "label": "Overall median",
        "segment_id": None,
        "description": "Illustrative inputs rounded from the overall training medians.",
    },
    {
        "key": "bouncer",
        "label": "Bounce-heavy median",
        "segment_id": 0,
        "description": "Illustrative inputs rounded from the Bounce-Heavy Brief Sessions medians.",
    },
    {
        "key": "window",
        "label": "Admin-focused",
        "segment_id": 3,
        "description": "Illustrative inputs rounded from the Admin-Focused Product Browsers medians.",
    },
    {
        "key": "engaged",
        "label": "Deep engaged median",
        "segment_id": 5,
        "description": "Illustrative inputs rounded from the Deep Engaged Browsers medians.",
    },
    {
        "key": "high_value",
        "label": "High-value median",
        "segment_id": 6,
        "description": "Illustrative inputs rounded from the High-Value Sessions segment medians.",
    },
)


def preset_session(data: AppData, segment_id: int | None) -> dict[str, int | float]:
    """Build rounded, valid example inputs from a saved profile's medians."""

    profile = data.overall if segment_id is None else segment_by_id(data, segment_id).profile
    values: dict[str, int | float] = {}
    for feature in NUMERIC_FEATURES:
        median = float(profile["numeric"][feature]["median"])
        if feature in COUNT_FEATURES:
            values[feature] = int(round(median))
        elif METRIC_META[feature]["kind"] == "rate":
            values[feature] = round(median, 4)
        elif METRIC_META[feature]["kind"] == "index":
            values[feature] = round(median, 3)
        elif METRIC_META[feature]["kind"] == "value":
            values[feature] = round(median, 2)
        else:
            values[feature] = round(median, 2)
    return values


def session_field_step(feature: str) -> float:
    if feature in COUNT_FEATURES:
        return 1.0
    if METRIC_META[feature]["kind"] == "rate":
        return 0.01
    if METRIC_META[feature]["kind"] == "index":
        return 0.05
    if METRIC_META[feature]["kind"] == "value":
        return 1.0
    if feature == "Administrative_Duration":
        return 5.0
    if feature == "Informational_Duration":
        return 5.0
    return 30.0


def session_field_format(feature: str) -> str:
    if feature in COUNT_FEATURES:
        return "%d"
    if METRIC_META[feature]["kind"] == "rate":
        return "%.2f"
    if METRIC_META[feature]["kind"] == "index":
        return "%.2f"
    return "%.2f"


def transform_trace(session: dict[str, Any], bundle: ArtifactBundle) -> list[dict[str, Any]]:
    """Return a row per feature showing raw -> log1p -> standardised values.

    Uses the exact project preprocessing helpers with the loaded scaler; it
    never fits a scaler and never touches KMeans.
    """

    normalized = validate_session_input(session)
    frame = pd.DataFrame([normalized], columns=list(NUMERIC_FEATURES))
    cluster_matrix = build_cluster_matrix(frame)
    scaled = scale_cluster_matrix(cluster_matrix, bundle.scaler)[0]

    rows: list[dict[str, Any]] = []
    for index, feature in enumerate(NUMERIC_FEATURES):
        transformed = LOG1P_FEATURES.__contains__(feature)
        after = float(cluster_matrix.iloc[0][feature])
        rows.append(
            {
                "feature": feature,
                "input": fmt_input_value(feature, normalized[feature]),
                "transform": "log1p" if transformed else "passthrough",
                "after": f"{after:,.4f}",
                "scaled": f"{float(scaled[index]):+.3f}",
            }
        )
    return rows


# Convenience re-exports used by views and tests.
__all__ = [
    "AppData",
    "MODELS_DIR_ENV_VAR",
    "SESSION_PRESETS",
    "SegmentView",
    "build_app_data",
    "category_share",
    "clear_app_caches",
    "comparison_rows",
    "diagnostics_row",
    "feature_input_rule",
    "fmt_metric",
    "load_app_data",
    "new_visitor_share",
    "observed_range",
    "overall_category_share",
    "overall_mean",
    "overall_median",
    "peak_silhouette",
    "preset_session",
    "resolve_models_dir",
    "segment_by_id",
    "session_field_format",
    "session_field_step",
    "transform_trace",
]
