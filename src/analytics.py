"""Profile analytics for the public UCI demo segments.

Shares and purchase rates in profile payloads are fractions in ``[0, 1]``.
The UI layer is responsible for percentage formatting. ``Revenue`` is used
here only to compute observed historical purchase rates, never as a clustering
input.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import (
    ARTIFACT_SCHEMA_VERSION,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from .preprocessing import validate_cluster_features

NUMERIC_STATISTICS = (
    "mean",
    "median",
    "std",
    "min",
    "max",
    "q10",
    "q25",
    "q75",
    "q90",
)
PROFILE_STATISTICS = ("mean", "median", "q10", "q25", "q75", "q90")


# ---------------------------------------------------------------------------
# Profile construction
# ---------------------------------------------------------------------------
def _numeric_summary(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or len(array) == 0:
        raise ValueError("Cannot summarise an empty numeric array.")
    q10, q25, median, q75, q90 = np.percentile(array, [10, 25, 50, 75, 90])
    return {
        "mean": float(array.mean()),
        "median": float(median),
        "std": float(array.std(ddof=0)),
        "min": float(array.min()),
        "max": float(array.max()),
        "q10": float(q10),
        "q25": float(q25),
        "q75": float(q75),
        "q90": float(q90),
    }


def _categorical_mix(series: pd.Series) -> dict[str, dict[str, int | float]]:
    as_strings = series.astype(str)
    total = len(as_strings)
    counts = as_strings.value_counts().sort_index()
    return {
        str(level): {
            "sessions": int(count),
            "share": float(count / total),
        }
        for level, count in counts.items()
    }


def _summarise_frame(
    frame: pd.DataFrame,
    *,
    target_column: str,
) -> dict[str, Any]:
    target = frame[target_column].to_numpy(dtype=np.float64)
    return {
        "sessions": int(len(frame)),
        "buyers": int(target.sum()),
        "purchase_rate": float(target.mean()),
        "numeric": {
            feature: _numeric_summary(frame[feature].to_numpy(dtype=np.float64))
            for feature in NUMERIC_FEATURES
        },
        "categorical": {
            feature: _categorical_mix(frame[feature]) for feature in CATEGORICAL_FEATURES
        },
    }


def validate_profile_inputs(
    df: pd.DataFrame,
    segment_ids: np.ndarray,
    *,
    target_column: str = TARGET_COLUMN,
) -> np.ndarray:
    """Validate tables used by :func:`build_segment_profiles`.

    Returns the segment IDs as an integer array.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if target_column not in df.columns:
        raise ValueError(f"Missing target column: {target_column}")

    required = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES, target_column]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required profile column(s): {', '.join(missing)}")

    validate_cluster_features(df)

    for column in (*CATEGORICAL_FEATURES, target_column):
        if bool(df[column].isna().any()):
            raise ValueError(f"{column}: must not contain missing values")

    target_series = df[target_column]
    if pd.api.types.is_bool_dtype(target_series.dtype) or not pd.api.types.is_numeric_dtype(
        target_series.dtype
    ):
        raise ValueError(f"{target_column}: must be numeric (0/1)")
    target_values = target_series.to_numpy(dtype=np.float64)
    if not np.isfinite(target_values).all() or not np.isin(
        target_values, [0.0, 1.0]
    ).all():
        raise ValueError(f"{target_column}: must contain only binary 0/1 values")

    segments = np.asarray(segment_ids)
    if segments.ndim != 1 or len(segments) != len(df):
        raise ValueError("segment_ids must be one-dimensional and match the rows of df.")
    if len(segments) == 0:
        raise ValueError("segment_ids must not be empty.")

    numeric_segments = segments.astype(np.float64)
    if not np.isfinite(numeric_segments).all() or not np.equal(
        numeric_segments, np.floor(numeric_segments)
    ).all():
        raise ValueError("segment_ids must contain integer IDs.")
    segment_array = numeric_segments.astype(int)
    if (segment_array < 0).any():
        raise ValueError("segment_ids must be non-negative.")

    unique_segments = np.unique(segment_array)
    if not np.array_equal(unique_segments, np.arange(len(unique_segments))):
        raise ValueError(
            "segment_ids must be contiguous and start at 0 "
            f"(received {unique_segments.tolist()})."
        )

    return segment_array


def build_segment_profiles(
    df: pd.DataFrame,
    segment_ids: np.ndarray,
    *,
    target_column: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Compute overall and per-segment descriptive profiles.

    The returned payload includes session counts, shares, observed purchase
    rates, numeric summary statistics (including deciles/quartiles), and
    categorical mixes for profiling. Segment IDs must be contiguous from 0.
    """

    segment_array = validate_profile_inputs(
        df, segment_ids, target_column=target_column
    )

    overall = _summarise_frame(df, target_column=target_column)
    overall_rate = overall["purchase_rate"]
    overall_sessions = overall["sessions"]

    segments: list[dict[str, Any]] = []
    for segment_id in np.unique(segment_array):
        positions = np.flatnonzero(segment_array == segment_id)
        subset = df.iloc[positions]
        summary = _summarise_frame(subset, target_column=target_column)
        summary["segment_id"] = int(segment_id)
        summary["share"] = float(summary["sessions"] / overall_sessions)
        summary["lift_vs_overall"] = (
            float(summary["purchase_rate"] / overall_rate)
            if overall_rate > 0
            else 0.0
        )
        # Keep a stable, readable key order in the JSON artifact.
        segments.append(
            {
                "segment_id": summary["segment_id"],
                "sessions": summary["sessions"],
                "share": summary["share"],
                "buyers": summary["buyers"],
                "purchase_rate": summary["purchase_rate"],
                "lift_vs_overall": summary["lift_vs_overall"],
                "numeric": summary["numeric"],
                "categorical": summary["categorical"],
            }
        )

    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "target": target_column,
        "share_convention": "fraction in [0, 1]",
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "overall": overall,
        "segments": segments,
    }


# ---------------------------------------------------------------------------
# Analytics helpers used by the future dashboard
# ---------------------------------------------------------------------------
def _segments_by_id(profiles: dict[str, Any]) -> dict[int, dict[str, Any]]:
    segments = profiles.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("Profiles payload must contain a non-empty 'segments' list.")
    return {int(segment["segment_id"]): segment for segment in segments}


def get_segment_profile(
    profiles: dict[str, Any], segment_id: int
) -> dict[str, Any]:
    """Return one segment's profile, with a helpful error for unknown IDs."""

    by_id = _segments_by_id(profiles)
    try:
        key = int(segment_id)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"segment_id must be an integer, received {segment_id!r}.") from exc
    if key not in by_id:
        raise ValueError(
            f"Unknown segment_id {key}. Available segments: {sorted(by_id)}."
        )
    return by_id[key]


def get_overall_summary(profiles: dict[str, Any]) -> dict[str, Any]:
    """Return headline KPIs and notable segments for the Overview page."""

    overall = profiles.get("overall")
    if not isinstance(overall, dict):
        raise ValueError("Profiles payload must contain an 'overall' object.")
    segments = list(_segments_by_id(profiles).values())

    largest = max(segments, key=lambda s: (int(s["sessions"]), -int(s["segment_id"])))
    highest = max(
        segments, key=lambda s: (float(s["purchase_rate"]), -int(s["segment_id"]))
    )
    lowest = min(
        segments, key=lambda s: (float(s["purchase_rate"]), int(s["segment_id"]))
    )

    numeric = overall.get("numeric", {})
    return {
        "sessions": int(overall["sessions"]),
        "buyers": int(overall["buyers"]),
        "purchase_rate": float(overall["purchase_rate"]),
        "segment_count": len(segments),
        "average_product_pages": float(numeric["ProductRelated"]["mean"]),
        "average_page_value": float(numeric["PageValues"]["mean"]),
        "average_bounce_rate": float(numeric["BounceRates"]["mean"]),
        "average_exit_rate": float(numeric["ExitRates"]["mean"]),
        "largest_segment": {
            "segment_id": int(largest["segment_id"]),
            "sessions": int(largest["sessions"]),
            "share": float(largest["share"]),
        },
        "highest_purchase_rate_segment": {
            "segment_id": int(highest["segment_id"]),
            "purchase_rate": float(highest["purchase_rate"]),
        },
        "lowest_purchase_rate_segment": {
            "segment_id": int(lowest["segment_id"]),
            "purchase_rate": float(lowest["purchase_rate"]),
        },
    }


def metric_comparison(
    profiles: dict[str, Any],
    metric: str,
    *,
    statistic: str = "mean",
) -> list[dict[str, Any]]:
    """Return one numeric metric across segments, ordered by segment ID."""

    if metric not in NUMERIC_FEATURES:
        raise ValueError(
            f"Unknown metric {metric!r}. Available metrics: {list(NUMERIC_FEATURES)}."
        )
    if statistic not in PROFILE_STATISTICS:
        raise ValueError(
            f"Unknown statistic {statistic!r}. Available statistics: {list(PROFILE_STATISTICS)}."
        )

    rows: list[dict[str, Any]] = []
    for segment in sorted(_segments_by_id(profiles).values(), key=lambda s: int(s["segment_id"])):
        rows.append(
            {
                "segment_id": int(segment["segment_id"]),
                "sessions": int(segment["sessions"]),
                "share": float(segment["share"]),
                "purchase_rate": float(segment["purchase_rate"]),
                "value": float(segment["numeric"][metric][statistic]),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Public-demo invariant checks
# ---------------------------------------------------------------------------
def evaluate_public_demo_invariants(
    profiles: dict[str, Any], diagnostics: dict[str, Any]
) -> list[dict[str, Any]]:
    """Check internal consistency of a freshly built UCI demo profile set.

    These checks do not compare against any external competition values;
    they verify that segment counts, buyers, shares, rates, ordering and the
    selected k reconcile within the UCI-derived payloads themselves.
    """

    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, expected: Any = None, actual: Any = None) -> None:
        checks.append(
            {"name": name, "passed": bool(passed), "expected": expected, "actual": actual}
        )

    overall = profiles.get("overall", {}) if isinstance(profiles, dict) else {}
    segments = [
        segment
        for segment in profiles.get("segments", [])
        if isinstance(segment, dict) and "segment_id" in segment
    ] if isinstance(profiles, dict) else []
    segments.sort(key=lambda s: int(s["segment_id"]))

    add("seven_segments", len(segments) == 7, 7, len(segments))
    add("selected_k_is_7", diagnostics.get("selected_k") == 7, 7, diagnostics.get("selected_k"))
    if segments and overall:
        add(
            "segment_sessions_sum_to_overall",
            sum(int(s["sessions"]) for s in segments) == int(overall["sessions"]),
            overall["sessions"],
            sum(int(s["sessions"]) for s in segments),
        )
        add(
            "segment_buyers_sum_to_overall",
            sum(int(s["buyers"]) for s in segments) == int(overall["buyers"]),
            overall["buyers"],
            sum(int(s["buyers"]) for s in segments),
        )
        add(
            "segment_shares_sum_to_one",
            abs(sum(float(s["share"]) for s in segments) - 1.0) < 1e-9,
            1.0,
            sum(float(s["share"]) for s in segments),
        )
        rates_ok = all(
            abs(float(s["purchase_rate"]) - (int(s["buyers"]) / int(s["sessions"]))) < 1e-12
            for s in segments
            if int(s["sessions"]) > 0
        )
        add("segment_rates_equal_buyers_over_sessions", rates_ok, True, rates_ok)
        ordered = all(
            float(segments[i]["purchase_rate"]) <= float(segments[i + 1]["purchase_rate"]) + 1e-12
            for i in range(len(segments) - 1)
        )
        add("segments_ordered_by_observed_rate", ordered, True, ordered)
    return checks
