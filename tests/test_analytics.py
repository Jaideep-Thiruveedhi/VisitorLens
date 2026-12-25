"""Tests for descriptive public-demo segment profiles."""

from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.analytics import (
    build_segment_profiles,
    evaluate_public_demo_invariants,
    get_overall_summary,
    get_segment_profile,
    metric_comparison,
    validate_profile_inputs,
)
from src.config import (
    ARTIFACT_SCHEMA_VERSION,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)


@pytest.fixture
def profile_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Administrative": [0, 2, 4, 6],
            "Administrative_Duration": [0.0, 10.0, 20.0, 30.5],
            "Informational": [0, 0, 1, 1],
            "Informational_Duration": [0.0, 0.0, 5.0, 5.0],
            "ProductRelated": [1, 3, 5, 7],
            "ProductRelated_Duration": [10.0, 30.0, 50.0, 70.0],
            "BounceRates": [0.0, 0.2, 0.0, 0.0],
            "ExitRates": [0.05, 0.05, 0.02, 0.02],
            "PageValues": [0.0, 0.0, 5.0, 15.0],
            "SpecialDay": [0.0, 0.2, 0.0, 0.0],
            "Month": ["Jan", "Feb", "Mar", "Jan"],
            "OperatingSystems": ["1", "2", "1", "3"],
            "Browser": ["1", "1", "2", "2"],
            "Region": ["1", "2", "3", "4"],
            "TrafficType": ["1", "2", "1", "2"],
            "VisitorType": [
                "New_Visitor",
                "Returning_Visitor",
                "New_Visitor",
                "New_Visitor",
            ],
            "Weekend": [False, True, False, True],
            "Revenue": [0, 1, 0, 1],
        }
    )


# ---------------------------------------------------------------------------
# Profile construction
# ---------------------------------------------------------------------------
def test_build_segment_profiles_hand_checked_values(profile_frame: pd.DataFrame) -> None:
    snapshot = profile_frame.copy(deep=True)
    segment_ids = np.array([0, 0, 1, 1])

    profiles = build_segment_profiles(profile_frame, segment_ids)

    pd.testing.assert_frame_equal(profile_frame, snapshot)
    assert profiles["schema_version"] == ARTIFACT_SCHEMA_VERSION
    assert profiles["target"] == TARGET_COLUMN
    assert profiles["share_convention"] == "fraction in [0, 1]"
    assert profiles["numeric_features"] == list(NUMERIC_FEATURES)
    assert profiles["categorical_features"] == list(CATEGORICAL_FEATURES)

    overall = profiles["overall"]
    assert overall["sessions"] == 4
    assert overall["buyers"] == 2
    assert overall["purchase_rate"] == pytest.approx(0.5)
    assert overall["numeric"]["PageValues"]["mean"] == pytest.approx(5.0)
    assert overall["categorical"]["VisitorType"]["New_Visitor"] == {
        "sessions": 3,
        "share": pytest.approx(0.75),
    }
    assert overall["categorical"]["VisitorType"]["Returning_Visitor"]["share"] == pytest.approx(0.25)
    assert overall["categorical"]["Month"]["Jan"]["sessions"] == 2
    assert overall["categorical"]["Month"]["Mar"]["share"] == pytest.approx(0.25)

    assert [segment["segment_id"] for segment in profiles["segments"]] == [0, 1]
    seg0, seg1 = profiles["segments"]

    assert seg0["sessions"] == 2
    assert seg0["buyers"] == 1
    assert seg0["share"] == pytest.approx(0.5)
    assert seg0["purchase_rate"] == pytest.approx(0.5)
    assert seg0["lift_vs_overall"] == pytest.approx(1.0)
    assert seg0["numeric"]["PageValues"] == {
        "mean": 0.0,
        "median": 0.0,
        "std": 0.0,
        "min": 0.0,
        "max": 0.0,
        "q10": 0.0,
        "q25": 0.0,
        "q75": 0.0,
        "q90": 0.0,
    }
    assert seg0["numeric"]["Administrative"]["mean"] == pytest.approx(1.0)
    assert seg0["numeric"]["Administrative"]["median"] == pytest.approx(1.0)
    assert seg0["numeric"]["Administrative"]["q25"] == pytest.approx(0.5)
    assert seg0["categorical"]["VisitorType"] == {
        "New_Visitor": {"sessions": 1, "share": pytest.approx(0.5)},
        "Returning_Visitor": {"sessions": 1, "share": pytest.approx(0.5)},
    }
    assert seg0["categorical"]["Weekend"]["False"]["sessions"] == 1
    assert seg0["categorical"]["Weekend"]["True"]["share"] == pytest.approx(0.5)

    assert seg1["sessions"] == 2
    assert seg1["buyers"] == 1
    assert seg1["share"] == pytest.approx(0.5)
    assert seg1["purchase_rate"] == pytest.approx(0.5)
    page_values = seg1["numeric"]["PageValues"]
    assert page_values["mean"] == pytest.approx(10.0)
    assert page_values["median"] == pytest.approx(10.0)
    assert page_values["std"] == pytest.approx(5.0)
    assert page_values["min"] == pytest.approx(5.0)
    assert page_values["max"] == pytest.approx(15.0)
    assert page_values["q10"] == pytest.approx(6.0)
    assert page_values["q25"] == pytest.approx(7.5)
    assert page_values["q75"] == pytest.approx(12.5)
    assert page_values["q90"] == pytest.approx(14.0)
    assert seg1["categorical"]["VisitorType"] == {
        "New_Visitor": {"sessions": 2, "share": pytest.approx(1.0)}
    }


def test_profiles_are_json_serialisable_without_nan(profile_frame: pd.DataFrame) -> None:
    profiles = build_segment_profiles(profile_frame, np.array([0, 0, 1, 1]))
    text = json.dumps(profiles, allow_nan=False)
    assert json.loads(text)["segments"][1]["sessions"] == 2


def test_build_segment_profiles_accepts_integer_like_segment_arrays(
    profile_frame: pd.DataFrame,
) -> None:
    profiles = build_segment_profiles(profile_frame, np.array([0, 0, 1, 1], dtype=np.int64))
    assert len(profiles["segments"]) == 2


def test_build_segment_profiles_rejects_missing_target(profile_frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Missing target column: Revenue"):
        build_segment_profiles(profile_frame.drop(columns=["Revenue"]), np.array([0, 0, 1, 1]))


def test_build_segment_profiles_rejects_missing_profile_column(
    profile_frame: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="Missing required profile column"):
        build_segment_profiles(profile_frame.drop(columns=["Month"]), np.array([0, 0, 1, 1]))


@pytest.mark.parametrize(
    ("segment_ids", "fragment"),
    [
        ([0, 0, 1], "match the rows"),
        ([0, 0, 2, 2], "contiguous"),
        ([0, 0, 1, -1], "non-negative"),
        ([0, 0, 1, 1.5], "integer IDs"),
        ([0, 0, 1, np.nan], "integer IDs"),
    ],
)
def test_build_segment_profiles_rejects_invalid_segment_ids(
    profile_frame: pd.DataFrame, segment_ids: list[object], fragment: str
) -> None:
    with pytest.raises(ValueError, match=fragment):
        build_segment_profiles(profile_frame, np.asarray(segment_ids))


def test_build_segment_profiles_rejects_non_binary_target(profile_frame: pd.DataFrame) -> None:
    frame = profile_frame.copy()
    frame.loc[frame.index[0], "Revenue"] = 2

    with pytest.raises(ValueError, match="binary 0/1"):
        build_segment_profiles(frame, np.array([0, 0, 1, 1]))

    bool_frame = profile_frame.copy()
    bool_frame["Revenue"] = bool_frame["Revenue"].astype(bool)
    with pytest.raises(ValueError, match="must be numeric"):
        build_segment_profiles(bool_frame, np.array([0, 0, 1, 1]))


def test_build_segment_profiles_rejects_missing_categorical_values(
    profile_frame: pd.DataFrame,
) -> None:
    frame = profile_frame.copy()
    frame["Month"] = frame["Month"].astype(object)
    frame.loc[frame.index[0], "Month"] = None

    with pytest.raises(ValueError, match="Month: must not contain missing values"):
        build_segment_profiles(frame, np.array([0, 0, 1, 1]))


def test_build_segment_profiles_rejects_invalid_numeric_cluster_input(
    profile_frame: pd.DataFrame,
) -> None:
    frame = profile_frame.copy()
    frame.loc[frame.index[0], "Administrative"] = -3

    with pytest.raises(ValueError, match="Administrative"):
        build_segment_profiles(frame, np.array([0, 0, 1, 1]))


def test_build_segment_profiles_requires_dataframe(profile_frame: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match="pandas DataFrame"):
        build_segment_profiles(profile_frame.to_dict(), np.array([0, 0, 1, 1]))  # type: ignore[arg-type]


def test_validate_profile_inputs_returns_integer_segment_array(
    profile_frame: pd.DataFrame,
) -> None:
    result = validate_profile_inputs(profile_frame, np.array([0.0, 0.0, 1.0, 1.0]))
    assert result.dtype.kind == "i"
    assert result.tolist() == [0, 0, 1, 1]


# ---------------------------------------------------------------------------
# Dashboard helper functions
# ---------------------------------------------------------------------------
def _fake_numeric(values: dict[str, float]) -> dict[str, dict[str, float]]:
    statistics = ("mean", "median", "std", "min", "max", "q10", "q25", "q75", "q90")
    return {
        feature: {
            statistic: float(values.get(feature, 0.0)) for statistic in statistics
        }
        for feature in NUMERIC_FEATURES
    }


def _fake_profiles() -> dict[str, object]:
    return {
        "overall": {
            "sessions": 10,
            "buyers": 2,
            "purchase_rate": 0.2,
            "numeric": _fake_numeric(
                {
                    "ProductRelated": 20.0,
                    "PageValues": 5.0,
                    "BounceRates": 0.02,
                    "ExitRates": 0.03,
                }
            ),
        },
        "segments": [
            {
                "segment_id": 0,
                "sessions": 6,
                "buyers": 0,
                "share": 0.6,
                "purchase_rate": 0.0,
                "numeric": _fake_numeric({"PageValues": 0.0, "ProductRelated": 15.0}),
            },
            {
                "segment_id": 1,
                "sessions": 3,
                "buyers": 1,
                "share": 0.3,
                "purchase_rate": 1 / 3,
                "numeric": _fake_numeric({"PageValues": 5.0, "ProductRelated": 25.0}),
            },
            {
                "segment_id": 2,
                "sessions": 1,
                "buyers": 1,
                "share": 0.1,
                "purchase_rate": 1.0,
                "numeric": _fake_numeric({"PageValues": 20.0, "ProductRelated": 30.0}),
            },
        ],
    }


def test_get_overall_summary_reports_kpis_and_notable_segments() -> None:
    summary = get_overall_summary(_fake_profiles())

    assert summary["sessions"] == 10
    assert summary["buyers"] == 2
    assert summary["purchase_rate"] == pytest.approx(0.2)
    assert summary["segment_count"] == 3
    assert summary["average_product_pages"] == pytest.approx(20.0)
    assert summary["average_page_value"] == pytest.approx(5.0)
    assert summary["average_bounce_rate"] == pytest.approx(0.02)
    assert summary["average_exit_rate"] == pytest.approx(0.03)
    assert summary["largest_segment"] == {
        "segment_id": 0,
        "sessions": 6,
        "share": pytest.approx(0.6),
    }
    assert summary["highest_purchase_rate_segment"] == {
        "segment_id": 2,
        "purchase_rate": pytest.approx(1.0),
    }
    assert summary["lowest_purchase_rate_segment"] == {
        "segment_id": 0,
        "purchase_rate": pytest.approx(0.0),
    }


def test_get_segment_profile_returns_segment_or_helpful_error() -> None:
    profiles = _fake_profiles()
    assert get_segment_profile(profiles, 1)["sessions"] == 3
    assert get_segment_profile(profiles, "2")["segment_id"] == 2  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unknown segment_id 9"):
        get_segment_profile(profiles, 9)

    with pytest.raises(ValueError, match="must be an integer"):
        get_segment_profile(profiles, "not-a-segment")  # type: ignore[arg-type]


def test_metric_comparison_orders_by_segment_and_validates_names() -> None:
    profiles = _fake_profiles()

    rows = metric_comparison(profiles, "PageValues", statistic="median")
    assert [row["segment_id"] for row in rows] == [0, 1, 2]
    assert [row["value"] for row in rows] == [0.0, 5.0, 20.0]
    assert rows[1]["share"] == pytest.approx(0.3)
    assert rows[1]["purchase_rate"] == pytest.approx(1 / 3)
    assert rows[1]["sessions"] == 3

    with pytest.raises(ValueError, match="Unknown metric"):
        metric_comparison(profiles, "Revenue")

    with pytest.raises(ValueError, match="Unknown statistic"):
        metric_comparison(profiles, "PageValues", statistic="variance")


def test_metric_comparison_works_on_built_profiles(profile_frame: pd.DataFrame) -> None:
    profiles = build_segment_profiles(profile_frame, np.array([0, 0, 1, 1]))
    rows = metric_comparison(profiles, "ProductRelated")
    assert [row["value"] for row in rows] == [pytest.approx(2.0), pytest.approx(6.0)]
    medians = metric_comparison(profiles, "ProductRelated", statistic="median")
    assert [row["value"] for row in medians] == [pytest.approx(2.0), pytest.approx(6.0)]


def test_helpers_reject_malformed_profile_payloads() -> None:
    with pytest.raises(ValueError, match="non-empty 'segments' list"):
        get_overall_summary({"overall": {"sessions": 1}})
    with pytest.raises(ValueError, match="'overall' object"):
        get_overall_summary({"segments": [{"segment_id": 0}]})
    with pytest.raises(ValueError, match="non-empty 'segments' list"):
        metric_comparison({"segments": []}, "PageValues")


# ---------------------------------------------------------------------------
# Public-demo invariant evaluation
# ---------------------------------------------------------------------------
def _consistent_public_profiles() -> tuple[dict[str, object], dict[str, object]]:
    segments: list[dict[str, object]] = []
    sessions = [100, 100, 100, 100, 100, 100, 100]
    buyers = [1, 2, 3, 4, 5, 6, 7]
    for segment_id, (n, b) in enumerate(zip(sessions, buyers)):
        segments.append(
            {
                "segment_id": segment_id,
                "sessions": n,
                "buyers": b,
                "share": n / sum(sessions),
                "purchase_rate": b / n,
            }
        )
    profiles: dict[str, object] = {
        "overall": {"sessions": sum(sessions), "buyers": sum(buyers), "purchase_rate": sum(buyers) / sum(sessions)},
        "segments": segments,
    }
    diagnostics: dict[str, object] = {"selected_k": 7, "silhouette_best_k": 3}
    return profiles, diagnostics


def test_public_invariant_evaluator_passes_consistent_values() -> None:
    profiles, diagnostics = _consistent_public_profiles()
    checks = evaluate_public_demo_invariants(profiles, diagnostics)
    failed = [check for check in checks if not check["passed"]]
    assert not failed, failed
    assert {check["name"] for check in checks} >= {
        "seven_segments",
        "selected_k_is_7",
        "segment_sessions_sum_to_overall",
        "segment_buyers_sum_to_overall",
    }


def test_public_invariant_evaluator_flags_changed_segment_rate() -> None:
    profiles, diagnostics = _consistent_public_profiles()
    mutated = copy.deepcopy(profiles)
    mutated["segments"][6]["purchase_rate"] = 0.99  # type: ignore[index]
    checks = evaluate_public_demo_invariants(mutated, diagnostics)
    failed = {check["name"] for check in checks if not check["passed"]}
    assert "segment_rates_equal_buyers_over_sessions" in failed


def test_public_invariant_evaluator_fails_missing_values_clearly() -> None:
    checks = evaluate_public_demo_invariants({}, {})
    failed = [check for check in checks if not check["passed"]]
    assert failed


# ---------------------------------------------------------------------------
# Integration with the fresh UCI build
# ---------------------------------------------------------------------------
def test_fresh_public_build_passes_public_invariants(fresh_public_build) -> None:
    checks = evaluate_public_demo_invariants(
        fresh_public_build.segment_profiles, fresh_public_build.diagnostics
    )
    failed = [check for check in checks if not check["passed"]]
    assert not failed, failed
    assert len(checks) == 7


def test_fresh_public_profiles_are_descriptive_and_consistent(fresh_public_build) -> None:
    profiles = fresh_public_build.segment_profiles
    overall = profiles["overall"]
    assert overall["sessions"] == 12_330
    assert overall["buyers"] == 1_908
    assert overall["purchase_rate"] == pytest.approx(1908 / 12330)
    assert len(profiles["segments"]) == 7
    assert sum(segment["sessions"] for segment in profiles["segments"]) == 12_330
    assert sum(segment["buyers"] for segment in profiles["segments"]) == 1_908
    assert sum(segment["share"] for segment in profiles["segments"]) == pytest.approx(1.0)
    assert fresh_public_build.diagnostics["selected_k"] == 7
    assert fresh_public_build.diagnostics["silhouette_best_k"] == 3
    silhouette_k7 = next(
        row["silhouette"]
        for row in fresh_public_build.diagnostics["k_selection"]
        if row["k"] == 7
    )
    assert round(silhouette_k7, 4) == pytest.approx(0.3585, abs=0.0005)
