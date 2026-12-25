"""Tests for schema validation, log1p preprocessing and scaling."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.config import (
    ARTIFACT_SCHEMA_VERSION,
    CATEGORICAL_FEATURES,
    COUNT_FEATURES,
    K_CLUSTERS,
    LOG1P_FEATURES,
    NUMERIC_FEATURES,
    SEED,
    TARGET_COLUMN,
    UNIT_INTERVAL_FEATURES,
    UNTRANSFORMED_NUMERIC_FEATURES,
)
from src.preprocessing import (
    ValidationError,
    build_cluster_matrix,
    build_feature_schema,
    fit_scaler,
    scale_cluster_matrix,
    session_to_frame,
    validate_cluster_features,
    validate_session_input,
    validate_training_data,
)


def numeric_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Administrative": [1, 2],
            "Administrative_Duration": [10.0, 20.5],
            "Informational": [0, 1],
            "Informational_Duration": [0.0, 5.0],
            "ProductRelated": [10, 25],
            "ProductRelated_Duration": [100.0, 250.0],
            "BounceRates": [0.0, 0.02],
            "ExitRates": [0.01, 0.03],
            "PageValues": [0.0, 1.5],
            "SpecialDay": [0.0, 0.2],
        }
    )


# ---------------------------------------------------------------------------
# Feature contract
# ---------------------------------------------------------------------------
def test_log1p_contract_is_exactly_seven_columns() -> None:
    assert len(LOG1P_FEATURES) == 7
    assert len(UNTRANSFORMED_NUMERIC_FEATURES) == 3
    assert LOG1P_FEATURES == (
        "Administrative",
        "Administrative_Duration",
        "Informational",
        "Informational_Duration",
        "ProductRelated",
        "ProductRelated_Duration",
        "PageValues",
    )
    assert UNTRANSFORMED_NUMERIC_FEATURES == ("BounceRates", "ExitRates", "SpecialDay")
    assert set(LOG1P_FEATURES).isdisjoint(UNTRANSFORMED_NUMERIC_FEATURES)
    assert LOG1P_FEATURES + UNTRANSFORMED_NUMERIC_FEATURES != NUMERIC_FEATURES  # order differs
    assert set(LOG1P_FEATURES) | set(UNTRANSFORMED_NUMERIC_FEATURES) == set(NUMERIC_FEATURES)
    assert TARGET_COLUMN not in NUMERIC_FEATURES
    assert len(NUMERIC_FEATURES) == 10


# ---------------------------------------------------------------------------
# Cluster matrix
# ---------------------------------------------------------------------------
def test_build_cluster_matrix_applies_log1p_to_exact_columns_without_mutation() -> None:
    raw = numeric_frame().assign(Revenue=[1, 0], note=["a", "b"])
    snapshot = raw.copy(deep=True)

    matrix = build_cluster_matrix(raw)

    assert list(matrix.columns) == list(NUMERIC_FEATURES)
    for feature in LOG1P_FEATURES:
        np.testing.assert_allclose(
            matrix[feature].to_numpy(dtype=float),
            np.log1p(raw[feature].to_numpy(dtype=float)),
            rtol=0,
            atol=1e-15,
        )
    for feature in UNTRANSFORMED_NUMERIC_FEATURES:
        np.testing.assert_array_equal(
            matrix[feature].to_numpy(dtype=float),
            raw[feature].to_numpy(dtype=float),
        )
    # Raw frame is untouched (no in-place log1p or column drops).
    pd.testing.assert_frame_equal(raw, snapshot)


def test_build_cluster_matrix_ignores_target_and_extra_columns() -> None:
    first = numeric_frame().assign(Revenue=[1, 0], Month=["Jan", "Feb"])
    second = numeric_frame().assign(Revenue=[0, 1], Month=["Dec", "Nov"])

    pd.testing.assert_frame_equal(build_cluster_matrix(first), build_cluster_matrix(second))


def test_build_cluster_matrix_returns_float64() -> None:
    matrix = build_cluster_matrix(numeric_frame())
    assert all(dtype == np.dtype("float64") for dtype in matrix.dtypes)


@pytest.mark.parametrize(
    ("column", "values", "fragment"),
    [
        ("PageValues", [np.nan, 1.0], "PageValues: must contain only finite"),
        ("PageValues", [np.inf, 1.0], "PageValues: must contain only finite"),
        ("Administrative", [-1, 2], "Administrative: must contain non-negative integers"),
        ("Administrative", [1.5, 2.0], "Administrative: must contain non-negative integers"),
        ("Administrative_Duration", [-0.1, 20.5], "Administrative_Duration: must contain values >= 0"),
        ("ProductRelated", [10.0, 2.5], "ProductRelated: must contain non-negative integers"),
        ("BounceRates", [0.0, 1.1], "BounceRates: must contain values between 0 and 1"),
        ("ExitRates", [-0.01, 0.03], "ExitRates: must contain values between 0 and 1"),
        ("SpecialDay", [0.0, 1.2], "SpecialDay: must contain values between 0 and 1"),
        ("Administrative", [True, False], "Administrative: must be a numeric column"),
        ("PageValues", ["x", "y"], "PageValues: must be a numeric column"),
    ],
)
def test_build_cluster_matrix_rejects_invalid_numeric_values(
    column: str, values: list[object], fragment: str
) -> None:
    frame = numeric_frame()
    frame[column] = values

    with pytest.raises(ValidationError, match=re.escape(fragment)):
        build_cluster_matrix(frame)


def test_build_cluster_matrix_rejects_missing_feature() -> None:
    frame = numeric_frame().drop(columns=["Informational"])

    with pytest.raises(
        ValidationError, match=re.escape("Missing required clustering feature(s): Informational")
    ):
        build_cluster_matrix(frame)


def test_validate_cluster_features_ignores_revenue_and_other_columns() -> None:
    frame = numeric_frame()
    validate_cluster_features(frame)
    validate_cluster_features(frame.assign(Revenue=[1, 0], id=[10, 11], Month=["Jan", "Feb"]))


def test_validate_cluster_features_requires_dataframe() -> None:
    with pytest.raises(TypeError, match="pandas DataFrame"):
        validate_cluster_features([1, 2, 3])  # type: ignore[arg-type]


def test_invalid_count_and_unit_feature_sets_are_disjoint() -> None:
    assert set(COUNT_FEATURES) <= set(LOG1P_FEATURES)
    assert set(UNIT_INTERVAL_FEATURES) == set(UNTRANSFORMED_NUMERIC_FEATURES)


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------
def test_fit_and_scale_cluster_matrix_matches_manual_standard_scaler() -> None:
    frame = pd.DataFrame(
        {
            "Administrative": [0, 1, 2],
            "Administrative_Duration": [0.0, 12.0, 60.0],
            "Informational": [0, 0, 1],
            "Informational_Duration": [0.0, 0.0, 8.0],
            "ProductRelated": [5, 10, 30],
            "ProductRelated_Duration": [20.0, 100.0, 500.0],
            "BounceRates": [0.0, 0.01, 0.05],
            "ExitRates": [0.01, 0.02, 0.04],
            "PageValues": [0.0, 0.0, 4.0],
            "SpecialDay": [0.0, 0.0, 0.2],
        }
    )
    matrix = build_cluster_matrix(frame)
    snapshot = matrix.copy(deep=True)

    scaler = fit_scaler(matrix)
    scaled = scale_cluster_matrix(matrix, scaler)

    expected = StandardScaler().fit_transform(matrix.to_numpy(dtype="float64"))
    assert isinstance(scaler, StandardScaler)
    np.testing.assert_allclose(scaled, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(scaled.std(axis=0), 1.0, atol=1e-12)
    pd.testing.assert_frame_equal(matrix, snapshot)


def test_scale_cluster_matrix_validates_arguments() -> None:
    matrix = build_cluster_matrix(numeric_frame())

    with pytest.raises(TypeError, match="StandardScaler"):
        scale_cluster_matrix(matrix, object())  # type: ignore[arg-type]

    wrong_scaler = StandardScaler().fit(np.ones((3, len(NUMERIC_FEATURES) - 1)))
    with pytest.raises(ValidationError, match="Scaler expects 9 features"):
        scale_cluster_matrix(matrix, wrong_scaler)

    with pytest.raises(TypeError, match="pandas DataFrame"):
        fit_scaler(matrix.to_numpy())  # type: ignore[arg-type]

    empty = matrix.iloc[0:0]
    with pytest.raises(ValidationError, match="at least one row"):
        fit_scaler(empty)

    bad = matrix.copy()
    bad.loc[bad.index[0], "PageValues"] = np.nan
    with pytest.raises(ValidationError, match="only finite"):
        fit_scaler(bad)


def test_scale_cluster_matrix_is_fitted_only_on_training_rows() -> None:
    train = numeric_frame().mul([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    extra_row = numeric_frame().iloc[[0]].copy()
    extra_row["ProductRelated"] = 999
    extra_row["ProductRelated_Duration"] = 99999.0

    scaler = fit_scaler(build_cluster_matrix(train))
    before = scaler.transform(build_cluster_matrix(train).to_numpy(dtype="float64"))
    after = scaler.transform(build_cluster_matrix(pd.concat([train, extra_row], ignore_index=True)).to_numpy(dtype="float64"))

    np.testing.assert_array_equal(after[: len(train)], before)
    np.testing.assert_allclose(scaler.mean_, build_cluster_matrix(train).to_numpy(dtype="float64").mean(axis=0))


# ---------------------------------------------------------------------------
# Session input validation
# ---------------------------------------------------------------------------
def test_validate_session_input_accepts_valid_values_in_any_key_order(
    valid_session: dict[str, int | float],
) -> None:
    shuffled = dict(reversed(list(valid_session.items())))

    normalized = validate_session_input(shuffled)

    assert list(normalized.keys()) == list(NUMERIC_FEATURES)
    assert type(normalized["Administrative"]) is int
    assert type(normalized["ProductRelated"]) is int
    assert type(normalized["PageValues"]) is float
    assert normalized == {feature: valid_session[feature] for feature in NUMERIC_FEATURES}

    frame = session_to_frame(shuffled)
    assert list(frame.columns) == list(NUMERIC_FEATURES)
    assert len(frame) == 1
    assert frame.iloc[0]["ProductRelated"] == valid_session["ProductRelated"]


def test_validate_session_input_accepts_numpy_real_numbers(
    valid_session: dict[str, int | float],
) -> None:
    session = {
        key: (np.int64(value) if isinstance(value, int) else np.float64(value))
        for key, value in valid_session.items()
    }

    normalized = validate_session_input(session)

    assert normalized["Administrative"] == valid_session["Administrative"]


@pytest.mark.parametrize(
    ("field", "value", "fragment"),
    [
        ("Administrative", 1.5, "Administrative: must be an integer >= 0"),
        ("Administrative", -1, "Administrative: must be an integer >= 0"),
        ("Administrative", True, "Administrative: must be a number"),
        ("ProductRelated", "25", "ProductRelated: must be a number"),
        ("PageValues", float("nan"), "PageValues: must be finite"),
        ("PageValues", float("inf"), "PageValues: must be finite"),
        ("PageValues", -0.1, "PageValues: must be >= 0"),
        ("ProductRelated_Duration", -1.0, "ProductRelated_Duration: must be >= 0"),
        ("BounceRates", 1.5, "BounceRates: must be between 0 and 1"),
        ("SpecialDay", -0.5, "SpecialDay: must be between 0 and 1"),
    ],
)
def test_validate_session_input_rejects_invalid_values(
    valid_session: dict[str, int | float], field: str, value: object, fragment: str
) -> None:
    session = dict(valid_session)
    session[field] = value  # type: ignore[assignment]

    with pytest.raises(ValidationError, match=re.escape(fragment)):
        validate_session_input(session)


def test_validate_session_input_rejects_missing_fields(
    valid_session: dict[str, int | float],
) -> None:
    session = dict(valid_session)
    session.pop("PageValues")
    session.pop("ExitRates")

    with pytest.raises(ValidationError, match="Missing required field") as excinfo:
        validate_session_input(session)

    assert "PageValues" in str(excinfo.value)
    assert "ExitRates" in str(excinfo.value)


@pytest.mark.parametrize("extra_key", ["Revenue", "id", "Month", "segment"])
def test_validate_session_input_rejects_non_model_fields(
    valid_session: dict[str, int | float], extra_key: str
) -> None:
    session = dict(valid_session)
    session[extra_key] = 1

    with pytest.raises(ValidationError, match="Unexpected field"):
        validate_session_input(session)


def test_validate_session_input_aggregates_multiple_errors(
    valid_session: dict[str, int | float],
) -> None:
    session = dict(valid_session)
    session["Administrative"] = -5
    session["BounceRates"] = 2.0

    with pytest.raises(ValidationError) as excinfo:
        validate_session_input(session)

    assert len(excinfo.value.errors) == 2
    assert "Administrative" in str(excinfo.value)
    assert "BounceRates" in str(excinfo.value)


def test_validate_session_input_requires_mapping() -> None:
    with pytest.raises(ValidationError, match="mapping"):
        validate_session_input([1, 2, 3])  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Training schema
# ---------------------------------------------------------------------------
def test_validate_training_data_accepts_synthetic_valid_frame(synthetic_frame: pd.DataFrame) -> None:
    snapshot = synthetic_frame.copy(deep=True)
    validate_training_data(synthetic_frame)
    pd.testing.assert_frame_equal(synthetic_frame, snapshot)


def test_validate_training_data_rejects_missing_columns(synthetic_frame: pd.DataFrame) -> None:
    frame = synthetic_frame.drop(columns=["Revenue"])

    with pytest.raises(ValidationError, match=re.escape("missing required column(s): Revenue")):
        validate_training_data(frame)


def test_validate_training_data_rejects_duplicate_ids(synthetic_frame: pd.DataFrame) -> None:
    frame = synthetic_frame.copy()
    frame.loc[frame.index[1], "id"] = frame.loc[frame.index[0], "id"]

    with pytest.raises(ValidationError, match="id: must be unique"):
        validate_training_data(frame)


def test_validate_training_data_rejects_missing_categorical_values(
    synthetic_frame: pd.DataFrame,
) -> None:
    frame = synthetic_frame.copy()
    frame["Month"] = frame["Month"].astype(object)
    frame.loc[frame.index[0], "Month"] = None

    with pytest.raises(ValidationError, match="Month: must not contain missing values"):
        validate_training_data(frame)


@pytest.mark.parametrize(
    ("revenue", "fragment"),
    [
        (lambda series: pd.Series(0, index=series.index), "must contain both buyers"),
        (lambda series: series.where(series.index != 0, 2), "must contain only binary 0/1"),
        (lambda series: series.astype(bool), "must be numeric"),
    ],
)
def test_validate_training_data_rejects_invalid_target(
    synthetic_frame: pd.DataFrame, revenue, fragment: str
) -> None:
    frame = synthetic_frame.copy()
    frame["Revenue"] = revenue(frame["Revenue"])

    with pytest.raises(ValidationError, match=re.escape(fragment)):
        validate_training_data(frame)


def test_validate_training_data_reports_numeric_and_categorical_errors_together(
    synthetic_frame: pd.DataFrame,
) -> None:
    frame = synthetic_frame.copy()
    frame["Month"] = frame["Month"].astype(object)
    frame.loc[frame.index[0], "Month"] = None
    frame.loc[frame.index[0], "PageValues"] = -1.0

    with pytest.raises(ValidationError) as excinfo:
        validate_training_data(frame)

    message = str(excinfo.value)
    assert "PageValues" in message
    assert "Month" in message


def test_validate_training_data_requires_dataframe() -> None:
    with pytest.raises(TypeError, match="pandas DataFrame"):
        validate_training_data({"Revenue": [0, 1]})  # type: ignore[arg-type]


def test_build_feature_schema_reflects_training_frame(synthetic_frame: pd.DataFrame) -> None:
    schema = build_feature_schema(synthetic_frame)

    assert schema["schema_version"] == ARTIFACT_SCHEMA_VERSION
    assert schema["clustering_features"] == list(NUMERIC_FEATURES)
    assert schema["log1p_features"] == list(LOG1P_FEATURES)
    assert schema["untransformed_features"] == list(UNTRANSFORMED_NUMERIC_FEATURES)
    assert schema["categorical_features"] == list(CATEGORICAL_FEATURES)
    assert schema["categorical_usage"] == "profiling only; not KMeans inputs"
    assert schema["n_clusters"] == K_CLUSTERS
    assert schema["random_seed"] == SEED
    assert schema["target"]["name"] == TARGET_COLUMN
    assert "never a clustering input" in schema["target"]["usage"]
    assert schema["input_rules"]["Administrative"] == {"type": "integer", "minimum": 0}
    assert schema["input_rules"]["PageValues"] == {"type": "number", "minimum": 0}
    assert schema["input_rules"]["BounceRates"] == {
        "type": "number",
        "minimum": 0,
        "maximum": 1,
    }
    assert list(schema["input_rules"]) == list(NUMERIC_FEATURES)
    for feature in NUMERIC_FEATURES:
        assert schema["observed_ranges"][feature] == {
            "min": float(synthetic_frame[feature].min()),
            "max": float(synthetic_frame[feature].max()),
        }
    assert schema["categorical_levels"]["VisitorType"] == [
        "New_Visitor",
        "Returning_Visitor",
    ]
    assert schema["categorical_levels"]["Month"] == sorted(synthetic_frame["Month"].unique())


def test_public_uci_frame_passes_schema_validation(public_df: pd.DataFrame) -> None:
    validate_training_data(public_df)
    schema = build_feature_schema(public_df)
    assert schema["observed_ranges"]["PageValues"]["max"] > 0
