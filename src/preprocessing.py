"""Validation and preprocessing for the public UCI demo segments.

1. Select the ten numeric behaviour columns in their exact order.
2. Apply ``log1p`` to the seven skewed count/duration/value columns.
3. Standardise with a ``StandardScaler`` fitted on the UCI rows.

No clipping is performed. Negative, missing, infinite, fractional-count, or
out-of-domain values are rejected instead of silently altered.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import (
    ARTIFACT_SCHEMA_VERSION,
    CATEGORICAL_FEATURES,
    CONTINUOUS_NONNEGATIVE_FEATURES,
    COUNT_FEATURES,
    ID_COLUMN,
    K_CLUSTERS,
    LOG1P_FEATURES,
    NUMERIC_FEATURES,
    REQUIRED_TRAIN_COLUMNS,
    SEED,
    TARGET_COLUMN,
    UNIT_INTERVAL_FEATURES,
    UNTRANSFORMED_NUMERIC_FEATURES,
)


class ValidationError(ValueError):
    """Raised when training data or a session input violates the schema."""

    def __init__(self, errors: str | list[str] | tuple[str, ...]) -> None:
        if isinstance(errors, str):
            self.errors = (errors,)
        else:
            self.errors = tuple(str(error) for error in errors)
        super().__init__("; ".join(self.errors))


def _is_numeric_series(series: pd.Series) -> bool:
    """Return True for real numeric dtypes, excluding booleans."""

    return bool(
        pd.api.types.is_numeric_dtype(series.dtype)
        and not pd.api.types.is_bool_dtype(series.dtype)
    )


def _numeric_values(series: pd.Series) -> np.ndarray:
    """Convert a validated numeric series to float64, preserving missing as NaN."""

    return series.to_numpy(dtype="float64", na_value=np.nan)


def validate_cluster_features(df: pd.DataFrame) -> None:
    """Validate the ten KMeans input columns present in ``df``.

    Extra columns (``id``, target, categorical attributes, Revenue) are ignored.
    This function never reads ``Revenue``.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame for clustering features.")

    missing = [feature for feature in NUMERIC_FEATURES if feature not in df.columns]
    if missing:
        raise ValidationError(
            f"Missing required clustering feature(s): {', '.join(missing)}"
        )

    errors: list[str] = []
    for feature in NUMERIC_FEATURES:
        series = df[feature]
        if not _is_numeric_series(series):
            errors.append(f"{feature}: must be a numeric column")
            continue

        values = _numeric_values(series)
        if not np.isfinite(values).all():
            errors.append(
                f"{feature}: must contain only finite numbers (no missing or infinite values)"
            )
            continue

        if feature in COUNT_FEATURES:
            if (values < 0).any() or not np.equal(values, np.floor(values)).all():
                errors.append(f"{feature}: must contain non-negative integers")
        elif feature in CONTINUOUS_NONNEGATIVE_FEATURES:
            if (values < 0).any():
                errors.append(f"{feature}: must contain values >= 0")
        elif feature in UNIT_INTERVAL_FEATURES:
            if ((values < 0) | (values > 1)).any():
                errors.append(f"{feature}: must contain values between 0 and 1")
        else:  # pragma: no cover - guards against a future feature-list mistake
            errors.append(f"{feature}: no validation rule is configured")

    if errors:
        raise ValidationError(errors)


def load_public_dataset(path) -> pd.DataFrame:
    """Load the UCI demo CSV and normalise ``Revenue`` to numeric 0/1.

    The UCI file stores ``Revenue`` and ``Weekend`` as booleans when read by
    pandas. Clustering and profiling expect a numeric 0/1 target, so only
    ``Revenue`` is converted here; categorical profiling stringifies the
    remaining fields. The source CSV is never modified.
    """

    frame = pd.read_csv(path)
    if TARGET_COLUMN in frame.columns:
        revenue = frame[TARGET_COLUMN]
        if pd.api.types.is_bool_dtype(revenue.dtype):
            frame[TARGET_COLUMN] = revenue.astype(int)
        elif not pd.api.types.is_numeric_dtype(revenue.dtype):
            mapped = revenue.map({"True": 1, "False": 0, True: 1, False: 0})
            frame[TARGET_COLUMN] = mapped
    return frame


def validate_training_data(df: pd.DataFrame) -> None:
    """Validate the public UCI training table before artifacts are built."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame for training data.")

    missing_columns = [
        column for column in REQUIRED_TRAIN_COLUMNS if column not in df.columns
    ]
    if missing_columns:
        raise ValidationError(
            f"Training data is missing required column(s): {', '.join(missing_columns)}"
        )

    errors: list[str] = []

    try:
        validate_cluster_features(df)
    except ValidationError as exc:
        errors.extend(exc.errors)

    for column in (*CATEGORICAL_FEATURES, TARGET_COLUMN):
        if bool(df[column].isna().any()):
            errors.append(f"{column}: must not contain missing values")

    if ID_COLUMN in df.columns:
        if bool(df[ID_COLUMN].isna().any()):
            errors.append(f"{ID_COLUMN}: must not contain missing values")
        elif bool(df[ID_COLUMN].duplicated().any()):
            errors.append(f"{ID_COLUMN}: must be unique")

    target_series = df[TARGET_COLUMN]
    if not _is_numeric_series(target_series):
        errors.append(f"{TARGET_COLUMN}: must be numeric (0/1)")
    else:
        target_values = _numeric_values(target_series)
        if not np.isfinite(target_values).all() or not np.isin(
            target_values, [0.0, 1.0]
        ).all():
            errors.append(f"{TARGET_COLUMN}: must contain only binary 0/1 values")
        elif len(np.unique(target_values)) != 2:
            errors.append(
                f"{TARGET_COLUMN}: must contain both buyers (1) and non-buyers (0)"
            )

    if errors:
        raise ValidationError(errors)


def validate_session_input(session: Mapping[str, Any]) -> dict[str, float]:
    """Validate and normalise one session's ten KMeans inputs.

    Returns a dict in the exact model feature order. Counts become ``int`` and
    all other values become ``float``. ``Revenue`` and identifiers are rejected
    because they are not model inputs.
    """

    if not isinstance(session, Mapping):
        raise ValidationError(
            "Session input must be a mapping of feature names to numeric values."
        )

    errors: list[str] = []
    provided_keys = set(session.keys())
    missing = [feature for feature in NUMERIC_FEATURES if feature not in provided_keys]
    if missing:
        errors.append(f"Missing required field(s): {', '.join(missing)}")

    unknown = sorted(str(key) for key in provided_keys if key not in NUMERIC_FEATURES)
    if unknown:
        errors.append(
            "Unexpected field(s): "
            + ", ".join(unknown)
            + ". Only the ten KMeans behavioural inputs are accepted."
        )

    normalized: dict[str, float] = {}
    for feature in NUMERIC_FEATURES:
        if feature not in provided_keys:
            continue

        raw_value = session[feature]
        if isinstance(raw_value, (bool, np.bool_)) or not isinstance(
            raw_value, numbers.Real
        ):
            errors.append(f"{feature}: must be a number")
            continue

        value = float(raw_value)
        if not math.isfinite(value):
            errors.append(f"{feature}: must be finite (no NaN or infinity)")
            continue

        if feature in COUNT_FEATURES:
            if value < 0 or not value.is_integer():
                errors.append(f"{feature}: must be an integer >= 0")
                continue
            normalized[feature] = int(value)
        elif feature in CONTINUOUS_NONNEGATIVE_FEATURES:
            if value < 0:
                errors.append(f"{feature}: must be >= 0")
                continue
            normalized[feature] = value
        elif feature in UNIT_INTERVAL_FEATURES:
            if value < 0 or value > 1:
                errors.append(f"{feature}: must be between 0 and 1")
                continue
            normalized[feature] = value
        else:  # pragma: no cover - guards against a future feature-list mistake
            errors.append(f"{feature}: no validation rule is configured")

    if errors:
        raise ValidationError(errors)

    # Preserve the exact model feature order.
    return {feature: normalized[feature] for feature in NUMERIC_FEATURES}


def session_to_frame(session: Mapping[str, Any]) -> pd.DataFrame:
    """Validate one session mapping and return a one-row feature frame."""

    normalized = validate_session_input(session)
    return pd.DataFrame([normalized], columns=list(NUMERIC_FEATURES))


def build_cluster_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build the validated, log-transformed KMeans input matrix.

    Only the ten numeric clustering features are selected. ``log1p`` is applied
    to exactly the seven skewed features in the public-demo schema. The input
    frame is not modified.
    """

    validate_cluster_features(df)

    matrix = df.loc[:, list(NUMERIC_FEATURES)].astype("float64").copy()
    for feature in LOG1P_FEATURES:
        matrix[feature] = np.log1p(matrix[feature].to_numpy(dtype="float64"))

    return matrix.loc[:, list(NUMERIC_FEATURES)]


def _matrix_array(cluster_matrix: pd.DataFrame) -> np.ndarray:
    """Validate a pre-logged cluster matrix and return a float array."""

    if not isinstance(cluster_matrix, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame for the cluster matrix.")

    missing = [
        feature for feature in NUMERIC_FEATURES if feature not in cluster_matrix.columns
    ]
    if missing:
        raise ValidationError(
            f"Cluster matrix is missing feature(s): {', '.join(missing)}"
        )

    values = cluster_matrix.loc[:, list(NUMERIC_FEATURES)].to_numpy(dtype="float64")
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValidationError("Cluster matrix must contain at least one row.")
    if not np.isfinite(values).all():
        raise ValidationError("Cluster matrix must contain only finite numbers.")
    return values


def fit_scaler(cluster_matrix: pd.DataFrame) -> StandardScaler:
    """Fit a ``StandardScaler`` on a pre-logged cluster matrix."""

    values = _matrix_array(cluster_matrix)
    return StandardScaler().fit(values)


def scale_cluster_matrix(
    cluster_matrix: pd.DataFrame, scaler: StandardScaler
) -> np.ndarray:
    """Scale a pre-logged cluster matrix with a fitted ``StandardScaler``."""

    if not isinstance(scaler, StandardScaler):
        raise TypeError("scaler must be a fitted sklearn StandardScaler.")

    values = _matrix_array(cluster_matrix)
    n_expected = getattr(scaler, "n_features_in_", None)
    if n_expected != len(NUMERIC_FEATURES):
        raise ValidationError(
            f"Scaler expects {n_expected} features, but the cluster matrix has "
            f"{len(NUMERIC_FEATURES)}. Rebuild the artifacts with the project schema."
        )
    if values.shape[1] != n_expected:
        raise ValidationError(
            f"Scaler expects {n_expected} features, received {values.shape[1]}."
        )

    scaled = scaler.transform(values)
    if not np.isfinite(scaled).all():
        raise ValidationError("Scaled cluster matrix contains non-finite values.")
    return scaled


def build_feature_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Derive the artifact feature schema from validated training data."""

    validate_training_data(df)

    input_rules: dict[str, dict[str, Any]] = {}
    for feature in NUMERIC_FEATURES:
        if feature in COUNT_FEATURES:
            input_rules[feature] = {"type": "integer", "minimum": 0}
        elif feature in CONTINUOUS_NONNEGATIVE_FEATURES:
            input_rules[feature] = {"type": "number", "minimum": 0}
        elif feature in UNIT_INTERVAL_FEATURES:
            input_rules[feature] = {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
            }

    observed_ranges = {
        feature: {
            "min": float(df[feature].min()),
            "max": float(df[feature].max()),
        }
        for feature in NUMERIC_FEATURES
    }

    categorical_levels = {
        column: sorted({str(value) for value in df[column].dropna().unique()})
        for column in CATEGORICAL_FEATURES
    }

    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "clustering_features": list(NUMERIC_FEATURES),
        "log1p_features": list(LOG1P_FEATURES),
        "untransformed_features": list(UNTRANSFORMED_NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "categorical_usage": "profiling only; not KMeans inputs",
        "input_rules": input_rules,
        "observed_ranges": observed_ranges,
        "categorical_levels": categorical_levels,
        "n_clusters": K_CLUSTERS,
        "random_seed": SEED,
        "target": {
            "name": TARGET_COLUMN,
            "usage": (
                "observed purchase-rate ordering and profiling only; "
                "never a clustering input"
            ),
        },
    }
