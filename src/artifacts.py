"""Build, save, validate and load VisitorLens clustering artifacts.

The application loads a frozen artifact bundle and never refits preprocessing
or KMeans at startup. The public artifacts are fitted only on the UCI demo
dataset and are stored separately under ``models/public_demo/``.

Security note
-------------
``joblib.load`` deserialises pickle payloads. Only load artifacts that were
produced locally by ``scripts/build_artifacts.py`` from the verified UCI
dataset, or from this repository's published public-demo artifact set.
"""

from __future__ import annotations

import json
import math
import os
import platform
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .analytics import build_segment_profiles
from .config import (
    ARTIFACT_FILENAMES,
    ARTIFACT_SCHEMA_VERSION,
    CATEGORICAL_FEATURES,
    DEFAULT_MODELS_DIR,
    JSON_ARTIFACT_FIELDS,
    K_CLUSTERS,
    K_DIAGNOSTIC_RANGE,
    KMEANS_N_INIT,
    LOG1P_FEATURES,
    NUMERIC_FEATURES,
    PUBLIC_DATASET_CITATION,
    PUBLIC_DATASET_DOI,
    PUBLIC_DATASET_LICENCE,
    PUBLIC_DATASET_NAME,
    PUBLIC_DATASET_SOURCE_URL,
    SEED,
    SEGMENT_LABELS,
    SILHOUETTE_CHUNK_SIZE,
    SILHOUETTE_SAMPLE_SIZE,
    TARGET_COLUMN,
    UNTRANSFORMED_NUMERIC_FEATURES,
)
from .preprocessing import (
    build_cluster_matrix,
    build_feature_schema,
    fit_scaler,
    scale_cluster_matrix,
    validate_training_data,
)
from .segmentation import (
    assign_scaled_clusters,
    compute_k_diagnostics,
    fit_final_kmeans,
    order_segments_by_purchase_rate,
)


class ArtifactError(RuntimeError):
    """Raised when artifacts are missing, corrupt or inconsistent."""


# ---------------------------------------------------------------------------
# Artifact payloads
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BuiltArtifacts:
    """In-memory result of fitting the frozen segmentation pipeline."""

    scaler: StandardScaler
    kmeans: KMeans
    raw_to_segment: tuple[int, ...]
    segment_to_raw: tuple[int, ...]
    segment_ids: np.ndarray
    feature_schema: dict[str, Any]
    segment_profiles: dict[str, Any]
    diagnostics: dict[str, Any]
    mapping: dict[str, Any]
    metadata: dict[str, Any]

    def json_payloads(self) -> dict[str, dict[str, Any]]:
        """Return JSON artifacts keyed by their filename."""

        return {
            "segment_mapping.json": self.mapping,
            "feature_schema.json": self.feature_schema,
            "segment_profiles.json": self.segment_profiles,
            "diagnostics.json": self.diagnostics,
            "artifact_metadata.json": self.metadata,
        }

    def to_bundle(self) -> "ArtifactBundle":
        """Create a loaded-bundle view without touching the filesystem."""

        return ArtifactBundle(
            scaler=self.scaler,
            kmeans=self.kmeans,
            raw_to_segment=self.raw_to_segment,
            segment_to_raw=self.segment_to_raw,
            segment_labels=tuple(str(label) for label in self.mapping["segment_labels"]),
            raw_cluster_purchase_rates=tuple(
                float(value) for value in self.mapping["raw_cluster_purchase_rates"]
            ),
            segment_purchase_rates=tuple(
                float(value) for value in self.mapping["segment_purchase_rates"]
            ),
            feature_schema=self.feature_schema,
            segment_profiles=self.segment_profiles,
            diagnostics=self.diagnostics,
            metadata=self.metadata,
            mapping=self.mapping,
            models_dir=None,
        )


@dataclass(frozen=True)
class ArtifactBundle:
    """Validated clustering artifacts loaded for read-only inference.

    ``raw_to_segment`` is indexed by raw KMeans cluster ID. ``segment_labels``
    is indexed by ordered segment ID (0-6).
    """

    scaler: StandardScaler
    kmeans: KMeans
    raw_to_segment: tuple[int, ...]
    segment_to_raw: tuple[int, ...]
    segment_labels: tuple[str, ...]
    raw_cluster_purchase_rates: tuple[float, ...]
    segment_purchase_rates: tuple[float, ...]
    feature_schema: dict[str, Any]
    segment_profiles: dict[str, Any]
    diagnostics: dict[str, Any]
    metadata: dict[str, Any]
    mapping: dict[str, Any]
    models_dir: Path | None = None


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------
def _build_metadata(
    df: pd.DataFrame,
    *,
    train_sha256: str | None,
    generated_at_utc: str,
) -> dict[str, Any]:
    target = df[TARGET_COLUMN].to_numpy(dtype=np.float64)
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "artifact_set": "VisitorLens clustering artifacts",
        "generated_at_utc": generated_at_utc,
        "private": False,
        "public_demo": True,
        "dataset": {
            "name": PUBLIC_DATASET_NAME,
            "source": "UCI Machine Learning Repository, dataset 468",
            "source_url": PUBLIC_DATASET_SOURCE_URL,
            "doi": PUBLIC_DATASET_DOI,
            "licence": PUBLIC_DATASET_LICENCE,
            "citation": PUBLIC_DATASET_CITATION,
            "sha256": train_sha256,
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "sessions": int(len(df)),
            "buyers": int(target.sum()),
            "purchase_rate": float(target.mean()),
        },
        "methodology": {
            "clustering_features": list(NUMERIC_FEATURES),
            "log1p_features": list(LOG1P_FEATURES),
            "untransformed_numeric_features": list(UNTRANSFORMED_NUMERIC_FEATURES),
            "categorical_usage": "profiling only; never KMeans inputs",
            "scaler": "StandardScaler fitted on the training cluster matrix",
            "kmeans": {
                "n_clusters": K_CLUSTERS,
                "n_init": KMEANS_N_INIT,
                "random_state": SEED,
            },
            "diagnostics_k_range": [min(K_DIAGNOSTIC_RANGE), max(K_DIAGNOSTIC_RANGE)],
            "silhouette_sample_size": SILHOUETTE_SAMPLE_SIZE,
            "silhouette_chunk_size": SILHOUETTE_CHUNK_SIZE,
            "segment_ordering": (
                "ascending observed training purchase rate (Revenue is used "
                "only for ordering and profiling, never as a clustering input)"
            ),
            "target_usage": "observed purchase-rate ordering and profiling only",
            "inference": "load frozen artifacts; never retrain at app startup",
            "caveat": (
                "These are exploratory behavioural segments fitted on the UCI "
                "demo dataset, not definitive personas. Observed segment "
                "purchase rates are descriptive, not causal or individual "
                "purchase probabilities."
            ),
        },
        "libraries": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "artifact_files": list(ARTIFACT_FILENAMES),
    }


def build_artifacts(
    df: pd.DataFrame,
    *,
    train_sha256: str | None = None,
    generated_at_utc: str | None = None,
) -> BuiltArtifacts:
    """Fit the frozen segmentation pipeline and assemble all artifact payloads.

    The public demo fixes ``k`` at :data:`K_CLUSTERS` by specification.
    Diagnostics for k=2..10 are recorded honestly in the payload, including
    the silhouette-best k, but they do not change the specified demo model.
    """

    validate_training_data(df)

    cluster_matrix = build_cluster_matrix(df)
    scaler = fit_scaler(cluster_matrix)
    X_scaled = scale_cluster_matrix(cluster_matrix, scaler)

    k_rows = compute_k_diagnostics(
        X_scaled,
        k_values=K_DIAGNOSTIC_RANGE,
        sample_size=SILHOUETTE_SAMPLE_SIZE,
        random_state=SEED,
        n_init=KMEANS_N_INIT,
        chunk_size=SILHOUETTE_CHUNK_SIZE,
    )
    silhouette_best_k = int(
        max(k_rows, key=lambda row: (float(row["silhouette"]), -int(row["k"])))["k"]
    )
    kmeans = fit_final_kmeans(X_scaled)
    raw_labels = np.asarray(kmeans.labels_, dtype=int)
    target = df[TARGET_COLUMN].to_numpy(dtype=np.float64)
    raw_to_segment, segment_to_raw, raw_rates, ordered_rates = (
        order_segments_by_purchase_rate(raw_labels, target, n_clusters=K_CLUSTERS)
    )
    raw_to_segment_tuple = tuple(int(value) for value in raw_to_segment)
    segment_to_raw_tuple = tuple(int(value) for value in segment_to_raw)

    segment_ids = assign_scaled_clusters(X_scaled, kmeans, raw_to_segment_tuple)
    expected_ids = np.asarray(raw_to_segment_tuple, dtype=int)[raw_labels]
    if not np.array_equal(segment_ids, expected_ids):
        raise ArtifactError(
            "Nearest-centroid assignment disagreed with the fitted KMeans labels."
        )

    profiles = build_segment_profiles(df, segment_ids)
    feature_schema = build_feature_schema(df)

    raw_cluster_sessions = [int((raw_labels == cluster).sum()) for cluster in range(K_CLUSTERS)]
    segment_sessions = [int((segment_ids == segment).sum()) for segment in range(K_CLUSTERS)]

    selected_row = next(row for row in k_rows if int(row["k"]) == K_CLUSTERS)
    diagnostics: dict[str, Any] = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "selected_k": K_CLUSTERS,
        "silhouette_best_k": silhouette_best_k,
        "selection_rule": (
            "Public demo fixes k=7 by specification. Diagnostics for k=2..10 "
            "are recorded, including silhouette_best_k, but do not override "
            "the specified seven-cluster demo model."
        ),
        "silhouette_method": {
            "metric": "euclidean",
            "sampling": (
                "RandomState(random_state).permutation(n)[:sample_size], "
                "matching sklearn.metrics.silhouette_score(sample_size=...)"
            ),
            "sample_size": SILHOUETTE_SAMPLE_SIZE,
            "random_state": SEED,
            "chunk_size": SILHOUETTE_CHUNK_SIZE,
            "note": (
                "Computed in memory-safe row chunks; mathematically equivalent "
                "to scikit-learn's sampled silhouette calculation."
            ),
        },
        "k_selection": k_rows,
        "selected_model": {
            "k": K_CLUSTERS,
            "n_init": KMEANS_N_INIT,
            "random_state": SEED,
            "inertia": float(kmeans.inertia_),
            "n_iter": int(kmeans.n_iter_),
            "silhouette": float(selected_row["silhouette"]),
            "raw_cluster_sessions": raw_cluster_sessions,
            "segment_sessions": segment_sessions,
            "raw_cluster_purchase_rates": [float(value) for value in raw_rates],
            "segment_purchase_rates": [float(value) for value in ordered_rates],
        },
        "interpretation": (
            f"Sampled silhouettes for k=2..10 range "
            f"{min(float(row['silhouette']) for row in k_rows):.4f}–"
            f"{max(float(row['silhouette']) for row in k_rows):.4f}; the "
            f"silhouette-best diagnostic k is {silhouette_best_k}. The public "
            "demo nevertheless fixes k=7 by specification. Treat segments as "
            "exploratory behavioural groups, not separated personas. Observed "
            "purchase rates are descriptive UCI outcomes, not causal or "
            "individual probabilities."
        ),
    }

    mapping: dict[str, Any] = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "n_clusters": K_CLUSTERS,
        "indexing": (
            "raw_to_segment and raw_cluster_purchase_rates are indexed by raw "
            "KMeans cluster ID; segment_to_raw, segment_purchase_rates and "
            "segment_labels are indexed by ordered segment ID 0..6"
        ),
        "ordering": "ascending observed training purchase rate",
        "target_used_for_ordering": TARGET_COLUMN,
        "note": (
            "Revenue is used only to order raw KMeans clusters for reporting "
            "and profiling. It is never a clustering input."
        ),
        "raw_to_segment": list(raw_to_segment_tuple),
        "segment_to_raw": list(segment_to_raw_tuple),
        "raw_cluster_purchase_rates": [float(value) for value in raw_rates],
        "segment_purchase_rates": [float(value) for value in ordered_rates],
        "segment_labels": [SEGMENT_LABELS[index] for index in range(K_CLUSTERS)],
    }

    generated_at = (
        generated_at_utc
        if generated_at_utc is not None
        else datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    metadata = _build_metadata(
        df,
        train_sha256=train_sha256,
        generated_at_utc=generated_at,
    )

    return BuiltArtifacts(
        scaler=scaler,
        kmeans=kmeans,
        raw_to_segment=raw_to_segment_tuple,
        segment_to_raw=segment_to_raw_tuple,
        segment_ids=segment_ids,
        feature_schema=feature_schema,
        segment_profiles=profiles,
        diagnostics=diagnostics,
        mapping=mapping,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    descriptor, temp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(temp_name, path)
    except BaseException:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise


def _write_joblib_atomic(path: Path, obj: Any) -> None:
    descriptor, temp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    try:
        joblib.dump(obj, temp_name)
        os.replace(temp_name, path)
    except BaseException:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise


def save_artifacts(
    built: BuiltArtifacts, models_dir: str | os.PathLike[str] = DEFAULT_MODELS_DIR
) -> list[Path]:
    """Write all seven artifacts atomically into ``models_dir``."""

    if not isinstance(built, BuiltArtifacts):
        raise TypeError("Expected a BuiltArtifacts instance.")

    directory = Path(models_dir)
    directory.mkdir(parents=True, exist_ok=True)

    payloads = built.json_payloads()
    missing = [name for name in JSON_ARTIFACT_FIELDS if name not in payloads]
    if missing:
        raise ArtifactError(f"Cannot save artifacts; missing payload(s): {missing}")

    # Serialise every JSON payload before touching existing files.
    for name, payload in payloads.items():
        json.dumps(payload, ensure_ascii=False, allow_nan=False)

    _write_joblib_atomic(directory / "scaler.joblib", built.scaler)
    _write_joblib_atomic(directory / "kmeans.joblib", built.kmeans)
    for name, payload in payloads.items():
        _write_json_atomic(directory / name, payload)

    return [directory / name for name in ARTIFACT_FILENAMES]


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------
def _require_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ArtifactError(f"{name}: expected a number, received {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ArtifactError(f"{name}: expected a finite number, received {value!r}.")
    return number


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ArtifactError(f"{name}: expected an integer, received {value!r}.")
    return value


def _require_dict(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ArtifactError(f"{name}: expected a JSON object.")
    return value


def _validate_scaler(scaler: Any) -> None:
    if not isinstance(scaler, StandardScaler):
        raise ArtifactError(
            "scaler.joblib does not contain a scikit-learn StandardScaler."
        )
    mean = getattr(scaler, "mean_", None)
    scale = getattr(scaler, "scale_", None)
    if mean is None or scale is None:
        raise ArtifactError("scaler.joblib contains an unfitted StandardScaler.")
    mean_array = np.asarray(mean, dtype=np.float64)
    scale_array = np.asarray(scale, dtype=np.float64)
    expected_shape = (len(NUMERIC_FEATURES),)
    if mean_array.shape != expected_shape or scale_array.shape != expected_shape:
        raise ArtifactError(
            "scaler.joblib was fitted with unexpected feature dimensions; "
            f"expected {expected_shape}, received mean {mean_array.shape} and "
            f"scale {scale_array.shape}."
        )
    if getattr(scaler, "n_features_in_", None) != len(NUMERIC_FEATURES):
        raise ArtifactError(
            "scaler.joblib feature count does not match the ten clustering features."
        )
    if not np.isfinite(mean_array).all() or not np.isfinite(scale_array).all():
        raise ArtifactError("scaler.joblib contains non-finite parameters.")
    if not (scale_array > 0).all():
        raise ArtifactError("scaler.joblib contains non-positive scale values.")


def _validate_kmeans(kmeans: Any) -> None:
    if not isinstance(kmeans, KMeans):
        raise ArtifactError("kmeans.joblib does not contain a scikit-learn KMeans.")
    centers = getattr(kmeans, "cluster_centers_", None)
    if centers is None:
        raise ArtifactError("kmeans.joblib contains an unfitted KMeans model.")
    centers_array = np.asarray(centers, dtype=np.float64)
    expected_shape = (K_CLUSTERS, len(NUMERIC_FEATURES))
    if centers_array.shape != expected_shape:
        raise ArtifactError(
            f"kmeans.joblib cluster centers have shape {centers_array.shape}; "
            f"expected {expected_shape}."
        )
    if not np.isfinite(centers_array).all():
        raise ArtifactError("kmeans.joblib contains non-finite cluster centers.")
    if getattr(kmeans, "n_clusters", K_CLUSTERS) != K_CLUSTERS:
        raise ArtifactError(
            f"kmeans.joblib n_clusters is {getattr(kmeans, 'n_clusters', None)!r}; "
            f"expected {K_CLUSTERS}."
        )


def _validate_int_list(value: Any, name: str, *, expected_length: int) -> list[int]:
    if not isinstance(value, list) or len(value) != expected_length:
        raise ArtifactError(
            f"{name}: expected a list of {expected_length} integers."
        )
    return [_require_int(item, f"{name}[{index}]") for index, item in enumerate(value)]


def _validate_rate_list(value: Any, name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != K_CLUSTERS:
        raise ArtifactError(
            f"{name}: expected a list of {K_CLUSTERS} observed purchase rates."
        )
    rates = [_require_number(item, f"{name}[{index}]") for index, item in enumerate(value)]
    if any(rate < 0.0 or rate > 1.0 for rate in rates):
        raise ArtifactError(f"{name}: observed purchase rates must be in [0, 1].")
    return rates


def _validate_mapping_payload(
    payload: dict[str, Any],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[str, ...], tuple[float, ...], tuple[float, ...]]:
    if payload.get("n_clusters") != K_CLUSTERS:
        raise ArtifactError(
            f"segment_mapping.json: n_clusters must be {K_CLUSTERS}, "
            f"received {payload.get('n_clusters')!r}."
        )

    raw_to_segment = _validate_int_list(
        payload.get("raw_to_segment"),
        "segment_mapping.json raw_to_segment",
        expected_length=K_CLUSTERS,
    )
    segment_to_raw = _validate_int_list(
        payload.get("segment_to_raw"),
        "segment_mapping.json segment_to_raw",
        expected_length=K_CLUSTERS,
    )
    expected_ids = list(range(K_CLUSTERS))
    if sorted(raw_to_segment) != expected_ids:
        raise ArtifactError(
            "segment_mapping.json raw_to_segment must be a permutation of 0..6."
        )
    if sorted(segment_to_raw) != expected_ids:
        raise ArtifactError(
            "segment_mapping.json segment_to_raw must be a permutation of 0..6."
        )
    for raw_cluster, segment_id in enumerate(raw_to_segment):
        if segment_to_raw[segment_id] != raw_cluster:
            raise ArtifactError(
                "segment_mapping.json raw_to_segment and segment_to_raw are not inverses."
            )

    labels = payload.get("segment_labels")
    if (
        not isinstance(labels, list)
        or len(labels) != K_CLUSTERS
        or any(not isinstance(label, str) or not label.strip() for label in labels)
    ):
        raise ArtifactError(
            f"segment_mapping.json segment_labels must contain {K_CLUSTERS} non-empty strings."
        )

    raw_rates = _validate_rate_list(
        payload.get("raw_cluster_purchase_rates"),
        "segment_mapping.json raw_cluster_purchase_rates",
    )
    segment_rates = _validate_rate_list(
        payload.get("segment_purchase_rates"),
        "segment_mapping.json segment_purchase_rates",
    )
    for segment_id in range(K_CLUSTERS):
        raw_cluster = segment_to_raw[segment_id]
        if not math.isclose(
            segment_rates[segment_id], raw_rates[raw_cluster], rel_tol=0.0, abs_tol=1e-12
        ):
            raise ArtifactError(
                "segment_mapping.json ordered purchase rates are inconsistent "
                "with the raw cluster rates."
            )
    for index in range(K_CLUSTERS - 1):
        if segment_rates[index] > segment_rates[index + 1] + 1e-12:
            raise ArtifactError(
                "segment_mapping.json segments are not ordered by ascending "
                "observed purchase rate."
            )

    return (
        tuple(raw_to_segment),
        tuple(segment_to_raw),
        tuple(labels),
        tuple(raw_rates),
        tuple(segment_rates),
    )


def _validate_feature_schema_payload(payload: dict[str, Any]) -> None:
    if payload.get("clustering_features") != list(NUMERIC_FEATURES):
        raise ArtifactError(
            "feature_schema.json clustering_features do not match the ten "
            "numeric features in the expected order."
        )
    if payload.get("log1p_features") != list(LOG1P_FEATURES):
        raise ArtifactError(
            "feature_schema.json log1p_features do not match the seven "
            "log-transformed features."
        )
    if payload.get("untransformed_features") != list(UNTRANSFORMED_NUMERIC_FEATURES):
        raise ArtifactError(
            "feature_schema.json untransformed_features do not match the three "
            "raw numeric features."
        )
    if payload.get("categorical_features") != list(CATEGORICAL_FEATURES):
        raise ArtifactError(
            "feature_schema.json categorical_features do not match the public demo schema."
        )
    if payload.get("n_clusters") != K_CLUSTERS:
        raise ArtifactError(
            f"feature_schema.json n_clusters must be {K_CLUSTERS}."
        )
    if payload.get("random_seed") != SEED:
        raise ArtifactError(f"feature_schema.json random_seed must be {SEED}.")
    if _require_dict(payload.get("input_rules"), "feature_schema.json input_rules").keys() != set(NUMERIC_FEATURES):
        raise ArtifactError(
            "feature_schema.json input_rules must cover exactly the ten clustering features."
        )


def _validate_profile_block(block: Any, name: str) -> dict[str, Any]:
    block_dict = _require_dict(block, name)
    sessions = _require_int(block_dict.get("sessions"), f"{name}.sessions")
    buyers = _require_int(block_dict.get("buyers"), f"{name}.buyers")
    if sessions <= 0 or buyers < 0 or buyers > sessions:
        raise ArtifactError(f"{name}: invalid sessions/buyers counts.")
    rate = _require_number(block_dict.get("purchase_rate"), f"{name}.purchase_rate")
    if rate < 0.0 or rate > 1.0:
        raise ArtifactError(f"{name}.purchase_rate must be in [0, 1].")

    numeric = _require_dict(block_dict.get("numeric"), f"{name}.numeric")
    for feature in NUMERIC_FEATURES:
        summary = _require_dict(numeric.get(feature), f"{name}.numeric.{feature}")
        for statistic in ("mean", "median", "std", "min", "max", "q10", "q25", "q75", "q90"):
            _require_number(summary.get(statistic), f"{name}.numeric.{feature}.{statistic}")

    categorical = _require_dict(block_dict.get("categorical"), f"{name}.categorical")
    for feature in CATEGORICAL_FEATURES:
        mix = _require_dict(categorical.get(feature), f"{name}.categorical.{feature}")
        if not mix:
            raise ArtifactError(f"{name}.categorical.{feature} must not be empty.")
        for level, level_stats in mix.items():
            stats = _require_dict(level_stats, f"{name}.categorical.{feature}.{level}")
            level_sessions = _require_int(
                stats.get("sessions"), f"{name}.categorical.{feature}.{level}.sessions"
            )
            level_share = _require_number(
                stats.get("share"), f"{name}.categorical.{feature}.{level}.share"
            )
            if level_sessions < 0 or level_share < 0.0 or level_share > 1.0:
                raise ArtifactError(
                    f"{name}.categorical.{feature}.{level}: invalid sessions/share."
                )
    return block_dict


def _validate_profiles_payload(payload: dict[str, Any]) -> None:
    if payload.get("target") != TARGET_COLUMN:
        raise ArtifactError(f"segment_profiles.json target must be {TARGET_COLUMN}.")
    overall = _validate_profile_block(payload.get("overall"), "segment_profiles.json overall")

    segments = payload.get("segments")
    if not isinstance(segments, list) or len(segments) != K_CLUSTERS:
        raise ArtifactError(
            f"segment_profiles.json must contain exactly {K_CLUSTERS} segments."
        )

    segment_ids: list[int] = []
    total_sessions = 0
    total_buyers = 0
    for index, segment in enumerate(segments):
        segment_dict = _require_dict(segment, f"segment_profiles.json segments[{index}]")
        segment_id = _require_int(
            segment_dict.get("segment_id"),
            f"segment_profiles.json segments[{index}].segment_id",
        )
        if segment_id != index:
            raise ArtifactError(
                "segment_profiles.json segments must be ordered by contiguous "
                "segment_id 0..6."
            )
        segment_ids.append(segment_id)
        block_name = f"segment_profiles.json segment {segment_id}"
        _validate_profile_block(segment_dict, block_name)
        share = _require_number(segment_dict.get("share"), f"{block_name}.share")
        if share < 0.0 or share > 1.0:
            raise ArtifactError(f"{block_name}.share must be in [0, 1].")
        lift = _require_number(
            segment_dict.get("lift_vs_overall"), f"{block_name}.lift_vs_overall"
        )
        if lift < 0.0:
            raise ArtifactError(f"{block_name}.lift_vs_overall must be >= 0.")
        total_sessions += int(segment_dict["sessions"])
        total_buyers += int(segment_dict["buyers"])

    if segment_ids != list(range(K_CLUSTERS)):
        raise ArtifactError("segment_profiles.json segment IDs are invalid.")
    if total_sessions != overall["sessions"] or total_buyers != overall["buyers"]:
        raise ArtifactError(
            "segment_profiles.json segment totals do not match the overall totals."
        )


def _validate_diagnostics_payload(payload: dict[str, Any]) -> None:
    if payload.get("selected_k") != K_CLUSTERS:
        raise ArtifactError(
            f"diagnostics.json selected_k must be {K_CLUSTERS}, "
            f"received {payload.get('selected_k')!r}."
        )
    rows = payload.get("k_selection")
    if not isinstance(rows, list) or not rows:
        raise ArtifactError("diagnostics.json must contain a non-empty k_selection list.")
    seen: set[int] = set()
    for index, row in enumerate(rows):
        row_dict = _require_dict(row, f"diagnostics.json k_selection[{index}]")
        k = _require_int(row_dict.get("k"), f"diagnostics.json k_selection[{index}].k")
        if k in seen:
            raise ArtifactError(f"diagnostics.json contains duplicate k={k}.")
        seen.add(k)
        if _require_number(
            row_dict.get("inertia"), f"diagnostics.json k_selection[{index}].inertia"
        ) <= 0:
            raise ArtifactError("diagnostics.json inertia must be positive.")
        _require_number(
            row_dict.get("silhouette"),
            f"diagnostics.json k_selection[{index}].silhouette",
        )
        drop = row_dict.get("inertia_drop_pct")
        if drop is not None:
            _require_number(drop, f"diagnostics.json k_selection[{index}].inertia_drop_pct")
    if K_CLUSTERS not in seen:
        raise ArtifactError(
            f"diagnostics.json k_selection does not include k={K_CLUSTERS}."
        )
    selected_model = _require_dict(
        payload.get("selected_model"), "diagnostics.json selected_model"
    )
    _require_number(selected_model.get("inertia"), "diagnostics.json selected_model.inertia")


def _validate_metadata_payload(payload: dict[str, Any]) -> None:
    dataset = _require_dict(payload.get("dataset"), "artifact_metadata.json dataset")
    sessions = _require_int(dataset.get("sessions"), "artifact_metadata.json dataset.sessions")
    buyers = _require_int(dataset.get("buyers"), "artifact_metadata.json dataset.buyers")
    if sessions <= 0 or buyers < 0 or buyers > sessions:
        raise ArtifactError("artifact_metadata.json contains invalid dataset counts.")
    sha = dataset.get("sha256")
    if sha is not None and (not isinstance(sha, str) or len(sha) != 64):
        raise ArtifactError("artifact_metadata.json dataset.sha256 must be null or a 64-char hex digest.")
    if not isinstance(payload.get("generated_at_utc"), str):
        raise ArtifactError("artifact_metadata.json generated_at_utc must be a string.")
    _require_dict(payload.get("methodology"), "artifact_metadata.json methodology")
    _require_dict(payload.get("libraries"), "artifact_metadata.json libraries")


def load_artifact_bundle(
    models_dir: str | os.PathLike[str] = DEFAULT_MODELS_DIR,
) -> ArtifactBundle:
    """Load and validate all artifacts without fitting any model.

    Raises :class:`ArtifactError` with an actionable message when files are
    missing, corrupt, incompatible or internally inconsistent.
    """

    directory = Path(models_dir)
    if not directory.exists():
        raise ArtifactError(
            f"Artifact directory not found: {directory}. "
            "Run `python scripts/build_artifacts.py` to build local artifacts."
        )
    if not directory.is_dir():
        raise ArtifactError(f"Artifact path is not a directory: {directory}.")

    missing = [name for name in ARTIFACT_FILENAMES if not (directory / name).is_file()]
    if missing:
        raise ArtifactError(
            f"Missing artifact file(s) in {directory}: {', '.join(missing)}. "
            "Run `python scripts/build_artifacts.py` to rebuild them."
        )

    payloads: dict[str, dict[str, Any]] = {}
    for name in JSON_ARTIFACT_FIELDS:
        path = directory / name
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"Could not read {name}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ArtifactError(f"{name}: top-level JSON value must be an object.")
        if raw.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
            raise ArtifactError(
                f"{name}: unsupported schema_version {raw.get('schema_version')!r}; "
                f"expected {ARTIFACT_SCHEMA_VERSION}. Rebuild the artifacts."
            )
        payloads[name] = raw

    try:
        scaler = joblib.load(directory / "scaler.joblib")
    except Exception as exc:  # joblib raises several exception types for bad files
        raise ArtifactError(
            f"Could not load scaler.joblib: {exc}. Rebuild the artifacts."
        ) from exc
    try:
        kmeans = joblib.load(directory / "kmeans.joblib")
    except Exception as exc:
        raise ArtifactError(
            f"Could not load kmeans.joblib: {exc}. Rebuild the artifacts."
        ) from exc

    _validate_scaler(scaler)
    _validate_kmeans(kmeans)

    mapping_payload = payloads["segment_mapping.json"]
    (
        raw_to_segment,
        segment_to_raw,
        segment_labels,
        raw_rates,
        segment_rates,
    ) = _validate_mapping_payload(mapping_payload)

    schema_payload = payloads["feature_schema.json"]
    profiles_payload = payloads["segment_profiles.json"]
    diagnostics_payload = payloads["diagnostics.json"]
    metadata_payload = payloads["artifact_metadata.json"]

    _validate_feature_schema_payload(schema_payload)
    _validate_profiles_payload(profiles_payload)
    _validate_diagnostics_payload(diagnostics_payload)
    _validate_metadata_payload(metadata_payload)

    # Cross-artifact consistency checks.
    for segment in profiles_payload["segments"]:
        segment_id = int(segment["segment_id"])
        if not math.isclose(
            float(segment["purchase_rate"]),
            segment_rates[segment_id],
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ArtifactError(
                f"segment_profiles.json purchase rate for segment {segment_id} "
                "does not match segment_mapping.json."
            )

    dataset = metadata_payload["dataset"]
    overall = profiles_payload["overall"]
    if int(dataset["sessions"]) != int(overall["sessions"]):
        raise ArtifactError(
            "artifact_metadata.json dataset sessions do not match segment_profiles.json."
        )

    return ArtifactBundle(
        scaler=scaler,
        kmeans=kmeans,
        raw_to_segment=raw_to_segment,
        segment_to_raw=segment_to_raw,
        segment_labels=segment_labels,
        raw_cluster_purchase_rates=raw_rates,
        segment_purchase_rates=segment_rates,
        feature_schema=schema_payload,
        segment_profiles=profiles_payload,
        diagnostics=diagnostics_payload,
        metadata=metadata_payload,
        mapping=mapping_payload,
        models_dir=directory,
    )


# Friendly alias for callers that just want "load the artifacts".
load_artifacts = load_artifact_bundle
