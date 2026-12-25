"""Frozen KMeans segmentation, nearest-centroid assignment and diagnostics.

The public-demo clustering methodology is:

* inputs are the validated, log-transformed and standardised numeric columns;
* ``KMeans(n_clusters=7, n_init=10, random_state=42)``;
* raw cluster IDs are mapped to segments 0-6 by ascending **observed**
  UCI purchase rate. Revenue is never used to form clusters or distances.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from .config import (
    K_CLUSTERS,
    K_DIAGNOSTIC_RANGE,
    KMEANS_N_INIT,
    NUMERIC_FEATURES,
    SEED,
    SILHOUETTE_CHUNK_SIZE,
    SILHOUETTE_SAMPLE_SIZE,
)
from .preprocessing import (
    build_cluster_matrix,
    scale_cluster_matrix,
    validate_session_input,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .artifacts import ArtifactBundle


# ---------------------------------------------------------------------------
# Diagnostics and fitting
# ---------------------------------------------------------------------------
def sampled_silhouette_score(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    sample_size: int = SILHOUETTE_SAMPLE_SIZE,
    random_state: int = SEED,
    chunk_size: int = SILHOUETTE_CHUNK_SIZE,
) -> float:
    """Mean silhouette on a sampled subset, computed in memory-safe chunks.

    The sample is drawn exactly like scikit-learn's
    ``silhouette_score(..., sample_size=..., random_state=...)``:
    ``RandomState(random_state).permutation(n)[:sample_size]``.

    The Euclidean silhouette formula is identical to scikit-learn's, but
    distances are accumulated one row chunk at a time so the full
    ``sample_size x sample_size`` distance matrix is never allocated.
    """

    X_array = np.asarray(X, dtype=np.float64)
    labels_array = np.asarray(labels)

    if X_array.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")
    if labels_array.ndim != 1 or len(labels_array) != len(X_array):
        raise ValueError("labels must be one-dimensional and match the rows of X.")
    if not np.isfinite(X_array).all():
        raise ValueError("X must contain only finite values.")
    if sample_size <= 0:
        raise ValueError("sample_size must be a positive integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    n_samples = X_array.shape[0]
    if n_samples < 3:
        raise ValueError("At least three samples are required for silhouette.")

    n_evaluated = min(int(sample_size), n_samples)
    rng = np.random.RandomState(random_state)
    indices = rng.permutation(n_samples)[:n_evaluated]
    Xs = np.ascontiguousarray(X_array[indices], dtype=np.float64)
    ys = labels_array[indices]

    unique_labels, counts = np.unique(ys, return_counts=True)
    if len(unique_labels) < 2:
        raise ValueError("Silhouette requires at least two distinct labels.")
    if len(unique_labels) >= n_evaluated:
        raise ValueError("Silhouette requires fewer clusters than sampled rows.")

    squared_norms = np.einsum("ij,ij->i", Xs, Xs)
    silhouettes = np.empty(n_evaluated, dtype=np.float64)

    with threadpool_limits(limits=1):
        for start in range(0, n_evaluated, int(chunk_size)):
            stop = min(n_evaluated, start + int(chunk_size))
            chunk = Xs[start:stop]
            chunk_rows = stop - start

            # Squared Euclidean distances from this chunk to all sampled rows.
            distances = -2.0 * (chunk @ Xs.T)
            distances += squared_norms[start:stop, None]
            distances += squared_norms[None, :]
            np.maximum(distances, 0.0, out=distances)
            np.sqrt(distances, out=distances)

            sums_by_cluster = np.empty(
                (chunk_rows, len(unique_labels)), dtype=np.float64
            )
            for column, label in enumerate(unique_labels):
                sums_by_cluster[:, column] = distances[:, ys == label].sum(axis=1)

            own_columns = np.searchsorted(unique_labels, ys[start:stop])
            own_counts = counts[own_columns]
            row_numbers = np.arange(chunk_rows)

            # a(i): mean distance to the other points in the same cluster.
            a_values = sums_by_cluster[row_numbers, own_columns] / np.maximum(
                own_counts - 1, 1
            )

            # b(i): smallest mean distance to any other cluster.
            mean_distances = sums_by_cluster / counts[None, :]
            mean_distances[row_numbers, own_columns] = np.inf
            b_values = mean_distances.min(axis=1)

            denominator = np.maximum(a_values, b_values)
            chunk_silhouettes = np.divide(
                b_values - a_values,
                denominator,
                out=np.zeros(chunk_rows, dtype=np.float64),
                where=denominator > 0,
            )
            chunk_silhouettes[own_counts <= 1] = 0.0
            silhouettes[start:stop] = chunk_silhouettes

    return float(silhouettes.mean())


def fit_final_kmeans(
    X_scaled: np.ndarray,
    *,
    n_clusters: int = K_CLUSTERS,
    n_init: int = KMEANS_N_INIT,
    random_state: int = SEED,
) -> KMeans:
    """Fit the project's KMeans configuration on scaled features."""

    X_array = np.asarray(X_scaled, dtype=np.float64)
    if X_array.ndim != 2 or not np.isfinite(X_array).all():
        raise ValueError("X_scaled must be a finite two-dimensional array.")
    if not isinstance(n_clusters, int) or n_clusters < 2:
        raise ValueError("n_clusters must be an integer >= 2.")

    with threadpool_limits(limits=1):
        model = KMeans(
            n_clusters=n_clusters,
            n_init=n_init,
            random_state=random_state,
        ).fit(X_array)
    return model


def compute_k_diagnostics(
    X_scaled: np.ndarray,
    *,
    k_values: Sequence[int] = K_DIAGNOSTIC_RANGE,
    sample_size: int = SILHOUETTE_SAMPLE_SIZE,
    random_state: int = SEED,
    n_init: int = KMEANS_N_INIT,
    chunk_size: int = SILHOUETTE_CHUNK_SIZE,
) -> list[dict[str, Any]]:
    """Fit each candidate k and return inertia, drop %, and silhouette.

    Each candidate is fitted on the full scaled UCI matrix with the same
    ``n_init`` and seed. Silhouette is evaluated on the same seeded sample
    for every k.
    """

    X_array = np.asarray(X_scaled, dtype=np.float64)
    if X_array.ndim != 2 or not np.isfinite(X_array).all():
        raise ValueError("X_scaled must be a finite two-dimensional array.")

    k_list = [int(k) for k in k_values]
    if len(k_list) < 2 or len(set(k_list)) != len(k_list):
        raise ValueError("k_values must contain at least two distinct values.")
    if min(k_list) < 2:
        raise ValueError("Every candidate k must be >= 2.")
    if max(k_list) >= len(X_array):
        raise ValueError("Every candidate k must be smaller than the row count.")

    rows: list[dict[str, Any]] = []
    with threadpool_limits(limits=1):
        for k in k_list:
            model = KMeans(
                n_clusters=k,
                n_init=n_init,
                random_state=random_state,
            ).fit(X_array)
            silhouette = sampled_silhouette_score(
                X_array,
                model.labels_,
                sample_size=sample_size,
                random_state=random_state,
                chunk_size=chunk_size,
            )
            rows.append(
                {
                    "k": k,
                    "inertia": float(model.inertia_),
                    "silhouette": float(silhouette),
                }
            )

    rows.sort(key=lambda row: row["k"])
    previous_inertia: float | None = None
    for row in rows:
        if previous_inertia is None:
            row["inertia_drop_pct"] = None
        else:
            row["inertia_drop_pct"] = float(
                (previous_inertia - row["inertia"]) / previous_inertia * 100.0
            )
        previous_inertia = row["inertia"]

    return rows


# ---------------------------------------------------------------------------
# Segment ordering and assignment
# ---------------------------------------------------------------------------
def order_segments_by_purchase_rate(
    raw_labels: np.ndarray,
    target: np.ndarray,
    *,
    n_clusters: int = K_CLUSTERS,
) -> tuple[list[int], list[int], list[float], list[float]]:
    """Order raw KMeans clusters by ascending observed purchase rate.

    Returns
    -------
    raw_to_segment
        List indexed by raw cluster ID giving the ordered segment ID.
    segment_to_raw
        List indexed by ordered segment ID giving the raw cluster ID.
    raw_cluster_purchase_rates
        Observed target rate for each raw cluster ID.
    ordered_purchase_rates
        Observed target rate for each ordered segment ID.
    """

    labels_array = np.asarray(raw_labels)
    target_array = np.asarray(target, dtype=np.float64)

    if labels_array.ndim != 1 or target_array.ndim != 1:
        raise ValueError("raw_labels and target must be one-dimensional.")
    if len(labels_array) != len(target_array):
        raise ValueError("raw_labels and target must have the same length.")
    if len(labels_array) == 0:
        raise ValueError("raw_labels and target must not be empty.")
    if not np.isin(target_array, [0.0, 1.0]).all():
        raise ValueError("target must contain only 0/1 values.")

    numeric_labels = labels_array.astype(np.float64)
    if not np.isfinite(numeric_labels).all() or not np.equal(
        numeric_labels, np.floor(numeric_labels)
    ).all():
        raise ValueError("raw_labels must contain integer cluster IDs.")
    label_ids = numeric_labels.astype(int)
    if (label_ids < 0).any() or (label_ids >= n_clusters).any():
        raise ValueError(f"raw_labels must lie in [0, {n_clusters - 1}].")

    raw_rates: list[float] = []
    for raw_cluster in range(n_clusters):
        mask = label_ids == raw_cluster
        if not mask.any():
            raise ValueError(
                f"Raw cluster {raw_cluster} is empty; cannot order segments."
            )
        raw_rates.append(float(target_array[mask].mean()))

    segment_to_raw = sorted(
        range(n_clusters), key=lambda raw_id: (raw_rates[raw_id], raw_id)
    )
    raw_to_segment = [0] * n_clusters
    for segment_id, raw_id in enumerate(segment_to_raw):
        raw_to_segment[raw_id] = segment_id
    ordered_rates = [raw_rates[raw_id] for raw_id in segment_to_raw]

    return raw_to_segment, segment_to_raw, raw_rates, ordered_rates


def _validated_mapping(raw_to_segment: Sequence[int]) -> np.ndarray:
    mapping = np.asarray(raw_to_segment, dtype=int)
    if mapping.ndim != 1 or len(mapping) < 2:
        raise ValueError("raw_to_segment must be a one-dimensional mapping.")
    if not np.array_equal(np.sort(mapping), np.arange(len(mapping))):
        raise ValueError(
            "raw_to_segment must be a permutation of 0..n_clusters-1."
        )
    return mapping


def assign_scaled_clusters(
    X_scaled: np.ndarray,
    kmeans: KMeans,
    raw_to_segment: Sequence[int],
) -> np.ndarray:
    """Assign ordered segment IDs to already-scaled feature rows."""

    if not isinstance(kmeans, KMeans) or not hasattr(kmeans, "cluster_centers_"):
        raise TypeError("kmeans must be a fitted sklearn KMeans model.")

    mapping = _validated_mapping(raw_to_segment)
    if kmeans.cluster_centers_.shape[0] != len(mapping):
        raise ValueError(
            "raw_to_segment length does not match the number of KMeans clusters."
        )

    X_array = np.asarray(X_scaled, dtype=np.float64)
    if X_array.ndim != 2 or not np.isfinite(X_array).all():
        raise ValueError("X_scaled must be a finite two-dimensional array.")
    if X_array.shape[1] != kmeans.cluster_centers_.shape[1]:
        raise ValueError(
            "X_scaled feature count does not match the fitted KMeans model."
        )

    distances = kmeans.transform(X_array)
    raw_clusters = np.argmin(distances, axis=1)
    return mapping[raw_clusters]


def assign_segments(
    df: pd.DataFrame,
    *,
    scaler: Any,
    kmeans: KMeans,
    raw_to_segment: Sequence[int],
) -> np.ndarray:
    """Validate raw sessions and assign ordered segment IDs."""

    cluster_matrix = build_cluster_matrix(df)
    X_scaled = scale_cluster_matrix(cluster_matrix, scaler)
    return assign_scaled_clusters(X_scaled, kmeans, raw_to_segment)


def assign_segments_with_bundle(
    df: pd.DataFrame, bundle: "ArtifactBundle"
) -> np.ndarray:
    """Assign raw sessions using a loaded artifact bundle."""

    return assign_segments(
        df,
        scaler=bundle.scaler,
        kmeans=bundle.kmeans,
        raw_to_segment=bundle.raw_to_segment,
    )


@dataclass(frozen=True)
class SegmentAssignment:
    """Result for one session's nearest-centroid assignment.

    ``centroid_margin`` is ``runner_up_distance - closest_distance`` and
    ``relative_margin`` is ``centroid_margin / runner_up_distance``: the distance
    gap as a fraction of the runner-up distance (equivalently, how much closer
    the nearest centroid is than the runner-up). It is a geometric separation,
    not a probability or confidence score.
    """

    segment_id: int
    raw_cluster: int
    distance_by_segment: dict[int, float]
    closest_distance: float
    runner_up_segment: int
    runner_up_distance: float
    centroid_margin: float
    relative_margin: float


def assign_session(
    session: dict[str, Any] | Any, bundle: "ArtifactBundle"
) -> SegmentAssignment:
    """Validate one session, apply the frozen preprocessing and assign a segment."""

    normalized = validate_session_input(session)
    frame = pd.DataFrame([normalized], columns=list(NUMERIC_FEATURES))

    cluster_matrix = build_cluster_matrix(frame)
    X_scaled = scale_cluster_matrix(cluster_matrix, bundle.scaler)

    distances = np.asarray(bundle.kmeans.transform(X_scaled)[0], dtype=np.float64)
    raw_to_segment = _validated_mapping(bundle.raw_to_segment)
    if len(distances) != len(raw_to_segment):
        raise ValueError(
            "The artifact KMeans model and segment mapping are inconsistent."
        )

    distance_by_segment = dict(
        sorted(
            (int(segment), float(distances[raw_cluster]))
            for raw_cluster, segment in enumerate(raw_to_segment)
        )
    )
    order = np.argsort(distances, kind="stable")
    raw_cluster = int(order[0])
    runner_up_raw = int(order[1])
    segment_id = int(raw_to_segment[raw_cluster])
    runner_up_segment = int(raw_to_segment[runner_up_raw])

    closest_distance = float(distances[raw_cluster])
    runner_up_distance = float(distances[runner_up_raw])
    margin = runner_up_distance - closest_distance
    relative_margin = margin / runner_up_distance if runner_up_distance > 0 else 0.0

    return SegmentAssignment(
        segment_id=segment_id,
        raw_cluster=raw_cluster,
        distance_by_segment=distance_by_segment,
        closest_distance=closest_distance,
        runner_up_segment=runner_up_segment,
        runner_up_distance=runner_up_distance,
        centroid_margin=float(margin),
        relative_margin=float(relative_margin),
    )
