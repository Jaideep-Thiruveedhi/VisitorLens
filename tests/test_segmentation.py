"""Tests for KMeans diagnostics, ordering, assignment and session inspection."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.config import (
    COUNT_FEATURES,
    K_CLUSTERS,
    K_DIAGNOSTIC_RANGE,
    KMEANS_N_INIT,
    NUMERIC_FEATURES,
    SEED,
    SILHOUETTE_SAMPLE_SIZE,
)
from src.preprocessing import ValidationError
from src.segmentation import (
    SegmentAssignment,
    assign_scaled_clusters,
    assign_segments,
    assign_segments_with_bundle,
    assign_session,
    order_segments_by_purchase_rate,
    sampled_silhouette_score,
)


# ---------------------------------------------------------------------------
# Sampled silhouette
# ---------------------------------------------------------------------------
def _clustered_sample() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    centers = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 0.0],
        ]
    )
    blocks = [
        rng.normal(loc=center, scale=0.35, size=(60, 4)) for center in centers
    ]
    X = np.vstack(blocks)
    labels = np.repeat([0, 1, 2], 60)
    return X, labels


def test_sampled_silhouette_matches_sklearn_on_sampled_subset() -> None:
    X, labels = _clustered_sample()

    actual = sampled_silhouette_score(
        X, labels, sample_size=120, random_state=SEED, chunk_size=17
    )
    expected = silhouette_score(X, labels, sample_size=120, random_state=SEED)

    assert actual == pytest.approx(expected, abs=1e-10)


def test_sampled_silhouette_matches_sklearn_without_subsampling() -> None:
    X, labels = _clustered_sample()

    actual = sampled_silhouette_score(
        X, labels, sample_size=len(X), random_state=SEED, chunk_size=23
    )
    expected = silhouette_score(X, labels)

    assert actual == pytest.approx(expected, abs=1e-10)


def test_sampled_silhouette_matches_sklearn_with_singleton_cluster() -> None:
    X, labels = _clustered_sample()
    labels = labels.copy()
    labels[0] = 3  # a one-member cluster

    actual = sampled_silhouette_score(
        X, labels, sample_size=len(X), random_state=SEED, chunk_size=19
    )
    expected = silhouette_score(X, labels)

    assert actual == pytest.approx(expected, abs=1e-10)


def test_sampled_silhouette_is_deterministic_for_seed() -> None:
    X, labels = _clustered_sample()

    first = sampled_silhouette_score(
        X, labels, sample_size=100, random_state=SEED, chunk_size=11
    )
    repeat = sampled_silhouette_score(
        X, labels, sample_size=100, random_state=SEED, chunk_size=11
    )
    other_chunking = sampled_silhouette_score(
        X, labels, sample_size=100, random_state=SEED, chunk_size=50
    )

    assert first == repeat
    # Chunking only changes floating-point reduction order (~1e-12 here).
    assert other_chunking == pytest.approx(first, abs=1e-9)


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda X, labels: (X[:, 0], labels), "two-dimensional"),
        (lambda X, labels: (X, labels[:-1]), "match the rows"),
        (lambda X, labels: (np.where(X > 2, np.nan, X), labels), "finite"),
    ],
)
def test_sampled_silhouette_rejects_bad_arrays(mutate, fragment: str) -> None:
    X, labels = _clustered_sample()
    bad_X, bad_labels = mutate(X, labels)

    with pytest.raises(ValueError, match=fragment):
        sampled_silhouette_score(bad_X, bad_labels, sample_size=50)


def test_sampled_silhouette_rejects_bad_arguments() -> None:
    X, labels = _clustered_sample()
    with pytest.raises(ValueError, match="sample_size"):
        sampled_silhouette_score(X, labels, sample_size=0)
    with pytest.raises(ValueError, match="chunk_size"):
        sampled_silhouette_score(X, labels, sample_size=50, chunk_size=0)
    with pytest.raises(ValueError, match="At least three samples"):
        sampled_silhouette_score(X[:2], labels[:2])
    with pytest.raises(ValueError, match="two distinct labels"):
        sampled_silhouette_score(X[:30], np.zeros(30, dtype=int), sample_size=20)
    with pytest.raises(ValueError, match="fewer clusters"):
        sampled_silhouette_score(
            X[:6], np.array([0, 1, 2, 3, 4, 5]), sample_size=6
        )


# ---------------------------------------------------------------------------
# Ordering raw KMeans clusters by observed purchase rate
# ---------------------------------------------------------------------------
def test_order_segments_by_purchase_rate_orders_ascending() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    target = np.array([1, 0, 0, 0, 0, 0, 1, 1, 0])
    # raw rates: cluster 0 = 1/3, cluster 1 = 0, cluster 2 = 2/3

    raw_to_segment, segment_to_raw, raw_rates, ordered_rates = (
        order_segments_by_purchase_rate(labels, target, n_clusters=3)
    )

    assert raw_to_segment == [1, 0, 2]
    assert segment_to_raw == [1, 0, 2]
    assert raw_rates == pytest.approx([1 / 3, 0.0, 2 / 3])
    assert ordered_rates == pytest.approx([0.0, 1 / 3, 2 / 3])
    assert ordered_rates == sorted(ordered_rates)


def test_order_segments_breaks_rate_ties_by_raw_cluster_id() -> None:
    labels = np.array([0, 0, 1, 1, 2, 2])
    target = np.array([1, 0, 1, 0, 1, 0])  # every cluster has rate 0.5

    raw_to_segment, segment_to_raw, raw_rates, ordered_rates = (
        order_segments_by_purchase_rate(labels, target, n_clusters=3)
    )

    assert raw_to_segment == [0, 1, 2]
    assert segment_to_raw == [0, 1, 2]
    assert raw_rates == pytest.approx([0.5, 0.5, 0.5])
    assert ordered_rates == pytest.approx([0.5, 0.5, 0.5])


@pytest.mark.parametrize(
    ("labels", "target", "n_clusters", "fragment"),
    [
        (np.array([0, 0, 1, 1]), np.array([0, 1, 0]), 2, "same length"),
        (np.array([[0, 0], [1, 1]]), np.array([0, 1, 0, 1]), 2, "one-dimensional"),
        (np.array([], dtype=int), np.array([], dtype=float), 2, "must not be empty"),
        (np.array([0, 0, 1, 1]), np.array([0, 1, 0, 2]), 2, "0/1"),
        (np.array([0, 0, 2, 2]), np.array([0, 1, 0, 1]), 3, "Raw cluster 1 is empty"),
        (np.array([0, 1, 3]), np.array([0, 1, 0]), 3, "must lie in"),
        (np.array([0, -1, 2]), np.array([0, 1, 0]), 3, "must lie in"),
        (np.array([0.0, 0.5, 1.0]), np.array([0, 1, 0]), 2, "integer cluster IDs"),
    ],
)
def test_order_segments_validates_inputs(
    labels: np.ndarray,
    target: np.ndarray,
    n_clusters: int,
    fragment: str,
) -> None:
    with pytest.raises(ValueError, match=re.escape(fragment)):
        order_segments_by_purchase_rate(labels, target, n_clusters=n_clusters)


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------
def _three_blobs() -> tuple[np.ndarray, KMeans]:
    rng = np.random.default_rng(11)
    centers = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 6.0]])
    X = np.vstack(
        [rng.normal(loc=center, scale=0.2, size=(20, 2)) for center in centers]
    )
    model = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
    return X, model


def test_assign_scaled_clusters_applies_raw_to_segment_mapping() -> None:
    X, model = _three_blobs()
    mapping = [2, 0, 1]

    assigned = assign_scaled_clusters(X, model, mapping)

    expected = np.asarray(mapping, dtype=int)[model.labels_]
    np.testing.assert_array_equal(assigned, expected)
    assert set(np.unique(assigned).tolist()) == {0, 1, 2}


def test_assign_scaled_clusters_validates_model_mapping_and_matrix() -> None:
    X, model = _three_blobs()

    with pytest.raises(TypeError, match="fitted"):
        assign_scaled_clusters(X, KMeans(n_clusters=3), [0, 1, 2])
    with pytest.raises(TypeError, match="fitted"):
        assign_scaled_clusters(X, object(), [0, 1, 2])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="permutation"):
        assign_scaled_clusters(X, model, [0, 0, 1])
    with pytest.raises(ValueError, match="does not match the number"):
        assign_scaled_clusters(X, model, [0, 1])
    with pytest.raises(ValueError, match="feature count"):
        assign_scaled_clusters(X[:, :1], model, [0, 1, 2])
    with pytest.raises(ValueError, match="finite"):
        assign_scaled_clusters(np.where(X > 3, np.nan, X), model, [0, 1, 2])


def test_assign_segments_runs_preprocessing_pipeline(
    synthetic_frame: pd.DataFrame, synthetic_built
) -> None:
    assigned = assign_segments(
        synthetic_frame,
        scaler=synthetic_built.scaler,
        kmeans=synthetic_built.kmeans,
        raw_to_segment=synthetic_built.raw_to_segment,
    )

    np.testing.assert_array_equal(assigned, synthetic_built.segment_ids)
    assert 0 < len(np.unique(assigned)) <= K_CLUSTERS


def test_assign_segments_with_bundle_does_not_retrain(
    monkeypatch, synthetic_frame: pd.DataFrame, synthetic_built
) -> None:
    bundle = synthetic_built.to_bundle()

    def _fail(*args, **kwargs):
        raise AssertionError("assignment must not retrain models")

    monkeypatch.setattr(KMeans, "fit", _fail)
    from sklearn.preprocessing import StandardScaler

    monkeypatch.setattr(StandardScaler, "fit", _fail)

    assigned = assign_segments_with_bundle(synthetic_frame, bundle)

    np.testing.assert_array_equal(assigned, synthetic_built.segment_ids)


def test_assign_segments_validates_raw_sessions(synthetic_built) -> None:
    frame = pd.DataFrame(
        [
            {
                feature: (1.5 if feature == "BounceRates" else 0)
                for feature in NUMERIC_FEATURES
            }
        ]
    )

    with pytest.raises(ValidationError, match="BounceRates"):
        assign_segments(
            frame,
            scaler=synthetic_built.scaler,
            kmeans=synthetic_built.kmeans,
            raw_to_segment=synthetic_built.raw_to_segment,
        )


# ---------------------------------------------------------------------------
# Single-session inspection
# ---------------------------------------------------------------------------
def _row_to_session(row: pd.Series) -> dict[str, int | float]:
    session: dict[str, int | float] = {}
    for feature in NUMERIC_FEATURES:
        value = row[feature]
        if feature in COUNT_FEATURES:
            session[feature] = int(value)
        else:
            session[feature] = float(value)
    return session


def test_assign_session_reports_distances_runner_up_and_margin(
    synthetic_frame: pd.DataFrame, synthetic_built
) -> None:
    bundle = synthetic_built.to_bundle()
    row_index = 17
    session = _row_to_session(synthetic_frame.iloc[row_index])

    result = assign_session(session, bundle)

    assert isinstance(result, SegmentAssignment)
    assert result.segment_id == int(synthetic_built.segment_ids[row_index])
    assert result.raw_cluster == int(synthetic_built.segment_to_raw[result.segment_id])
    assert set(result.distance_by_segment) == set(range(K_CLUSTERS))
    assert result.distance_by_segment[result.segment_id] == pytest.approx(
        result.closest_distance
    )
    assert result.distance_by_segment[result.runner_up_segment] == pytest.approx(
        result.runner_up_distance
    )
    sorted_distances = sorted(result.distance_by_segment.values())
    assert sorted_distances[0] == pytest.approx(result.closest_distance)
    assert sorted_distances[1] == pytest.approx(result.runner_up_distance)
    assert result.closest_distance < result.runner_up_distance
    assert result.centroid_margin == pytest.approx(
        result.runner_up_distance - result.closest_distance
    )
    assert result.relative_margin == pytest.approx(
        result.centroid_margin / result.runner_up_distance
    )
    assert 0.0 <= result.relative_margin < 1.0
    assert result.segment_id != result.runner_up_segment


def test_assign_session_matches_batch_assignment(
    synthetic_frame: pd.DataFrame, synthetic_built
) -> None:
    bundle = synthetic_built.to_bundle()
    for row_index in (0, 8, 25, 55):
        session = _row_to_session(synthetic_frame.iloc[row_index])
        result = assign_session(session, bundle)
        assert result.segment_id == int(synthetic_built.segment_ids[row_index])


def test_assign_session_rejects_invalid_input(
    valid_session: dict[str, int | float], synthetic_built
) -> None:
    bundle = synthetic_built.to_bundle()

    missing = dict(valid_session)
    missing.pop("PageValues")
    with pytest.raises(ValidationError, match="Missing required field"):
        assign_session(missing, bundle)

    extra = dict(valid_session)
    extra["Revenue"] = 1
    with pytest.raises(ValidationError, match="Unexpected field"):
        assign_session(extra, bundle)

    negative = dict(valid_session)
    negative["ProductRelated"] = -1
    with pytest.raises(ValidationError, match="integer >= 0"):
        assign_session(negative, bundle)


def test_assign_session_accepts_valid_session_mapping(
    valid_session: dict[str, int | float], synthetic_built
) -> None:
    result = assign_session(valid_session, synthetic_built.to_bundle())
    assert isinstance(result, SegmentAssignment)
    assert 0 <= result.segment_id < K_CLUSTERS
    assert 0 <= result.runner_up_segment < K_CLUSTERS


# ---------------------------------------------------------------------------
# Diagnostics structure and integration
# ---------------------------------------------------------------------------
def test_synthetic_build_diagnostics_structure(synthetic_built) -> None:
    diagnostics = synthetic_built.diagnostics
    assert diagnostics["selected_k"] == K_CLUSTERS
    assert diagnostics["silhouette_best_k"] == K_CLUSTERS
    rows = diagnostics["k_selection"]
    assert [row["k"] for row in rows] == list(K_DIAGNOSTIC_RANGE)
    assert rows[0]["inertia_drop_pct"] is None
    assert all(row["inertia"] > 0 for row in rows)
    assert all(row["silhouette"] is not None for row in rows)
    assert all(
        row["inertia_drop_pct"] is None or row["inertia_drop_pct"] > 0 for row in rows
    )
    selected = diagnostics["selected_model"]
    assert selected["k"] == K_CLUSTERS
    assert selected["n_init"] == KMEANS_N_INIT
    assert selected["random_state"] == SEED
    assert selected["silhouette"] == pytest.approx(
        next(row["silhouette"] for row in rows if row["k"] == K_CLUSTERS)
    )
    assert diagnostics["silhouette_method"]["sample_size"] == SILHOUETTE_SAMPLE_SIZE
    assert synthetic_built.mapping["segment_purchase_rates"] == pytest.approx(
        [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75]
    )
    assert [segment["sessions"] for segment in synthetic_built.segment_profiles["segments"]] == [8] * 7


def test_fresh_public_build_has_expected_segment_structure(fresh_public_build) -> None:
    built = fresh_public_build
    assert built.diagnostics["selected_k"] == 7
    assert built.diagnostics["silhouette_best_k"] == 3
    assert [row["k"] for row in built.diagnostics["k_selection"]] == list(range(2, 11))

    assert sorted(built.raw_to_segment) == list(range(7))
    assert sorted(built.segment_to_raw) == list(range(7))
    assert all(
        built.segment_to_raw[segment] == raw
        for raw, segment in enumerate(built.raw_to_segment)
    )
    rates = [float(value) for value in built.mapping["segment_purchase_rates"]]
    assert rates == sorted(rates)
    assert len(set(rates)) == 7  # strictly increasing on the UCI data

    sessions = [segment["sessions"] for segment in built.segment_profiles["segments"]]
    assert sessions == [828, 849, 3889, 3028, 981, 1258, 1497]
    assert sum(sessions) == 12_330
    assert [segment["buyers"] for segment in built.segment_profiles["segments"]] == [
        3,
        35,
        162,
        204,
        128,
        385,
        991,
    ]

    silhouette_k7 = next(
        row["silhouette"] for row in built.diagnostics["k_selection"] if row["k"] == 7
    )
    assert silhouette_k7 == pytest.approx(0.3585, abs=0.0005)
    assert [row["k"] for row in built.diagnostics["k_selection"]] == list(
        range(2, 11)
    )


def test_saved_bundle_assigns_uci_sessions_like_fresh_build(
    public_df: pd.DataFrame, fresh_public_build, public_bundle
) -> None:
    assigned = assign_segments_with_bundle(public_df, public_bundle)

    np.testing.assert_array_equal(assigned, fresh_public_build.segment_ids)
    assert len(assigned) == 12_330
    assert set(np.unique(assigned).tolist()) == set(range(7))
    assert public_bundle.raw_to_segment == fresh_public_build.raw_to_segment
