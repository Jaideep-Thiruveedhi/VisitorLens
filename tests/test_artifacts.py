"""Tests for public-demo artifact building, saving, validation and loading."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import src.artifacts as artifacts_module
from src.analytics import evaluate_public_demo_invariants
from src.artifacts import (
    ARTIFACT_FILENAMES,
    ArtifactBundle,
    ArtifactError,
    BuiltArtifacts,
    build_artifacts,
    load_artifact_bundle,
    load_artifacts,
    save_artifacts,
)
from src.config import (
    ARTIFACT_SCHEMA_VERSION,
    DEFAULT_MODELS_DIR,
    EXPECTED_TRAIN_SHA256,
    EXPECTED_TRAIN_SHAPE,
    K_CLUSTERS,
    NUMERIC_FEATURES,
    SEGMENT_LABELS,
)
from src.preprocessing import ValidationError
from src.segmentation import assign_segments_with_bundle

from conftest import SYNTHETIC_SHA256, SYNTHETIC_TIMESTAMP


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Round trip and no-retraining guarantee
# ---------------------------------------------------------------------------
def test_save_and_load_roundtrip_without_retraining(
    tmp_path: Path,
    synthetic_frame: pd.DataFrame,
    synthetic_built: BuiltArtifacts,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_dir = tmp_path / "nested" / "models"

    paths = save_artifacts(synthetic_built, models_dir)

    assert [path.name for path in paths] == list(ARTIFACT_FILENAMES)
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)
    for name in ARTIFACT_FILENAMES:
        if name.endswith(".json"):
            text = (models_dir / name).read_text(encoding="utf-8")
            assert "NaN" not in text
            assert "Infinity" not in text

    bundle = load_artifact_bundle(models_dir)

    assert isinstance(bundle, ArtifactBundle)
    assert load_artifacts(models_dir).raw_to_segment == bundle.raw_to_segment
    assert bundle.models_dir == models_dir
    assert isinstance(bundle.scaler, StandardScaler)
    assert isinstance(bundle.kmeans, KMeans)
    np.testing.assert_allclose(bundle.scaler.mean_, synthetic_built.scaler.mean_, rtol=0, atol=1e-15)
    np.testing.assert_allclose(bundle.scaler.scale_, synthetic_built.scaler.scale_, rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        bundle.kmeans.cluster_centers_,
        synthetic_built.kmeans.cluster_centers_,
        rtol=0,
        atol=1e-15,
    )
    assert bundle.kmeans.inertia_ == pytest.approx(synthetic_built.kmeans.inertia_)
    assert bundle.raw_to_segment == synthetic_built.raw_to_segment
    assert bundle.segment_to_raw == synthetic_built.segment_to_raw
    assert bundle.segment_labels == tuple(
        SEGMENT_LABELS[index] for index in range(K_CLUSTERS)
    )
    assert list(bundle.raw_cluster_purchase_rates) == pytest.approx(
        synthetic_built.mapping["raw_cluster_purchase_rates"]
    )
    assert list(bundle.segment_purchase_rates) == pytest.approx(
        synthetic_built.mapping["segment_purchase_rates"]
    )
    assert bundle.mapping == synthetic_built.mapping
    assert bundle.feature_schema == synthetic_built.feature_schema
    assert bundle.segment_profiles == synthetic_built.segment_profiles
    assert bundle.diagnostics == synthetic_built.diagnostics
    assert bundle.metadata == synthetic_built.metadata
    assert bundle.metadata["generated_at_utc"] == SYNTHETIC_TIMESTAMP
    assert bundle.metadata["private"] is False
    assert bundle.metadata["public_demo"] is True
    assert bundle.metadata["dataset"]["sha256"] == SYNTHETIC_SHA256

    assigned = assign_segments_with_bundle(synthetic_frame, bundle)
    np.testing.assert_array_equal(assigned, synthetic_built.segment_ids)

    # Loading and inference must never call fit on the models.
    def _fail_fit(*args, **kwargs):
        raise AssertionError("model retraining is forbidden during load/inference")

    monkeypatch.setattr(StandardScaler, "fit", _fail_fit)
    monkeypatch.setattr(KMeans, "fit", _fail_fit)
    reloaded = load_artifact_bundle(models_dir)
    assigned_again = assign_segments_with_bundle(synthetic_frame, reloaded)
    np.testing.assert_array_equal(assigned_again, synthetic_built.segment_ids)


def test_save_artifacts_rejects_wrong_type(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="BuiltArtifacts"):
        save_artifacts({"not": "built"}, tmp_path)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Missing / corrupt / inconsistent artifacts
# ---------------------------------------------------------------------------
def test_missing_artifact_directory_or_files_raise_actionable_errors(
    tmp_path: Path,
) -> None:
    with pytest.raises(ArtifactError, match="not found") as excinfo:
        load_artifact_bundle(tmp_path / "absent")
    assert "build_artifacts.py" in str(excinfo.value)

    file_path = tmp_path / "not_a_directory"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(ArtifactError, match="not a directory"):
        load_artifact_bundle(file_path)

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ArtifactError, match="Missing artifact file") as excinfo:
        load_artifact_bundle(empty)
    assert "scaler.joblib" in str(excinfo.value)
    assert "build_artifacts.py" in str(excinfo.value)


def test_invalid_artifacts_are_rejected(
    tmp_path: Path, synthetic_built: BuiltArtifacts
) -> None:
    source = tmp_path / "source"
    save_artifacts(synthetic_built, source)

    def make_copy(name: str) -> Path:
        target = tmp_path / name
        shutil.copytree(source, target)
        return target

    # Missing single file.
    target = make_copy("missing_file")
    (target / "artifact_metadata.json").unlink()
    with pytest.raises(ArtifactError, match="artifact_metadata.json"):
        load_artifact_bundle(target)

    # Corrupt JSON syntax.
    target = make_copy("bad_json")
    (target / "segment_mapping.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ArtifactError, match="Could not read segment_mapping.json"):
        load_artifact_bundle(target)

    # Non-object JSON top level.
    target = make_copy("non_object_json")
    (target / "segment_mapping.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ArtifactError, match="top-level JSON value"):
        load_artifact_bundle(target)

    # Unsupported schema version.
    target = make_copy("bad_schema_version")
    payload = _read_json(target / "diagnostics.json")
    payload["schema_version"] = 999
    _write_json(target / "diagnostics.json", payload)
    with pytest.raises(ArtifactError, match="unsupported schema_version"):
        load_artifact_bundle(target)

    # Corrupt joblib bytes.
    target = make_copy("corrupt_joblib")
    (target / "scaler.joblib").write_bytes(b"definitely not a joblib file")
    with pytest.raises(ArtifactError, match="Could not load scaler.joblib"):
        load_artifact_bundle(target)

    # Wrong object type inside joblib.
    target = make_copy("wrong_scaler_type")
    joblib.dump({"not": "a scaler"}, target / "scaler.joblib")
    with pytest.raises(ArtifactError, match="does not contain a scikit-learn StandardScaler"):
        load_artifact_bundle(target)

    target = make_copy("wrong_kmeans_type")
    joblib.dump(StandardScaler().fit(np.ones((4, len(NUMERIC_FEATURES)))), target / "kmeans.joblib")
    with pytest.raises(ArtifactError, match="does not contain a scikit-learn KMeans"):
        load_artifact_bundle(target)

    # Tampered mapping: duplicate target segments.
    target = make_copy("bad_mapping_permutation")
    payload = _read_json(target / "segment_mapping.json")
    payload["raw_to_segment"] = [0, 0, 1, 2, 3, 4, 5]
    _write_json(target / "segment_mapping.json", payload)
    with pytest.raises(ArtifactError, match="permutation"):
        load_artifact_bundle(target)

    # Tampered mapping: reversed rates are no longer consistent/ascending.
    target = make_copy("bad_mapping_rates")
    payload = _read_json(target / "segment_mapping.json")
    payload["segment_purchase_rates"] = list(reversed(payload["segment_purchase_rates"]))
    _write_json(target / "segment_mapping.json", payload)
    with pytest.raises(ArtifactError, match="segment_mapping.json"):
        load_artifact_bundle(target)

    # Tampered profiles: purchase rate disagrees with the mapping artifact.
    target = make_copy("tampered_profile")
    payload = _read_json(target / "segment_profiles.json")
    payload["segments"][0]["purchase_rate"] = 0.999
    _write_json(target / "segment_profiles.json", payload)
    with pytest.raises(ArtifactError, match="does not match segment_mapping.json"):
        load_artifact_bundle(target)

    # Tampered diagnostics: wrong selected k.
    target = make_copy("bad_selected_k")
    payload = _read_json(target / "diagnostics.json")
    payload["selected_k"] = 8
    _write_json(target / "diagnostics.json", payload)
    with pytest.raises(ArtifactError, match="selected_k must be 7"):
        load_artifact_bundle(target)

    # Tampered metadata: session count disagrees with profiles.
    target = make_copy("bad_metadata_sessions")
    payload = _read_json(target / "artifact_metadata.json")
    payload["dataset"]["sessions"] = payload["dataset"]["sessions"] - 1
    _write_json(target / "artifact_metadata.json", payload)
    with pytest.raises(ArtifactError, match="sessions do not match"):
        load_artifact_bundle(target)

    # Tampered feature schema: clustering features changed.
    target = make_copy("bad_feature_schema")
    payload = _read_json(target / "feature_schema.json")
    payload["clustering_features"] = payload["clustering_features"][:-1]
    _write_json(target / "feature_schema.json", payload)
    with pytest.raises(ArtifactError, match="clustering_features"):
        load_artifact_bundle(target)


# ---------------------------------------------------------------------------
# Build safeguards and target exclusion
# ---------------------------------------------------------------------------
def test_build_records_silhouette_best_without_overriding_fixed_k7(
    monkeypatch: pytest.MonkeyPatch, synthetic_frame: pd.DataFrame
) -> None:
    def fake_diagnostics(*args, **kwargs):
        return [
            {
                "k": k,
                "inertia": 1000.0 - 10.0 * k,
                "silhouette": 0.9 if k == 5 else 0.2,
                "inertia_drop_pct": None if k == 2 else 1.0,
            }
            for k in range(2, 11)
        ]

    monkeypatch.setattr(artifacts_module, "compute_k_diagnostics", fake_diagnostics)

    built = build_artifacts(synthetic_frame, generated_at_utc=SYNTHETIC_TIMESTAMP)

    assert built.diagnostics["selected_k"] == 7
    assert built.diagnostics["silhouette_best_k"] == 5
    assert built.kmeans.n_clusters == 7


def test_build_validates_training_frame(synthetic_frame: pd.DataFrame) -> None:
    with pytest.raises(ValidationError, match="missing required column"):
        build_artifacts(synthetic_frame.drop(columns=["Revenue"]))

    bad = synthetic_frame.copy()
    bad.loc[bad.index[0], "PageValues"] = -1.0
    with pytest.raises(ValidationError, match="PageValues"):
        build_artifacts(bad)


def test_revenue_is_not_a_clustering_input_and_only_orders_segments(
    synthetic_frame: pd.DataFrame, synthetic_built: BuiltArtifacts
) -> None:
    altered = synthetic_frame.copy()
    altered["Revenue"] = 1 - altered["Revenue"]

    built_alt = build_artifacts(
        altered,
        train_sha256="1" * 64,
        generated_at_utc=SYNTHETIC_TIMESTAMP,
    )

    # Clustering inputs and fitted models are identical: Revenue never enters
    # the scaler or KMeans.
    np.testing.assert_allclose(
        built_alt.scaler.mean_, synthetic_built.scaler.mean_, rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(
        built_alt.scaler.scale_, synthetic_built.scaler.scale_, rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(
        built_alt.kmeans.cluster_centers_,
        synthetic_built.kmeans.cluster_centers_,
        rtol=0,
        atol=1e-12,
    )
    assert built_alt.kmeans.inertia_ == pytest.approx(synthetic_built.kmeans.inertia_)

    # Reversing observed purchase rates reverses the reporting order while the
    # cluster structure itself is unchanged.
    assert built_alt.raw_to_segment == tuple(
        K_CLUSTERS - 1 - segment for segment in synthetic_built.raw_to_segment
    )
    assert built_alt.mapping["segment_purchase_rates"] == pytest.approx(
        [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
    )
    assert synthetic_built.mapping["segment_purchase_rates"] == pytest.approx(
        [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75]
    )
    assert built_alt.segment_profiles["overall"]["buyers"] == 35
    assert synthetic_built.segment_profiles["overall"]["buyers"] == 21


# ---------------------------------------------------------------------------
# Public UCI artifacts integration
# ---------------------------------------------------------------------------
def test_public_saved_artifacts_match_fresh_build_and_invariants(
    public_df: pd.DataFrame,
    public_sha256: str,
    public_bundle: ArtifactBundle,
    fresh_public_build: BuiltArtifacts,
) -> None:
    bundle = public_bundle
    fresh = fresh_public_build

    assert bundle.models_dir == DEFAULT_MODELS_DIR
    assert bundle.metadata["private"] is False
    assert bundle.metadata["public_demo"] is True
    assert bundle.metadata["dataset"]["name"] == "Public Demo — UCI Online Shoppers Purchasing Intention Dataset"
    assert bundle.metadata["dataset"]["sha256"] == public_sha256 == EXPECTED_TRAIN_SHA256
    assert bundle.metadata["dataset"]["rows"] == EXPECTED_TRAIN_SHAPE[0]
    assert bundle.metadata["dataset"]["columns"] == EXPECTED_TRAIN_SHAPE[1]
    assert bundle.metadata["dataset"]["sessions"] == len(public_df)
    assert bundle.metadata["dataset"]["buyers"] == int(public_df["Revenue"].sum())
    assert bundle.metadata["dataset"]["purchase_rate"] == pytest.approx(
        float(public_df["Revenue"].mean())
    )
    assert "reference_notebook" not in bundle.metadata
    assert bundle.metadata["artifact_files"] == list(ARTIFACT_FILENAMES)
    assert bundle.metadata["schema_version"] == ARTIFACT_SCHEMA_VERSION
    assert bundle.metadata["methodology"]["clustering_features"] == list(NUMERIC_FEATURES)

    assert bundle.segment_labels == tuple(
        SEGMENT_LABELS[index] for index in range(K_CLUSTERS)
    )
    assert bundle.mapping == fresh.mapping
    assert bundle.feature_schema == fresh.feature_schema
    assert bundle.segment_profiles == fresh.segment_profiles
    assert bundle.diagnostics == fresh.diagnostics
    assert bundle.raw_to_segment == fresh.raw_to_segment
    assert bundle.segment_to_raw == fresh.segment_to_raw
    np.testing.assert_allclose(bundle.scaler.mean_, fresh.scaler.mean_, rtol=0, atol=1e-15)
    np.testing.assert_allclose(bundle.scaler.scale_, fresh.scaler.scale_, rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        bundle.kmeans.cluster_centers_,
        fresh.kmeans.cluster_centers_,
        rtol=0,
        atol=1e-15,
    )
    assert bundle.kmeans.inertia_ == pytest.approx(fresh.kmeans.inertia_, abs=1e-9)

    checks = evaluate_public_demo_invariants(bundle.segment_profiles, bundle.diagnostics)
    failed = [check for check in checks if not check["passed"]]
    assert not failed, failed
    assert len(checks) == 7

    assigned = assign_segments_with_bundle(public_df, bundle)
    np.testing.assert_array_equal(assigned, fresh.segment_ids)


def test_public_release_gitignore_protects_secrets_and_caches_only() -> None:
    project_root = Path(__file__).resolve().parents[1]
    gitignore = (project_root / ".gitignore").read_text(encoding="utf-8")
    lines = {line.strip() for line in gitignore.splitlines()}

    assert ".streamlit/secrets.toml" in lines
    assert ".env" in lines
    assert "__pycache__/" in lines
    assert ".pytest_cache/" in lines
    assert ".venv/" in lines
    # Public UCI data and public-demo artifacts are intended to be publishable.
    assert "data/raw/" not in lines
    assert "models/*" not in lines
    assert "*.joblib" not in lines
    assert not (project_root / "data" / "raw").exists()
    assert not list(project_root.glob("notebooks/**/*.ipynb"))
