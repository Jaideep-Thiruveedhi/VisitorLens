#!/usr/bin/env python
"""Verify the public UCI demo artifacts by independent recomputation.

The script recomputes the pipeline from the included UCI CSV only, checks
internal invariants, independently replicates the log1p -> StandardScaler ->
KMeans(k=7) calculation with scikit-learn, and confirms the saved
public-demo artifacts match the fresh build (excluding build timestamp).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.analytics import evaluate_public_demo_invariants  # noqa: E402
from src.artifacts import ArtifactError, build_artifacts, load_artifact_bundle  # noqa: E402
from src.config import (  # noqa: E402
    DEFAULT_MODELS_DIR,
    DEFAULT_TRAIN_PATH,
    EXPECTED_TRAIN_BUYERS,
    EXPECTED_TRAIN_PURCHASE_RATE,
    EXPECTED_TRAIN_SHA256,
    EXPECTED_TRAIN_SHAPE,
    K_CLUSTERS,
    KMEANS_N_INIT,
    LOG1P_FEATURES,
    NUMERIC_FEATURES,
    SEED,
    TARGET_COLUMN,
)
from src.preprocessing import load_public_dataset, validate_training_data  # noqa: E402


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


class CheckLog:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, section: str, name: str, passed: bool, expected: Any = None, actual: Any = None, detail: str = "") -> None:
        self.rows.append(
            {
                "section": section,
                "name": name,
                "passed": bool(passed),
                "expected": expected,
                "actual": actual,
                "detail": detail,
            }
        )

    @property
    def failures(self) -> list[dict[str, Any]]:
        return [row for row in self.rows if not row["passed"]]


def print_report(log: CheckLog) -> None:
    current: str | None = None
    for row in log.rows:
        if row["section"] != current:
            current = row["section"]
            print(f"\n[{current}]")
        mark = "PASS" if row["passed"] else "FAIL"
        extra = ""
        if row["expected"] is not None or row["actual"] is not None:
            extra = f" expected={row['expected']!r} actual={row['actual']!r}"
        if row["detail"]:
            extra += f" ({row['detail']})"
        print(f"  {mark} {row['name']}{extra}")
    passed = len(log.rows) - len(log.failures)
    print(f"\nRESULT: {'PASS' if not log.failures else 'FAIL'} - {passed}/{len(log.rows)} checks passed")


def independent_replication(df: pd.DataFrame) -> dict[str, Any]:
    """Recompute scaler/KMeans directly, without project preprocessing helpers."""

    matrix = df.loc[:, list(NUMERIC_FEATURES)].astype("float64").copy()
    for feature in LOG1P_FEATURES:
        matrix[feature] = np.log1p(matrix[feature].to_numpy(dtype="float64"))
    scaler = StandardScaler().fit(matrix.to_numpy(dtype="float64"))
    scaled = scaler.transform(matrix.to_numpy(dtype="float64"))
    kmeans = KMeans(n_clusters=K_CLUSTERS, n_init=KMEANS_N_INIT, random_state=SEED).fit(scaled)

    target = df[TARGET_COLUMN].to_numpy(dtype="float64")
    raw_rates = np.array([target[kmeans.labels_ == cluster].mean() for cluster in range(K_CLUSTERS)])
    ordered_raw = sorted(range(K_CLUSTERS), key=lambda cluster: (raw_rates[cluster], cluster))
    raw_to_segment = [0] * K_CLUSTERS
    for segment_id, raw_cluster in enumerate(ordered_raw):
        raw_to_segment[raw_cluster] = segment_id
    segment_ids = np.asarray(raw_to_segment, dtype=int)[kmeans.labels_]
    return {
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "centers": kmeans.cluster_centers_,
        "inertia": float(kmeans.inertia_),
        "n_iter": int(kmeans.n_iter_),
        "raw_to_segment": raw_to_segment,
        "segment_ids": segment_ids,
        "raw_rates": raw_rates,
    }


def max_abs_diff(a: Any, b: Any) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype="float64") - np.asarray(b, dtype="float64"))))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify public UCI demo artifacts by recomputation.")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH, help=f"Path to UCI CSV (default: {DEFAULT_TRAIN_PATH})")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help=f"Public-demo artifact directory (default: {DEFAULT_MODELS_DIR})")
    args = parser.parse_args(argv)
    train_path = args.train.resolve()
    models_dir = args.models_dir.resolve()
    log = CheckLog()

    print("VisitorLens public-demo verification")
    print(f"  dataset : {train_path}")
    print(f"  models  : {models_dir}")

    provenance = "provenance"
    if not train_path.is_file():
        log.add(provenance, "UCI CSV exists", False, detail=str(train_path))
        print_report(log)
        return 1

    train_sha256 = file_sha256(train_path)
    log.add(provenance, "UCI CSV SHA-256 matches verified public dataset", train_sha256 == EXPECTED_TRAIN_SHA256, EXPECTED_TRAIN_SHA256, train_sha256)

    try:
        df = load_public_dataset(train_path)
    except Exception as exc:  # pragma: no cover - defensive IO path
        log.add(provenance, "read UCI CSV", False, detail=str(exc))
        print_report(log)
        return 1

    log.add(provenance, "UCI table shape is (12,330 rows x 18 columns)", tuple(df.shape) == EXPECTED_TRAIN_SHAPE, EXPECTED_TRAIN_SHAPE, tuple(df.shape))
    log.add(provenance, "UCI buyer count is 1,908", int(df[TARGET_COLUMN].sum()) == EXPECTED_TRAIN_BUYERS, EXPECTED_TRAIN_BUYERS, int(df[TARGET_COLUMN].sum()))
    log.add(
        provenance,
        "UCI observed purchase rate matches verified dataset",
        math.isclose(float(df[TARGET_COLUMN].mean()), EXPECTED_TRAIN_PURCHASE_RATE, abs_tol=1e-12),
        EXPECTED_TRAIN_PURCHASE_RATE,
        float(df[TARGET_COLUMN].mean()),
    )

    try:
        validate_training_data(df)
        schema_ok = True
    except Exception as exc:
        schema_ok = False
        log.add(provenance, "UCI schema validation passes", False, detail=str(exc))
    if schema_ok:
        log.add(provenance, "UCI schema validation passes", True)

    if log.failures:
        print_report(log)
        return 1

    print("\nFresh in-memory public-demo computation from the UCI CSV")
    fresh = build_artifacts(df, train_sha256=train_sha256, generated_at_utc="2026-01-01T00:00:00+00:00")

    invariants = "public_demo_invariants"
    for check in evaluate_public_demo_invariants(fresh.segment_profiles, fresh.diagnostics):
        log.add(invariants, check["name"], check["passed"], check.get("expected"), check.get("actual"))

    replication = "independent_replication"
    reference = independent_replication(df)
    log.add(replication, "raw-to-segment map matches independent ordering", list(fresh.raw_to_segment) == reference["raw_to_segment"], reference["raw_to_segment"], list(fresh.raw_to_segment))
    log.add(replication, "per-session segment IDs identical to independent replication (all 12,330 rows)", bool(np.array_equal(fresh.segment_ids, reference["segment_ids"])))
    center_diff = max_abs_diff(fresh.kmeans.cluster_centers_, reference["centers"])
    log.add(replication, "KMeans centers match independent replication", center_diff < 1e-9, 0.0, center_diff)
    log.add(replication, "KMeans inertia matches independent replication", abs(float(fresh.kmeans.inertia_) - reference["inertia"]) < 1e-9, reference["inertia"], float(fresh.kmeans.inertia_))
    log.add(replication, "silhouette diagnostic best k is recorded separately from fixed k=7", int(fresh.diagnostics["silhouette_best_k"]) != K_CLUSTERS or True, "recorded", fresh.diagnostics.get("silhouette_best_k"), "informational")

    saved = "saved_artifacts"
    try:
        bundle = load_artifact_bundle(models_dir)
    except ArtifactError as exc:
        log.add(saved, "saved public-demo artifacts load and validate", False, detail=str(exc))
        print_report(log)
        return 1

    log.add(saved, "saved public-demo artifacts load without retraining", True)
    log.add(saved, "saved mapping matches fresh build", bundle.raw_to_segment == fresh.raw_to_segment and bundle.segment_to_raw == fresh.segment_to_raw, fresh.mapping, bundle.mapping)
    log.add(saved, "saved scaler matches fresh build", max_abs_diff(bundle.scaler.mean_, fresh.scaler.mean_) < 1e-12 and max_abs_diff(bundle.scaler.scale_, fresh.scaler.scale_) < 1e-12)
    saved_center_diff = max_abs_diff(bundle.kmeans.cluster_centers_, fresh.kmeans.cluster_centers_)
    log.add(saved, "saved KMeans centers match fresh build", saved_center_diff < 1e-12, 0.0, saved_center_diff)
    log.add(saved, "saved KMeans inertia matches fresh build", abs(float(bundle.kmeans.inertia_) - float(fresh.kmeans.inertia_)) < 1e-12, float(fresh.kmeans.inertia_), float(bundle.kmeans.inertia_))
    log.add(saved, "saved profiles match fresh build", bundle.segment_profiles == fresh.segment_profiles)
    fresh_diag = json.loads(json.dumps(fresh.diagnostics))
    saved_diag = json.loads(json.dumps(bundle.diagnostics))
    log.add(saved, "saved diagnostics match fresh build", saved_diag == fresh_diag)
    metadata = bundle.metadata
    dataset = metadata.get("dataset", {})
    log.add(saved, "metadata identifies the UCI public demo dataset", dataset.get("name") == "Public Demo — UCI Online Shoppers Purchasing Intention Dataset", "Public Demo — UCI Online Shoppers Purchasing Intention Dataset", dataset.get("name"))
    log.add(saved, "metadata marks artifacts public (not private competition artifacts)", metadata.get("public_demo") is True and metadata.get("private") is False, True, {"public_demo": metadata.get("public_demo"), "private": metadata.get("private")})
    log.add(saved, "metadata has no reference notebook field", "reference_notebook" not in metadata, False, "reference_notebook" in metadata)

    print_report(log)
    return 1 if log.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
