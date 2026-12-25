#!/usr/bin/env python
"""Build public-demo VisitorLens artifacts from the UCI dataset only.

Usage (from the project root)::

    python scripts/build_artifacts.py
    python scripts/build_artifacts.py --train data/demo/uci_online_shoppers/online_shoppers_intention.csv --models-dir models/public_demo

The script refuses to run unless the input matches the verified UCI CSV
SHA-256 and shape. Everything is recomputed from the UCI file: seven-column
``log1p``, ``StandardScaler``, fixed ``KMeans(k=7, n_init=10,
random_state=42)``, purchase-rate ordering, profiles, and diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import evaluate_public_demo_invariants  # noqa: E402
from src.artifacts import (  # noqa: E402
    ArtifactError,
    build_artifacts,
    load_artifact_bundle,
    save_artifacts,
)
from src.config import (  # noqa: E402
    ARTIFACT_FILENAMES,
    DEFAULT_MODELS_DIR,
    DEFAULT_TRAIN_PATH,
    EXPECTED_TRAIN_SHA256,
    EXPECTED_TRAIN_SHAPE,
    PUBLIC_DATASET_RELATIVE_PATH,
)
from src.preprocessing import (  # noqa: E402
    ValidationError,
    load_public_dataset,
    validate_training_data,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _print_summary(built, train_path: Path, train_sha256: str) -> None:
    overall = built.segment_profiles["overall"]
    rows = {int(row["k"]): row for row in built.diagnostics["k_selection"]}

    print("VisitorLens public-demo artifact build")
    print("  source       : Public Demo — UCI Online Shoppers Purchasing Intention Dataset")
    print(f"  data file    : {train_path}")
    print(f"  data sha256  : {train_sha256}")
    print(
        "  dataset      : "
        f"{overall['sessions']:,} sessions x {built.metadata['dataset']['columns']} columns, "
        f"{overall['buyers']:,} buyers, observed purchase rate {overall['purchase_rate'] * 100:.4f}%"
    )
    print(
        "  segmentation : log1p on 7 columns -> StandardScaler -> "
        f"KMeans(k={built.diagnostics['selected_k']}, n_init={built.metadata['methodology']['kmeans']['n_init']}, "
        f"random_state={built.metadata['methodology']['kmeans']['random_state']})"
    )
    print(
        "  diagnostics  : "
        + ", ".join(
            f"k={k}: silhouette={row['silhouette']:.4f}"
            for k, row in sorted(rows.items())
        )
    )
    print(
        f"  silhouette   : best diagnostic k={built.diagnostics['silhouette_best_k']} "
        f"(public demo fixes k={built.diagnostics['selected_k']} by specification)"
    )
    print(
        f"  mapping      : raw_to_segment={built.mapping['raw_to_segment']} "
        f"segment_to_raw={built.mapping['segment_to_raw']}"
    )
    print()
    print(
        f"  {'segment':>7}  {'label':<32}  {'sessions':>8}  {'share %':>8}  {'buyers':>6}  {'purchase %':>10}"
    )
    for segment in built.segment_profiles["segments"]:
        segment_id = int(segment["segment_id"])
        print(
            f"  {segment_id:>7}  {built.mapping['segment_labels'][segment_id]:<32}  "
            f"{segment['sessions']:>8,}  {segment['share'] * 100:>8.2f}  "
            f"{segment['buyers']:>6,}  {segment['purchase_rate'] * 100:>10.2f}"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build public-demo VisitorLens artifacts from the UCI Online Shoppers dataset."
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=DEFAULT_TRAIN_PATH,
        help=f"Path to the UCI CSV (default: {PUBLIC_DATASET_RELATIVE_PATH})",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help=f"Artifact output directory (default: {DEFAULT_MODELS_DIR})",
    )
    args = parser.parse_args(argv)

    train_path = args.train.resolve()
    models_dir = args.models_dir.resolve()

    if not train_path.is_file():
        print(f"ERROR: UCI dataset not found: {train_path}", file=sys.stderr)
        print(
            f"Expected it at {PUBLIC_DATASET_RELATIVE_PATH}. No substitute dataset is used.",
            file=sys.stderr,
        )
        return 1

    train_sha256 = file_sha256(train_path)
    if train_sha256 != EXPECTED_TRAIN_SHA256:
        print("ERROR: UCI CSV SHA-256 mismatch; refusing to build.", file=sys.stderr)
        print(f"  expected: {EXPECTED_TRAIN_SHA256}", file=sys.stderr)
        print(f"  actual  : {train_sha256}", file=sys.stderr)
        return 2

    try:
        df = load_public_dataset(train_path)
    except Exception as exc:  # pragma: no cover - defensive IO error path
        print(f"ERROR: could not read {train_path}: {exc}", file=sys.stderr)
        return 1

    if tuple(df.shape) != EXPECTED_TRAIN_SHAPE:
        print(
            f"ERROR: unexpected UCI shape {tuple(df.shape)}; "
            f"expected {EXPECTED_TRAIN_SHAPE}.",
            file=sys.stderr,
        )
        return 2

    try:
        validate_training_data(df)
    except ValidationError as exc:
        print("ERROR: UCI data failed schema validation:", file=sys.stderr)
        for error in exc.errors:
            print(f"  - {error}", file=sys.stderr)
        return 2

    try:
        built = build_artifacts(df, train_sha256=train_sha256)
    except (ValidationError, ArtifactError) as exc:
        print(f"ERROR: artifact build failed: {exc}", file=sys.stderr)
        return 1

    checks = evaluate_public_demo_invariants(built.segment_profiles, built.diagnostics)
    failed = [check for check in checks if not check["passed"]]

    _print_summary(built, train_path, train_sha256)
    print(f"Public-demo invariants: {len(checks) - len(failed)}/{len(checks)} passed")
    if failed:
        print("ERROR: public-demo invariant checks failed; artifacts were not written.", file=sys.stderr)
        for check in failed:
            print(f"  - {check['name']}: expected {check['expected']}, got {check['actual']}", file=sys.stderr)
        return 1

    try:
        paths = save_artifacts(built, models_dir)
        bundle = load_artifact_bundle(models_dir)
    except (ArtifactError, OSError, ValueError, TypeError) as exc:
        print(f"ERROR: could not save/reload artifacts: {exc}", file=sys.stderr)
        return 1

    if (
        bundle.raw_to_segment != built.raw_to_segment
        or bundle.segment_to_raw != built.segment_to_raw
        or bundle.metadata.get("generated_at_utc") != built.metadata.get("generated_at_utc")
    ):
        print("ERROR: reloaded artifacts do not match the freshly built bundle.", file=sys.stderr)
        return 1

    print(f"Saved {len(paths)} public-demo artifacts to {models_dir}:")
    for filename in ARTIFACT_FILENAMES:
        path = models_dir / filename
        print(f"  - {filename} ({path.stat().st_size:,} bytes)")
    print("Reload validation: OK (loads without retraining).")
    print(f"Metadata: {json.dumps({'generated_at_utc': bundle.metadata['generated_at_utc']})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
