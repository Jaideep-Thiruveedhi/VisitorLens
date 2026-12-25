"""Shared fixtures for the VisitorLens public-demo tests.

Integration fixtures use the included UCI dataset and its independently
built public artifacts. They skip cleanly if either is absent.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.artifacts import (  # noqa: E402
    ArtifactBundle,
    ArtifactError,
    BuiltArtifacts,
    build_artifacts,
    load_artifact_bundle,
)
from src.config import (  # noqa: E402
    ARTIFACT_FILENAMES,
    CATEGORICAL_FEATURES,
    DEFAULT_MODELS_DIR,
    DEFAULT_TRAIN_PATH,
    EXPECTED_TRAIN_SHA256,
    EXPECTED_TRAIN_SHAPE,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from src.preprocessing import load_public_dataset  # noqa: E402

SYNTHETIC_SHA256 = "0" * 64
SYNTHETIC_TIMESTAMP = "2026-01-01T00:00:00+00:00"


def make_seven_blob_frame(rows_per_cluster: int = 8) -> pd.DataFrame:
    """Create a small valid training-shaped table with seven well-separated blobs.

    Blob ``b`` has observed purchase rate ``b / rows_per_cluster`` so segment
    ordering is known: ordered purchase rates are 0.0, 0.125, ..., 0.75.
    """

    records: list[dict[str, object]] = []
    row_id = 0
    for cluster in range(7):
        for offset in range(rows_per_cluster):
            records.append(
                {
                    ID_COLUMN: row_id,
                    "Administrative": cluster * 3 + (offset % 2),
                    "Administrative_Duration": float(cluster * 40 + offset * 0.5),
                    "Informational": cluster % 3,
                    "Informational_Duration": float(cluster * 7 + offset * 0.25),
                    "ProductRelated": int(4 + cluster * 9 + (offset % 3)),
                    "ProductRelated_Duration": float(
                        cluster * cluster * 55 + offset * 1.25
                    ),
                    "BounceRates": min(0.2, 0.01 + cluster * 0.02),
                    "ExitRates": min(0.2, 0.03 + cluster * 0.022),
                    "PageValues": float(
                        0 if cluster == 0 else 2.5 * cluster**2 + offset * 0.01
                    ),
                    "SpecialDay": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0][cluster % 6],
                    "Month": ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul"][cluster],
                    "OperatingSystems": str(1 + cluster % 3),
                    "Browser": str(1 + cluster % 2),
                    "Region": str(1 + cluster % 4),
                    "TrafficType": str(1 + cluster % 5),
                    "VisitorType": (
                        "New_Visitor" if cluster >= 3 else "Returning_Visitor"
                    ),
                    "Weekend": bool(cluster % 2),
                    TARGET_COLUMN: int(offset < cluster),
                }
            )
            row_id += 1
    return pd.DataFrame(
        records,
        columns=[ID_COLUMN, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES, TARGET_COLUMN],
    )


@pytest.fixture(scope="session")
def public_train_path() -> Path:
    if not DEFAULT_TRAIN_PATH.is_file():
        pytest.skip("Included UCI dataset is not present; skipping data integration test.")
    return DEFAULT_TRAIN_PATH


@pytest.fixture(scope="session")
def public_sha256(public_train_path: Path) -> str:
    digest = hashlib.sha256(public_train_path.read_bytes()).hexdigest().lower()
    if digest != EXPECTED_TRAIN_SHA256:
        pytest.fail(
            "The included UCI CSV does not match the verified SHA-256 "
            f"({digest}). Refusing to test against a different dataset."
        )
    return digest


@pytest.fixture(scope="session")
def public_df(public_train_path: Path, public_sha256: str) -> pd.DataFrame:
    df = load_public_dataset(public_train_path)
    if tuple(df.shape) != EXPECTED_TRAIN_SHAPE:
        pytest.fail(
            f"The UCI CSV has shape {tuple(df.shape)}, expected {EXPECTED_TRAIN_SHAPE}."
        )
    return df


@pytest.fixture(scope="session")
def fresh_public_build(
    public_df: pd.DataFrame, public_sha256: str
) -> BuiltArtifacts:
    return build_artifacts(
        public_df,
        train_sha256=public_sha256,
        generated_at_utc=SYNTHETIC_TIMESTAMP,
    )


@pytest.fixture(scope="session")
def public_bundle() -> ArtifactBundle:
    missing = [name for name in ARTIFACT_FILENAMES if not (DEFAULT_MODELS_DIR / name).is_file()]
    if missing:
        pytest.skip(
            "Public-demo built artifacts are not present; run scripts/build_artifacts.py."
        )
    try:
        return load_artifact_bundle(DEFAULT_MODELS_DIR)
    except ArtifactError as exc:
        pytest.fail(f"Saved public-demo artifacts failed validation: {exc}")


@pytest.fixture(scope="session")
def synthetic_frame() -> pd.DataFrame:
    return make_seven_blob_frame()


@pytest.fixture(scope="session")
def synthetic_built(synthetic_frame: pd.DataFrame) -> BuiltArtifacts:
    return build_artifacts(
        synthetic_frame,
        train_sha256=SYNTHETIC_SHA256,
        generated_at_utc=SYNTHETIC_TIMESTAMP,
    )


@pytest.fixture
def valid_session() -> dict[str, int | float]:
    return {
        "Administrative": 2,
        "Administrative_Duration": 30.5,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 25,
        "ProductRelated_Duration": 600.0,
        "BounceRates": 0.02,
        "ExitRates": 0.03,
        "PageValues": 0.0,
        "SpecialDay": 0.0,
    }
