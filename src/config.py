"""Project-wide constants for the public UCI demo build of VisitorLens.

The public release is fitted independently on the UCI Online Shoppers
Purchasing Intention Dataset. No competition data, notebook checkpoints, or
competition-fitted artifacts are used.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DATASET_RELATIVE_PATH = (
    "data/demo/uci_online_shoppers/online_shoppers_intention.csv"
)
DEFAULT_TRAIN_PATH = PROJECT_ROOT / PUBLIC_DATASET_RELATIVE_PATH
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models" / "public_demo"

# ---------------------------------------------------------------------------
# Verified public input contract
# ---------------------------------------------------------------------------
EXPECTED_TRAIN_SHA256 = (
    "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9"
)
EXPECTED_TRAIN_SHAPE = (12_330, 18)
EXPECTED_TRAIN_BUYERS = 1_908
EXPECTED_TRAIN_PURCHASE_RATE = EXPECTED_TRAIN_BUYERS / EXPECTED_TRAIN_SHAPE[0]
PUBLIC_DATASET_NAME = (
    "Public Demo — UCI Online Shoppers Purchasing Intention Dataset"
)
PUBLIC_DATASET_SOURCE_URL = (
    "https://archive.ics.uci.edu/dataset/468/"
    "online%20shoppers%20purchasing%20intention%20dataset"
)
PUBLIC_DATASET_DOI = "10.24432/C5F88Q"
PUBLIC_DATASET_LICENCE = "CC BY 4.0"
PUBLIC_DATASET_CITATION = (
    "Sakar, C. & Kastro, Y. (2018). Online Shoppers Purchasing Intention "
    "Dataset [Dataset]. UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C5F88Q."
)

# ---------------------------------------------------------------------------
# Feature contract (ten numeric UCI clustering inputs, fixed order)
# ---------------------------------------------------------------------------
TARGET_COLUMN = "Revenue"
ID_COLUMN = "id"  # accepted if present; the UCI CSV itself has no id column

NUMERIC_FEATURES = (
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
)

LOG1P_FEATURES = (
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "PageValues",
)

UNTRANSFORMED_NUMERIC_FEATURES = (
    "BounceRates",
    "ExitRates",
    "SpecialDay",
)

COUNT_FEATURES = (
    "Administrative",
    "Informational",
    "ProductRelated",
)

CONTINUOUS_NONNEGATIVE_FEATURES = (
    "Administrative_Duration",
    "Informational_Duration",
    "ProductRelated_Duration",
    "PageValues",
)

UNIT_INTERVAL_FEATURES = (
    "BounceRates",
    "ExitRates",
    "SpecialDay",
)

CATEGORICAL_FEATURES = (
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
)

REQUIRED_TRAIN_COLUMNS = (
    *NUMERIC_FEATURES,
    *CATEGORICAL_FEATURES,
    TARGET_COLUMN,
)

# The categorical fields are used for profiling only. KMeans receives only the
# ten numeric features above.
CLUSTERING_FEATURES = NUMERIC_FEATURES

# ---------------------------------------------------------------------------
# Fixed public-demo segmentation methodology
# ---------------------------------------------------------------------------
SEED = 42
K_CLUSTERS = 7
KMEANS_N_INIT = 10
K_DIAGNOSTIC_RANGE = tuple(range(2, 11))
SILHOUETTE_SAMPLE_SIZE = 5000
SILHOUETTE_CHUNK_SIZE = 100

# Display labels for the independently fitted UCI demo segments, ordered by
# ascending observed UCI purchase rate. The UI must still describe every
# segment as an exploratory behavioural group, not a persona.
SEGMENT_LABELS = {
    0: "Bounce-Heavy Brief Sessions",
    1: "Special-Day Browsers",
    2: "Light Product Browsers",
    3: "Admin-Focused Product Browsers",
    4: "Informational Browsers",
    5: "Deep Engaged Browsers",
    6: "High-Value Sessions",
}

# ---------------------------------------------------------------------------
# Artifact contract
# ---------------------------------------------------------------------------
ARTIFACT_SCHEMA_VERSION = 1
ARTIFACT_FILENAMES = (
    "scaler.joblib",
    "kmeans.joblib",
    "segment_mapping.json",
    "feature_schema.json",
    "segment_profiles.json",
    "diagnostics.json",
    "artifact_metadata.json",
)
JSON_ARTIFACT_FIELDS = {
    "segment_mapping.json": "segment_mapping",
    "feature_schema.json": "feature_schema",
    "segment_profiles.json": "segment_profiles",
    "diagnostics.json": "diagnostics",
    "artifact_metadata.json": "metadata",
}
