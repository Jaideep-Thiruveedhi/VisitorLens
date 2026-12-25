# Public-demo artifacts

This directory contains artifacts fitted **only** on the included UCI
Online Shoppers Purchasing Intention Dataset (CC BY 4.0). They are stored
under `models/public_demo/` and are separate from any private workspace.

Source label: **Public Demo — UCI Online Shoppers Purchasing Intention
Dataset** (UCI dataset 468, DOI 10.24432/C5F88Q).

## Files

| File | Format | Purpose |
|---|---|---|
| `scaler.joblib` | joblib (`StandardScaler`) | Fitted mean/scale for the ten-feature log-transformed UCI matrix. |
| `kmeans.joblib` | joblib (`KMeans`) | Frozen public-demo model: k=7, n_init=10, random_state=42. |
| `segment_mapping.json` | JSON | Raw/segment mappings and ordered segment labels. |
| `feature_schema.json` | JSON | Features, transforms, input rules, observed UCI ranges, categorical levels. |
| `segment_profiles.json` | JSON | Overall and per-segment UCI counts, shares, buyers, observed rates, numeric summaries, categorical mixes. |
| `diagnostics.json` | JSON | k=2..10 diagnostics; records `selected_k=7` by specification and `silhouette_best_k=3` honestly. |
| `artifact_metadata.json` | JSON | UCI provenance, licence/DOI/citation, SHA-256, methodology, library versions. |

All files are validated on load by `src.artifacts.load_artifact_bundle`.
The app never refits them at startup.

## Rebuild

```bash
python scripts/build_artifacts.py
python scripts/verify_reproduction.py
```

The build verifies the UCI CSV SHA-256
(`b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`) and
shape (12,330 × 18) before fitting. It recomputes: seven-column `log1p`,
`StandardScaler`, `KMeans(k=7, n_init=10, random_state=42)`, ascending
observed-rate ordering, profiles, and diagnostics.

## Trusted joblib caveat

The `.joblib` files are pickled scikit-learn objects. Load only artifacts
from this repository or rebuilt locally from the verified UCI CSV. Loading
untrusted joblib files can execute arbitrary code.

## Attribution

UCI material remains under CC BY 4.0. See
`data/demo/uci_online_shoppers/LICENSE` and `THIRD_PARTY_NOTICES.md`.
The root MIT licence covers original VisitorLens code only and does not
replace the UCI licence.
