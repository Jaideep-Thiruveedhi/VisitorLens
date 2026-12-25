# Verified results — public UCI demo

All results below were recomputed in this public-release workspace from the
included UCI CSV only. No competition data or competition-fitted artifacts
were used.

## 1. Dataset verification

- Source: Public Demo — UCI Online Shoppers Purchasing Intention Dataset
  (UCI dataset 468, DOI 10.24432/C5F88Q, CC BY 4.0).
- File: `data/demo/uci_online_shoppers/online_shoppers_intention.csv`
- SHA-256: `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`
- Size: 1,072,063 bytes
- Shape: 12,330 rows × 18 columns
- Buyers (`Revenue=True`): 1,908
- Observed purchase rate: 15.4745%
- Missing values: 0

## 2. Independent demo model

Pipeline: ten numeric UCI features → `log1p` on seven skewed features →
`StandardScaler` → `KMeans(k=7, n_init=10, random_state=42)` →
ascending observed-rate ordering.

- Selected k=7 inertia: `34126.33141930567`
- Selected k=7 iterations: 29
- Selected k=7 sampled silhouette: 0.3585
- Silhouette-best diagnostic: k=3 (0.3677). The public demo fixes k=7 by
  specification and records both values; it does not claim k=7 is the
  silhouette maximum on UCI data.
- `raw_to_segment = [4, 1, 0, 3, 6, 2, 5]`
- `segment_to_raw = [2, 1, 5, 3, 0, 6, 4]`

| ID | Label | Sessions | Share | Buyers | Observed rate |
|---:|---|---:|---:|---:|---:|
| 0 | Bounce-Heavy Brief Sessions | 828 | 6.715% | 3 | 0.362% |
| 1 | Special-Day Browsers | 849 | 6.886% | 35 | 4.122% |
| 2 | Light Product Browsers | 3,889 | 31.541% | 162 | 4.166% |
| 3 | Admin-Focused Product Browsers | 3,028 | 24.558% | 204 | 6.737% |
| 4 | Informational Browsers | 981 | 7.956% | 128 | 13.048% |
| 5 | Deep Engaged Browsers | 1,258 | 10.203% | 385 | 30.604% |
| 6 | High-Value Sessions | 1,497 | 12.141% | 991 | 66.199% |

## 3. Reproduction verification

Command:

```bash
python scripts/build_artifacts.py
python scripts/verify_reproduction.py
```

Result: **27/27 checks PASS**, covering UCI hash/shape/buyer-rate
provenance, schema validation, seven public-demo invariants, independent
scikit-learn replication (all 12,330 segment assignments, centers, and
inertia), and saved-artifact equality with the fresh build.

## 4. Test suite

Command: `python -m pytest -q`

- Public workspace: **182 passed** (including the landing-page CTA test).
- Clean-environment copy (fresh venv, dependencies installed from
  `requirements.txt` plus pytest, artifacts rebuilt): **182 passed**.

Per-file counts:

| File | Tests |
|---|---:|
| `tests/test_preprocessing.py` | 52 |
| `tests/test_segmentation.py` | 30 |
| `tests/test_analytics.py` | 25 |
| `tests/test_artifacts.py` | 9 |
| `tests/test_ui.py` | 50 |
| `tests/test_demo.py` | 16 |

Coverage includes UCI schema/hash/provenance, preprocessing, segmentation,
silhouette diagnostics, fixed-k public build behaviour, profiles/invariants,
artifact round-trip/no-retraining guards, all five AppTest pages, seven
segments, Session Explorer presets/examples/validation, demo-session
provenance, setup screens, and absence of restricted paths.

## 5. Browser and screenshots

Freshly captured from the public app using a local Chrome/Playwright pass
at desktop 1600×1000 (also spot-checked at 1440×900 and 768×1024) and
mobile 390×844:

- `landing.png`
- `overview-dashboard.png`
- `segments-explorer.png`, `segments-scorecard.png`
- `behaviour-analysis.png`, `behaviour-distributions.png`
- `session-explorer-empty.png`, `session-explorer-form.png`,
  `session-explorer-result.png`
- `methodology.png`
- `setup-required.png` (empty artifact directory)
- `mobile-overview.png`, `mobile-segments.png`, `mobile-behaviour.png`,
  `mobile-session.png`, `mobile-methodology.png`

All values in the screenshots are UCI public-demo values (for example,
12,330 sessions, 15.5% observed rate, segment 6 at 66.2%). No competition
screenshots were reused. The final UI QA pass fixed the silhouette/inertia
chart ranges and silhouette-best annotation (k=3), then recaptured all 16
files with the main scroll container reset to the top.

## 6. Live deployment verification

- URL: <https://visitorlens-demo.onrender.com>
- Host: Render free web service, built from GitHub `main` commit `41fc926`.
- Build: `pip install -r requirements.txt`; start:
  `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`;
  `PYTHON_VERSION=3.13.15`.
- Health endpoint `/_stcore/health`: HTTP 200, body `ok`.
- Browser check (Chrome/Playwright, 1440×900): Landing rendered
  ("Understand Every Visit"), **Explore Dashboard** opened Overview with
  12,330 sessions / 1,908 buyers / 15.5%, Segment Explorer listed
  High-Value Sessions, and Methodology rendered the UCI k diagnostics.
  No console errors or page errors were observed. Free-tier cold starts can
  take up to about 50 seconds after inactivity.

## 7. Clean-environment check

A temporary copy excluding the original workspace history was tested with
a fresh virtual environment:

- `pip install -r requirements.txt` plus `pytest`: OK (`pip check` clean).
- `python scripts/build_artifacts.py`: OK (7 artifacts written/reloaded).
- `python scripts/verify_reproduction.py`: 27/27 PASS.
- `python -m pytest -q`: 182 passed.
- Setup screen with an empty models directory: actionable, no retraining.
