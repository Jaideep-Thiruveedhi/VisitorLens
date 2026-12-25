# VisitorLens — Public Demo

[![Live Demo](https://img.shields.io/badge/Live%20Demo-VisitorLens-FF2FB3?style=for-the-badge&logo=streamlit&logoColor=white)](https://visitorlens-demo.onrender.com)
[![Dataset: UCI 468](https://img.shields.io/badge/Dataset-UCI%20468%20%C2%B7%20CC%20BY%204.0-4361EE?style=for-the-badge)](https://doi.org/10.24432/C5F88Q)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-7B2FF7?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Tests: 182 passing](https://img.shields.io/badge/Tests-182%20passing-FF2FB3?style=for-the-badge)](docs/verified_results.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-4361EE?style=for-the-badge)](LICENSE)

**Live demo:** **<https://visitorlens-demo.onrender.com>**

**VisitorLens is an unsupervised machine-learning model and its analysis
dashboard, developed by Jaideep Thiruveedhi.** The model groups online-shopping
sessions into seven behavioural segments using K-Means; the Streamlit dashboard
is the interactive interface for analysing those segments, their behavioural
profiles, and how an individual session maps to them.

This public release is fitted **independently** on the public **UCI Online
Shoppers Purchasing Intention Dataset** (dataset 468, CC BY 4.0). The app loads
frozen artifacts read-only, never retrains at startup, and shows
nearest-centroid segment assignments rather than individual purchase
predictions.

> **Free-host note:** the demo runs on Render's free tier. If it has been idle,
> the first request can take up to about 50 seconds while the instance wakes.

## At a glance

| | |
|---|---|
| **Project** | Unsupervised ML model + interactive analysis dashboard, developed by Jaideep Thiruveedhi. |
| **Live demo** | <https://visitorlens-demo.onrender.com> |
| **Dataset** | UCI Online Shoppers Purchasing Intention Dataset (dataset 468) — 12,330 sessions × 18 columns, CC BY 4.0. No competition data or competition-fitted artifacts are included. |
| **Model** | Ten numeric features → `log1p` on seven skewed features → `StandardScaler` → `KMeans(k=7, n_init=10, random_state=42)`, ordered by ascending observed UCI purchase rate. |
| **Diagnostics** | Selected k=7 sampled silhouette **0.3585**; the diagnostic silhouette peak is **k=3 (0.3677)** and is recorded honestly. |
| **Headline result** | 1,908 buyer sessions; **15.5%** observed purchase rate; highest-rate segment **66.2%**. |
| **Runtime contract** | Seven frozen public-demo artifacts in `models/public_demo/`; no fitting or refitting in the app; Session Explorer uses nearest-centroid distances and profile lookup only. |
| **Stack** | Python 3.13, Streamlit, Plotly, pandas, NumPy, scikit-learn, joblib. |

## Segment snapshot

These are the seven UCI public-demo segments, ordered by ascending observed
purchase rate. Rates are descriptive outcomes for UCI sessions in each
segment, not causal effects or predicted probabilities.

| ID | Label | Sessions | Share | Buyers | Observed rate |
|---:|---|---:|---:|---:|---:|
| 0 | Bounce-Heavy Brief Sessions | 828 | 6.7% | 3 | 0.4% |
| 1 | Special-Day Browsers | 849 | 6.9% | 35 | 4.1% |
| 2 | Light Product Browsers | 3,889 | 31.5% | 162 | 4.2% |
| 3 | Admin-Focused Product Browsers | 3,028 | 24.6% | 204 | 6.7% |
| 4 | Informational Browsers | 981 | 8.0% | 128 | 13.0% |
| 5 | Deep Engaged Browsers | 1,258 | 10.2% | 385 | 30.6% |
| 6 | High-Value Sessions | 1,497 | 12.1% | 991 | 66.2% |

## Screenshots

![VisitorLens landing page](docs/screenshots/landing.png)

| Overview | Segment Explorer | Behaviour Analysis |
|---|---|---|
| ![Overview](docs/screenshots/overview-dashboard.png) | ![Segment Explorer](docs/screenshots/segments-explorer.png) | ![Behaviour Analysis](docs/screenshots/behaviour-analysis.png) |

| Session Explorer | Methodology | Mobile overview (390 px) |
|---|---|---|
| ![Session Explorer](docs/screenshots/session-explorer-form.png) | ![Methodology](docs/screenshots/methodology.png) | ![Mobile overview](docs/screenshots/mobile-overview.png) |

Additional fresh captures are in `docs/screenshots/`: the Session Explorer
result, Behaviour distributions, segment scorecard, setup screen, and 390 px
mobile views. All screenshots were captured from this repository's
UCI-trained public-demo app.

## What it does

- **Landing** — product entry experience ("Understand Every Visit. Discover
  What Drives Conversion.") with an **Explore Dashboard** primary CTA,
  **Explore Segments** secondary CTA, feature highlights, KPI strip, and
  public-demo dataset information.
- **Overview Dashboard** — UCI headline KPIs (12,330 sessions; 1,908 buyer
  sessions; 15.5% observed purchase rate), segment distribution, observed
  purchase-rate bars, baseline profile, and session-share vs buyer-share.
- **Segment Explorer** — seven public-demo segments with evidence-based
  labels and descriptions, visitor-type mix, metric controls, comparison
  chart, and a reconciled scorecard.
- **Behaviour Analysis** — quantile spreads, mean-vs-median comparisons,
  PageValues vs observed rate, bounce vs exit, activity and visitor-type mix.
- **Session Explorer** — validated ten-feature form, segment-median presets,
  example UCI sessions, nearest/runner-up centroid distances, geometric
  relative margin, verified segment profile, comparison table, and
  preprocessing trace.
- **Methodology** — UCI dataset provenance, features/transforms, k
  diagnostics, ordering, runtime contract, caveats, and model card.

Segments are exploratory behavioural groups. They are not definitive
personas, causal groups, or individual purchase predictions.

## Run locally

Requires Python 3.13 (verified with 3.13.15). The public-demo artifacts are
included under `models/public_demo/`, so the app runs immediately.

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Open <http://127.0.0.1:8501>. To rebuild the frozen artifacts from the
included UCI CSV and verify the public invariants:

```bash
python -m pip install pytest
python scripts/build_artifacts.py
python scripts/verify_reproduction.py
python -m pytest -q
```

If artifacts are missing or inconsistent, the app shows a setup screen with
the rebuild commands; it never fits a replacement model at startup.
`VISITORLENS_MODELS_DIR` can override the artifact directory for tests.
See `docs/verified_results.md` for the recorded 27/27 reproduction checks and
182 passing tests.

### Live deployment

The public demo runs on Render's free web-service tier, built from `main`:
Python 3.13.15, build command `pip install -r requirements.txt`, start
command `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`,
and health check `/_stcore/health`.

## How the model works

The public model is intentionally small and transparent:

1. Select ten numeric UCI session-behaviour features.
2. Apply `log1p` to seven skewed count/duration features.
3. Standardise with `StandardScaler`.
4. Fit `KMeans` with k=7, `n_init=10`, `random_state=42`.
5. Order raw clusters by ascending observed UCI purchase rate to obtain
   segments 0–6.

`Revenue`, identifiers, and categorical fields are never clustering inputs.
The app loads the saved scaler, KMeans model, mappings, profiles, schema,
diagnostics, and metadata, and validates them on load. See
[docs/methodology.md](docs/methodology.md) and [models/README.md](models/README.md).

## Project structure

```text
app.py                         Streamlit entry point and setup screen
src/                           config, preprocessing, segmentation, analytics, artifacts
scripts/                       build_artifacts.py, verify_reproduction.py
ui/                            Streamlit data/components/charts/theme/views (incl. landing)
ui/demo.py                     optional example UCI session loader
tests/                         unit, integration, AppTest and public-data tests
data/demo/uci_online_shoppers/ UCI CSV (CC BY 4.0), example sessions, README, LICENSE
models/public_demo/            independently fitted public-demo artifacts
models/README.md               artifact contract and rebuild notes
assets/fonts/                  Sora/Inter woff2 files and OFL licence texts
docs/                          methodology, provenance, verified results, audit, screenshots
```

There is intentionally no `data/raw/`, no competition notebook directory,
and no competition-fitted model directory in this public tree.

## Documentation

- [docs/methodology.md](docs/methodology.md)
- [docs/data_provenance.md](docs/data_provenance.md)
- [docs/verified_results.md](docs/verified_results.md)
- [docs/public_release_audit.md](docs/public_release_audit.md)
- [models/README.md](models/README.md)
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## Data attribution

**Public Demo — UCI Online Shoppers Purchasing Intention Dataset**

- Source: UCI Machine Learning Repository, dataset 468
  <https://archive.ics.uci.edu/dataset/468/online%20shoppers%20purchasing%20intention%20dataset>
- DOI: <https://doi.org/10.24432/C5F88Q>
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
  <https://creativecommons.org/licenses/by/4.0/>
- Citation: Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing
  Intention Dataset* [Dataset]. UCI Machine Learning Repository.
  <https://doi.org/10.24432/C5F88Q>

The included CSV is unmodified (`SHA-256
b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`).
`demo_sessions.json` is a derived selection of six UCI rows with ten numeric
fields rounded to form display precision; see
`data/demo/uci_online_shoppers/README.md` and its `LICENSE`.

## Licences

- **VisitorLens original code:** MIT — see [`LICENSE`](LICENSE). This applies
  only to original VisitorLens project code.
- **UCI dataset:** CC BY 4.0 — see `data/demo/uci_online_shoppers/LICENSE`.
- **Sora and Inter fonts:** SIL Open Font License 1.1 — see
  `assets/fonts/LICENSE-Sora.txt` and `assets/fonts/LICENSE-Inter.txt`.
- **Third-party software:** retained under their own licences; see
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

The MIT licence does not replace the UCI CC BY 4.0 licence, the font OFL
licences, or any third-party software licence.

## Limitations

- The seven public-demo segments are exploratory groups on a continuum.
  Diagnostics are recorded honestly: the sampled-silhouette peak is at k=3,
  while this demo fixes k=7 by specification.
- Observed purchase rates are descriptive UCI outcomes. They are not causal
  effects and not predicted probabilities for individual sessions.
- Session assignment is a nearest-centroid lookup in standardised
  log-transformed feature space. `Revenue`, identifiers, and categoricals
  are never clustering inputs.
