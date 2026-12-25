# VisitorLens — Public Demo

**Public Demo — UCI Online Shoppers Purchasing Intention Dataset**

VisitorLens is a local Streamlit workspace for exploratory behavioural
segmentation. This public release is fitted **independently** on the public
UCI Online Shoppers Purchasing Intention Dataset (dataset 468). It contains
no competition dataset, no competition-fitted artifacts, no competition
notebook, and no competition-derived profiles, metrics, or screenshots.

The app loads frozen public-demo artifacts read-only and never retrains at
startup. It shows nearest-centroid segment assignments only; it does not
predict purchase probabilities for individual sessions.

## Screenshots

![Landing](docs/screenshots/landing.png)

| Overview | Segment Explorer | Behaviour Analysis |
|---|---|---|
| ![Overview](docs/screenshots/overview-dashboard.png) | ![Segment Explorer](docs/screenshots/segments-explorer.png) | ![Behaviour Analysis](docs/screenshots/behaviour-analysis.png) |

| Session Explorer | Methodology | Setup screen |
|---|---|---|
| ![Session Explorer](docs/screenshots/session-explorer-form.png) | ![Methodology](docs/screenshots/methodology.png) | ![Setup required](docs/screenshots/setup-required.png) |

Additional fresh captures are in `docs/screenshots/`, including the
Session Explorer result, Behaviour distributions, segment scorecard, and
390 px mobile views. All screenshots were generated from the UCI-trained
public-demo artifacts in this repository.

## What it does

- **Landing** — product entry experience ("Understand Every Visit. Discover
  What Drives Conversion.") with an **Explore Dashboard** primary CTA,
  **Explore Segments** secondary CTA, feature highlights, KPI strip, and
  public-demo dataset information.
- **Overview Dashboard** — UCI headline KPIs (12,330 sessions; 1,908 buyer
  sessions; 15.5% observed purchase rate), segment distribution, observed
  purchase-rate bars, baseline profile, and session-share vs buyer-share.
- **Segment Explorer** — seven public-demo segments with evidence-based
  labels/descriptions, visitor-type mix, metric controls, comparison chart,
  and a reconciled scorecard.
- **Behaviour Analysis** — quantile spreads, mean-vs-median comparisons,
  PageValues vs observed rate, bounce vs exit, activity and visitor-type mix.
- **Session Explorer** — validated ten-feature form, segment-median presets,
  example UCI sessions, nearest/runner-up centroid distances, geometric
  relative margin, verified segment profile, comparison table, and
  preprocessing trace.
- **Methodology** — UCI dataset provenance, features/transforms, k
  diagnostics, ordering, runtime contract, caveats, and model card.

Segments are exploratory behavioural segments ordered by ascending observed
UCI purchase rate. They are not definitive personas, causal groups, or
individual purchase predictions.

## Tech stack

Runtime dependencies are pinned in `requirements.txt`: Streamlit, Plotly,
pandas, NumPy, scikit-learn, joblib, and threadpoolctl. The verified local
environment used Python 3.13.15 and pytest for tests; Playwright was used
only for screenshot/browser verification.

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
docs/                          methodology, provenance, verified results, audit, redesign report, screenshots
```

There is intentionally no `data/raw/`, no competition notebook directory,
and no competition-fitted model directory in this public tree.

## Installation and running

Requires Python 3.13 (verified 3.13.15). Create and activate a virtual
environment, then install:

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
```

The public-demo artifacts are included under `models/public_demo/`, so the
app can run immediately. To rebuild them from the included UCI CSV:

```bash
python scripts/build_artifacts.py
python scripts/verify_reproduction.py
streamlit run app.py
```

Open `http://127.0.0.1:8501`. If artifacts are missing or inconsistent, the
app shows a setup screen with the rebuild commands; it never fits a
replacement model at startup. `VISITORLENS_MODELS_DIR` can override the
artifact directory for tests.

## Tests

```bash
python -m pytest
```

The public suite covers preprocessing, segmentation, analytics, artifact
loading/validation, UCI provenance, independent numerical reproduction,
all five Streamlit pages, Session Explorer validation/presets/examples,
no-retraining guards, and the public setup screen. See
`docs/verified_results.md` for the recorded public-run counts.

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

The included CSV is unmodified. `demo_sessions.json` is a derived selection
of six UCI rows with ten numeric fields rounded to form display precision;
see `data/demo/uci_online_shoppers/README.md` and its `LICENSE`.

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
