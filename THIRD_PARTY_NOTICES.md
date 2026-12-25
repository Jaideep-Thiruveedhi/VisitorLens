# Third-party notices

VisitorLens original code is licensed under the MIT licence in the root
`LICENSE` file. That licence applies only to original VisitorLens project
code. It does not replace the licences below.

## UCI Online Shoppers Purchasing Intention Dataset

- **Dataset:** Online Shoppers Purchasing Intention Dataset
- **Source:** UCI Machine Learning Repository, dataset 468
  <https://archive.ics.uci.edu/dataset/468/online%20shoppers%20purchasing%20intention%20dataset>
- **DOI:** <https://doi.org/10.24432/C5F88Q>
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0),
  <https://creativecommons.org/licenses/by/4.0/>
- **Creators:** C. Sakar and Yomi Kastro
- **Citation:** Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing
  Intention Dataset* [Dataset]. UCI Machine Learning Repository.
  <https://doi.org/10.24432/C5F88Q>
- **Donated to UCI:** 8/30/2018

Files affected: `data/demo/uci_online_shoppers/online_shoppers_intention.csv`
(unmodified), `data/demo/uci_online_shoppers/demo_sessions.json` (derived
selection with rounded display values and retained source row indices), and
artifacts/screenshots/documentation derived from that public CSV by the
build process in this repository.

You are free to share and adapt the UCI material for any purpose, provided
you give appropriate credit, provide a link to the licence, and indicate if
changes were made. See `data/demo/uci_online_shoppers/LICENSE`.

## Fonts

VisitorLens embeds two font families locally as woff2 files. Both are
licensed under the SIL Open Font License, Version 1.1 (OFL 1.1). The fonts
must not be sold by themselves, and modified versions must remain under the
OFL. The full OFL texts are included:

- **Inter** — Copyright (c) 2016 The Inter Project Authors.
  Licence text: `assets/fonts/LICENSE-Inter.txt`.
- **Sora** — Copyright 2019 The Sora Project Authors.
  Licence text: `assets/fonts/LICENSE-Sora.txt`.

SIL Open Font License 1.1 text is available at
<https://scripts.sil.org/OFL>. The OFL requirement does not apply to
documents created using the fonts.

## Python dependencies

Runtime and test dependencies are installed from `requirements.txt` (and
pytest for tests). They are not vendored into this repository except for the
font and dataset files above. Each dependency remains under its own licence;
the versions pinned for the verified environment are:

| Dependency | Typical licence |
|---|---|
| Streamlit | Apache License 2.0 |
| Plotly | MIT License |
| pandas | BSD 3-Clause License |
| NumPy | BSD 3-Clause License |
| scikit-learn | BSD 3-Clause License |
| joblib | BSD 3-Clause License |
| threadpoolctl | BSD 3-Clause License |
| pytest | MIT License |
| Playwright (verification only) | Apache License 2.0 |

Consult each upstream project's licence file for the authoritative terms.

## Screenshots

Screenshots under `docs/screenshots/` were generated locally from the
public-demo app running on UCI-fitted artifacts. The underlying UCI data
remains subject to the CC BY 4.0 attribution above.
