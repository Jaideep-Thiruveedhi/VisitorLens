# UCI Online Shoppers Purchasing Intention Dataset — public demo source

This folder contains the public UCI dataset used to fit the VisitorLens
public-demo model independently. The model is described in the app and docs
as:

**Public Demo — UCI Online Shoppers Purchasing Intention Dataset**

## Attribution and licence

- **Dataset:** Online Shoppers Purchasing Intention Dataset
- **Source:** UCI Machine Learning Repository, dataset 468
  (<https://archive.ics.uci.edu/dataset/468/online%20shoppers%20purchasing%20intention%20dataset>)
- **DOI:** [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q)
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0),
  <https://creativecommons.org/licenses/by/4.0/>
- **Creators:** C. Sakar and Yomi Kastro
- **Citation:** Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing
  Intention Dataset* [Dataset]. UCI Machine Learning Repository.
  <https://doi.org/10.24432/C5F88Q>
- **Associated paper:** C. Okan Sakar, S. Olcay Polat, Mete Katircioglu,
  Yomi Kastro (2019), "Real-time prediction of online shoppers' purchasing
  intention using multilayer perceptron and LSTM recurrent neural networks",
  *Neural Computing and Applications*.
- **Donated to UCI:** 8/30/2018

See [`LICENSE`](LICENSE) for the attribution notice that applies to the files
in this folder.

## Files

| File | Description |
|---|---|
| `online_shoppers_intention.csv` | Unmodified UCI CSV: 12,330 sessions × 18 columns (17 features + `Revenue`). This is the sole fitting source for the public-demo artifacts. |
| `demo_sessions.json` | Six example sessions selected from the CSV for Session Explorer, with provenance row indices, rounded inputs, row context and the original UCI `Revenue` label. Loading an example fills the form only; it does not alter saved profiles. |

### File integrity

| Artifact | SHA-256 |
|---|---|
| UCI archive `online+shoppers+purchasing+intention+dataset.zip` | `2972e6184d3ad7beaaa831d9fc2b059dc3ee29df69d1ec593c466a5cd8485d14` |
| `online_shoppers_intention.csv` | `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9` |

Tests re-check every example session against its `row_index` in
`online_shoppers_intention.csv`.

## Dataset facts

| Measure | UCI dataset |
|---|---:|
| Sessions | 12,330 |
| Sessions with `Revenue = True` | 1,908 |
| Observed purchase rate | 15.4745% |
| Missing values | 0 |
| Months covered | Feb, Mar, May, June, Jul, Aug, Sep, Oct, Nov, Dec |

The public-demo scaler, KMeans model, segment ordering, profiles and
diagnostics are recalculated from this file by
`scripts/build_artifacts.py`. They are not reused from any other dataset.

## Example sessions

`row_index` is the 0-based data row in `online_shoppers_intention.csv`
(header excluded). Inputs in `demo_sessions.json` are the ten numeric
clustering fields rounded to the Session Explorer form's display precision.

| Key | Label | Row index | UCI month | UCI visitor type | UCI weekend | UCI `Revenue` |
|---|---|---:|---|---|---|---|
| `uci_bounce` | Bounce-heavy exit | 12180 | Dec | Returning_Visitor | No | No |
| `uci_deep_research` | Deep product research | 7900 | Aug | Returning_Visitor | No | No |
| `uci_high_value` | High-value product journey | 5464 | Nov | Returning_Visitor | Yes | Yes |
| `uci_info_deep` | Informational deep-dive | 8234 | Nov | Returning_Visitor | No | No |
| `uci_special_day` | Special-day visit | 174 | Feb | Returning_Visitor | Yes | No |
| `uci_new_short` | New visitor short browse | 11178 | Dec | New_Visitor | No | No |

`Month`, `VisitorType` and `Weekend` are shown only as context in the UI
note; they are not Session Explorer inputs and never enter clustering.
