# Data provenance — public UCI demo

Only one dataset is used in this public release: the UCI Online Shoppers
Purchasing Intention Dataset. There is no competition dataset, competition
notebook, competition-fitted artifact, or competition-derived statistic in
this tree.

## Public dataset

| Item | Value |
|---|---|
| Label | Public Demo — UCI Online Shoppers Purchasing Intention Dataset |
| Location | `data/demo/uci_online_shoppers/online_shoppers_intention.csv` |
| Source | UCI Machine Learning Repository, dataset 468 |
| Source URL | <https://archive.ics.uci.edu/dataset/468/online%20shoppers%20purchasing%20intention%20dataset> |
| DOI | [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q) |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Creators | C. Sakar and Yomi Kastro |
| Citation | Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5F88Q> |
| Donated | 8/30/2018 |
| CSV SHA-256 | `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9` |
| CSV bytes | 1,072,063 |
| Shape | 12,330 rows × 18 columns |
| Buyers (`Revenue=True`) | 1,908 |
| Observed purchase rate | 15.4745% |
| Missing values | 0 |

The CSV is included unmodified. The build scripts verify its SHA-256 and
shape and refuse a different file.

## Schema and feature compatibility

The UCI header is:

`Administrative, Administrative_Duration, Informational,
Informational_Duration, ProductRelated, ProductRelated_Duration,
BounceRates, ExitRates, PageValues, SpecialDay, Month,
OperatingSystems, Browser, Region, TrafficType, VisitorType, Weekend,
Revenue`

Compatibility with the VisitorLens design:

- The same ten numeric clustering features are present.
- The seven categorical profiling fields are present. `OperatingSystems`,
  `Browser`, `Region`, and `TrafficType` are integer-coded in UCI and are
  handled as categorical levels by the profiling code.
- UCI has no `id` column; identifiers are not required or used.
- `Revenue` and `Weekend` load as booleans. The public loader converts only
  `Revenue` to numeric 0/1 for ordering/profiling; clustering never reads it.
- Months present: Feb, Mar, May, June, Jul, Aug, Sep, Oct, Nov, Dec.
- Visitor types: Returning_Visitor, New_Visitor, Other.

## Derived public files

| File | Provenance |
|---|---|
| `models/public_demo/*` | Fitted by `scripts/build_artifacts.py` solely from the UCI CSV above. |
| `data/demo/uci_online_shoppers/demo_sessions.json` | Six example rows selected from the same UCI CSV, with row indices and rounded display inputs. |
| `docs/screenshots/*.png` | Fresh captures from the public app using UCI-fitted artifacts. |
| `docs/methodology.md`, `docs/verified_results.md` | Recomputed UCI diagnostics/profiles and public test results. |

The six example sessions are provenance rows 12180, 7900, 5464, 8234, 174,
and 11178. Selecting one in Session Explorer fills the ten form inputs only;
it does not alter saved profiles.

## Excluded material

The following are absent by construction from this public tree (not merely
ignored): any competition notebook, official competition CSV, fitted
competition scaler/KMeans, competition profiles/mappings/metrics, row-level
competition-derived data, and screenshots generated from competition data.
Do not add such material to this repository.
