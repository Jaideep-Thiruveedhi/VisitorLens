# Methodology — public UCI demo

This document describes the independently fitted public-demo pipeline. All
numbers below were recomputed from the included UCI CSV; no competition
data, metrics, mappings, profiles, or screenshots are reused.

Source label used in the interface:

**Public Demo — UCI Online Shoppers Purchasing Intention Dataset**

## 1. Clustering inputs

KMeans receives exactly ten numeric UCI features, in this order:
`Administrative`, `Administrative_Duration`, `Informational`,
`Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`,
`BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`.

`log1p` is applied to the seven skewed features: `Administrative`,
`Administrative_Duration`, `Informational`, `Informational_Duration`,
`ProductRelated`, `ProductRelated_Duration`, and `PageValues`.
`BounceRates`, `ExitRates`, and `SpecialDay` pass through untransformed.

Observed UCI ranges stored in `models/public_demo/feature_schema.json`:

| Feature | Range | log1p |
|---|---:|---|
| Administrative | 0–27 | yes |
| Administrative_Duration | 0–3398.75 | yes |
| Informational | 0–24 | yes |
| Informational_Duration | 0–2549.375 | yes |
| ProductRelated | 0–705 | yes |
| ProductRelated_Duration | 0–63973.52223 | yes |
| BounceRates | 0–0.2 | no |
| ExitRates | 0–0.2 | no |
| PageValues | 0–361.7637419 | yes |
| SpecialDay | 0–1.0 | no |

`Revenue` is never a clustering input. It is used only after clustering to
order raw clusters by ascending observed UCI purchase rate and to compute
descriptive segment profiles. Categorical fields (`Month`,
`OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`,
`Weekend`) are profiling-only; the UCI CSV has no `id` column.

## 2. Preprocessing and model

1. Load `data/demo/uci_online_shoppers/online_shoppers_intention.csv` and
   normalise boolean `Revenue` to numeric 0/1.
2. Build the ten-column matrix and apply `log1p` to the seven features above.
3. Fit `StandardScaler` once on all 12,330 UCI rows.
4. Fit the specified public-demo model:
   `KMeans(n_clusters=7, n_init=10, random_state=42)`.
5. Order raw clusters by ascending observed UCI purchase rate.
6. Build overall and per-segment profiles, diagnostics, mapping, schema,
   and metadata; save and reload-validate seven artifacts.

At runtime the app loads the frozen scaler/centroids, applies the same
log1p + scaler transform, computes Euclidean distances, and never refits.

## 3. Diagnostics and the fixed-k decision

Diagnostics for k=2..10 were recomputed on the scaled UCI matrix. Inertia
is from the full matrix; silhouette uses the project's seeded 5,000-row
sample in memory-safe chunks.

| k | Inertia | Inertia drop % | Sampled silhouette |
|---:|---:|---:|---:|
| 2 | 90,021.73 | — | 0.2647 |
| 3 | 66,824.39 | 25.7686 | 0.3677 |
| 4 | 51,346.82 | 23.1616 | 0.3271 |
| 5 | 43,067.02 | 16.1252 | 0.3524 |
| 6 | 36,983.68 | 14.1253 | 0.3605 |
| 7 | 34,126.33 | 7.7260 | 0.3585 |
| 8 | 30,773.97 | 9.8234 | 0.3232 |
| 9 | 28,651.38 | 6.8974 | 0.3284 |
| 10 | 26,824.38 | 6.3767 | 0.3117 |

Important: the sampled-silhouette peak is at **k=3** (0.3677), not k=7.
The public demo nevertheless fixes **k=7 by specification** — the same
seven-cluster design requested for this public version — and records
`silhouette_best_k=3` separately from `selected_k=7`. It does not claim
that k=7 maximises silhouette on UCI data.

Selected k=7 model: inertia `34126.33141930567`, `n_iter=29`, sampled
silhouette `0.3585`.

## 4. Ordering, mapping, and profiles

Raw-to-segment mapping (ascending observed UCI rate):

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

Overall: 12,330 sessions, 1,908 buyers, 15.4745% observed purchase rate.
Labels are shorthand for the UCI profiles (for example, segment 1 has the
highest mean `SpecialDay`, segment 5 the deepest product/admin/info
activity, and segment 6 the highest mean `PageValues`). They remain
interpretive labels for exploratory segments, not personas.

## 5. Session assignment

Session Explorer validates exactly the ten numeric inputs, applies log1p
and the saved scaler, computes Euclidean distances to the seven saved
centroids, and reports the nearest segment, runner-up, distances, and

`relative_margin = (runner_up_distance - closest_distance) / runner_up_distance`.

The margin is a geometric distance gap, not confidence or probability.
The nearest segment's observed UCI purchase rate is historical/descriptive
and is never presented as an individual prediction.

## 6. Limitations

- Segments overlap on a continuum; low-to-moderate silhouettes mean they
  are not well-separated personas.
- No supervised purchase model, calibration, holdout probability estimate,
  causal adjustment, stability study, or drift analysis is included.
- Results describe this UCI sample only and should not be transferred to
  another store, period, or population without revalidation.
