# Public release audit — UCI demo

Date: 2026-12-25

This report covers the separate public-release workspace at
`VisitorLens-public-release`. The original workspace was not overwritten or
deleted. This section records the pre-push audit snapshot: at that time no
remote had been added and nothing had been pushed or deployed. See §10 for
the published repository and live demo.

## Final recommendation

**READY for GitHub** — subject to the normal final step of creating the
initial local commit (and only pushing under separate explicit instruction).

Reason: the public tree contains only UCI-derived data/results and original
project code. Restricted competition material is absent by construction,
licences/attribution are documented, fresh screenshots were generated from
the UCI model, and clean-environment build/verification/tests pass.

## 1. Files included and excluded

### Included (staged for the initial public commit)

- Application/code: `app.py`, `src/`, `ui/`, `scripts/`, `tests/`,
  `.streamlit/config.toml`, `pytest.ini`, `requirements.txt`.
- Public data: `data/demo/uci_online_shoppers/` (UCI CSV, example sessions,
  README, LICENSE).
- Public artifacts: `models/public_demo/` (7 UCI-fitted artifacts) and
  `models/README.md`.
- Assets: Sora/Inter woff2 fonts plus their OFL licence texts.
- Docs: `README.md`, `THIRD_PARTY_NOTICES.md`, `UI_REDESIGN_REPORT.md`,
  `docs/methodology.md`, `docs/data_provenance.md`,
  `docs/verified_results.md`, this audit, `PROGRESS.md`, `TODO.md`, and
  fresh `docs/screenshots/` (including `landing.png`).
- Root MIT `LICENSE` for original VisitorLens code.

### Excluded by construction (not merely gitignored)

- Original competition notebook (no `notebooks/` tree).
- Official competition dataset (no `data/raw/`).
- Competition-fitted scaler/KMeans/profiles/mappings.
- Competition-derived aggregate statistics, checkpoints, labels, and rates.
- Competition-generated screenshots.
- Row-level competition-derived data.
- Secrets/credentials (none present; `.gitignore` also protects secrets/env).

Staged file list was inspected with `git ls-files` after `git add -A`.
A content scan found no competition notebook name/hash, old competition
totals/rates, local absolute user paths, or secret-like strings in the
public tree (ordinary UCI row substrings aside).

## 2. Public dataset verification

- Label: **Public Demo — UCI Online Shoppers Purchasing Intention Dataset**
- UCI dataset 468; DOI `10.24432/C5F88Q`; CC BY 4.0.
- Creators/citation: Sakar, C. & Kastro, Y. (2018), UCI Machine Learning
  Repository. Associated paper authors corrected in folder README.
- CSV SHA-256:
  `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`
- CSV bytes: 1,072,063; shape 12,330 × 18; buyers 1,908; rate 15.4745%;
  missing values 0.
- Schema: the same ten numeric clustering features, seven categorical
  profiling fields, and `Revenue`; UCI has no `id`. Boolean `Revenue` is
  normalised to 0/1 by the public loader. The source CSV is unchanged.

## 3. Independent demo model results

Pipeline recomputed from UCI only: seven-feature `log1p` → `StandardScaler`
→ `KMeans(k=7, n_init=10, random_state=42)` → ascending observed-rate
ordering.

- `selected_k=7`; inertia `34126.33141930567`; `n_iter=29`.
- Sampled silhouette at k=7: `0.3585`.
- Silhouette-best diagnostic: **k=3** (0.3677). The demo fixes k=7 by
  specification and records k=3 separately; no claim is made that k=7 is
  the UCI silhouette maximum.
- `raw_to_segment = [4, 1, 0, 3, 6, 2, 5]`
- `segment_to_raw = [2, 1, 5, 3, 0, 6, 4]`

| ID | Label | Sessions | Buyers | Observed rate |
|---:|---|---:|---:|---:|
| 0 | Bounce-Heavy Brief Sessions | 828 | 3 | 0.362% |
| 1 | Special-Day Browsers | 849 | 35 | 4.122% |
| 2 | Light Product Browsers | 3,889 | 162 | 4.166% |
| 3 | Admin-Focused Product Browsers | 3,028 | 204 | 6.737% |
| 4 | Informational Browsers | 981 | 128 | 13.048% |
| 5 | Deep Engaged Browsers | 1,258 | 385 | 30.604% |
| 6 | High-Value Sessions | 1,497 | 991 | 66.199% |

## 4. Test results

- Public workspace: `python -m pytest -q` → **182 passed** after the
  landing-page redesign (181 before the landing CTA test was added).
  - preprocessing 52, segmentation 30, analytics 25, artifacts 9, UI 50,
    demo/UCI 16.
- Clean-environment copy: fresh venv, `requirements.txt` + pytest installed,
  artifacts rebuilt, `scripts/verify_reproduction.py` → **27/27 PASS**,
  `python -m pytest -q` → **182 passed**.
- All five pages render in AppTest; seven segments, presets, UCI example
  sessions, validation errors, setup screens, and no-retraining guards pass.

## 5. Screenshots generated

Fresh captures from the redesigned public app at desktop 1600×1000
(spot-checked at 1440×900 and 768×1024) and mobile 390×844, plus the
empty-artifacts setup screen:

`landing`, `overview-dashboard`, `segments-explorer`, `segments-scorecard`,
`behaviour-analysis`, `behaviour-distributions`, `session-explorer-empty`,
`session-explorer-form`, `session-explorer-result`, `methodology`,
`setup-required`, `mobile-overview`, `mobile-segments`, `mobile-behaviour`,
`mobile-session`, `mobile-methodology` (all under `docs/screenshots/`).

README image references point to these new files. Spot checks show UCI
values (12,330 sessions, 15.5%, segment 6 at 66.2%, diagnostic best k=3).

## 6. Licensing and attribution

- **VisitorLens original code:** MIT (`LICENSE`). The file applies only to
  original project code.
- **UCI dataset:** CC BY 4.0 with DOI/citation/link and change indication
  (`data/demo/uci_online_shoppers/LICENSE`, folder README,
  `THIRD_PARTY_NOTICES.md`). CSV unmodified; `demo_sessions.json` is a
  derived rounded selection.
- **Fonts:** Inter and Sora under SIL OFL 1.1; full licence texts included
  in `assets/fonts/`.
- **Software dependencies:** retained under their own licences (see
  `THIRD_PARTY_NOTICES.md`); not vendored except fonts/data noted above.
- The MIT licence explicitly does not replace UCI CC BY 4.0, font OFL, or
  third-party software licences.

## 7. Git repository status

- Fresh repository initialized in `VisitorLens-public-release` (original
  history not copied).
- Files staged with `git add -A` and inspected via `git status` /
  `git ls-files`.
- `git remote -v` is empty: **no remote added, no push, no deploy**.
- `.gitignore` protects secrets/env/caches only; public UCI data/artifacts
  are intentionally trackable. Restricted competition files do not exist
  in the tree, so readiness does not rely on ignore rules.

## 8. Remaining issues

- None blocking for a public UCI-demo GitHub repository.
- Non-blocking hygiene: create the initial local commit when ready; any
  remote/push should be a separate explicit action.
- Joblib artifacts are included for immediate demo use and documented as
  trusted-local/rebuildable pickle payloads in `models/README.md`.

## 9. Readiness

**READY for GitHub** as a public UCI demo repository.

Do not add competition data, the competition notebook, competition-fitted
artifacts, or competition-derived screenshots/statistics to this tree.

## 10. Post-release update — published and live

The pre-push audit above is retained as the release snapshot. After it:

- The public repository was published at
  <https://github.com/Jaideep-Thiruveedhi/VisitorLens> on `main`
  (commits `4da6e80` and `41fc926`).
- Live demo deployed from `main` on Render's free web-service tier:
  <https://visitorlens-demo.onrender.com>. Health endpoint
  `/_stcore/health` returns `ok`; browser verification loaded Landing,
  Overview, Segment Explorer, and Methodology without console/page errors.
- Final UI QA pass removed remaining old-palette literals, fixed clipped
  silhouette/inertia chart ranges and the silhouette-best annotation
  (moved to diagnostic k=3), refreshed all 16 screenshots from page tops,
  and kept **182 tests passing**.
- The original workspace was not modified, overwritten, or deleted.
