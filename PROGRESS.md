# VisitorLens public release — Progress

Last updated: 2026-12-25
Status: Public UCI demo prepared in a separate workspace. Original workspace untouched.

## Summary

This repository is an independently prepared public version of VisitorLens.
It is fitted solely on the UCI Online Shoppers Purchasing Intention Dataset
(dataset 468, CC BY 4.0) under the label:

**Public Demo — UCI Online Shoppers Purchasing Intention Dataset**

No competition notebook, official competition dataset, competition-fitted
artifacts, competition-derived aggregate statistics, or competition
screenshots are included.

## Completed

- Created a clean copy in `VisitorLens-public-release` without copying the
  original Git history or restricted files.
- Verified the UCI CSV: SHA-256
  `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`,
  12,330 × 18, 1,908 buyers, 15.4745% observed purchase rate.
- Adapted preprocessing for the UCI schema (no `id`; boolean `Revenue`
  normalised to 0/1).
- Built independent public artifacts in `models/public_demo/` using
  seven-column `log1p` → `StandardScaler` →
  `KMeans(k=7, n_init=10, random_state=42)`.
- Recomputed diagnostics honestly: silhouette-best diagnostic k=3, while
  the public demo fixes k=7 by specification.
- Adapted all five Streamlit pages to UCI labels/profiles/copy.
- Recaptured fresh desktop/mobile/setup screenshots from the public app.
- Wrote public `README.md`, `THIRD_PARTY_NOTICES.md`, methodology,
  provenance, verified results, models README, and root MIT `LICENSE`.
- Added Inter/Sora OFL licence texts under `assets/fonts/`.
- Ran the public test suite: **182 passed** (181 before the landing CTA test).
- Ran a clean-environment copy: fresh venv install, artifact rebuild,
  reproduction **27/27 PASS**, tests **181 passed**.
- Initialized a fresh local Git repository; no remote added and nothing pushed.

## Public model headline

- Segments ordered by ascending observed UCI purchase rate.
- `raw_to_segment = [4, 1, 0, 3, 6, 2, 5]`
- `segment_to_raw = [2, 1, 5, 3, 0, 6, 4]`
- Selected k=7 inertia: 34126.33141930567; sampled silhouette: 0.3585.

## UI/UX redesign (2026-12-25)

- Audited the app in a real browser at 1600×1000, 1440×900, 768×1024, and
  390×844 before changing code; no horizontal overflow was found.
- Added a product Landing page as the default entry screen with
  “Understand Every Visit. Discover What Drives Conversion.”, Public Demo
  badge, **Explore Dashboard** / **Explore Segments** CTAs, KPI strip,
  feature highlights, how-it-works, and UCI dataset panel.
- Added a consistent `VisitorLens / <section>` top bar with Public Demo
  badge to analytics/setup headers; renamed the sidebar snapshot to
  “Public demo snapshot”.
- Restrained background gradients/KPI halo so purple is an accent; added
  landing/feature responsive CSS. Segment colours remain data encoding.
- Regrouped Behaviour Analysis into Engagement/Browsing depth, Session
  quality (distribution/skew + exit friction), Page value, and Visitor
  behaviour; corrected insight copy to match UCI profiles.
- Recaptured fresh screenshots including `landing.png`; updated README.
- Full suite after redesign: **182 passed**. ML pipeline, dataset,
  artifacts, assignments, and statistics unchanged. See
  `UI_REDESIGN_REPORT.md`.

## Remaining

- Review the staged public tree and create the first local commit if desired.
- No remote/push/deploy has been performed.
