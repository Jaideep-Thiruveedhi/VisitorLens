# VisitorLens public release — TODO

Last updated: 2026-12-25

## Done

- [x] Create separate `VisitorLens-public-release` workspace without original Git history.
- [x] Exclude competition notebook, official competition dataset, fitted competition artifacts, competition-derived statistics, and competition screenshots.
- [x] Verify UCI dataset 468 attribution, CC BY 4.0 licence, SHA-256, schema, 12,330 sessions, and 1,908 buyers.
- [x] Build independent UCI artifacts with seven-column `log1p`, `StandardScaler`, and `KMeans(k=7, n_init=10, random_state=42)`.
- [x] Record UCI diagnostics honestly (silhouette-best k=3; public demo fixes k=7).
- [x] Adapt Overview, Segment Explorer, Behaviour Analysis, Session Explorer, and Methodology to UCI profiles/copy.
- [x] Capture fresh desktop, mobile, Session Explorer result, and setup screenshots.
- [x] Prepare `README.md`, root MIT `LICENSE`, `THIRD_PARTY_NOTICES.md`, methodology, provenance, verified results, and models README.
- [x] Add Inter/Sora OFL licence texts.
- [x] Run public suite: **182 passed** (181 before the landing CTA test).
- [x] Run clean-environment rebuild/verification/tests: **27/27 PASS**, **181 passed**.
- [x] Initialize fresh local Git repository with no remote.

## Done: UI/UX redesign

- [x] Browser audit before changes at 1600×1000, 1440×900, 768×1024, 390×844.
- [x] Add Landing product entry with Explore Dashboard / Explore Segments CTAs.
- [x] Add consistent VisitorLens top bar + Public Demo badge; restrain gradients.
- [x] Regroup Behaviour Analysis and correct UCI insight copy.
- [x] Recapture screenshots (including `landing.png`); update README.
- [x] Write `UI_REDESIGN_REPORT.md`; verify no horizontal overflow and 182 tests pass.
- [x] Preserve ML pipeline/artifacts/statistics unchanged.

## Before any future push (separate approval required)

- [ ] Review `git status` / staged file list one final time.
- [ ] Create the initial local commit if desired.
- [ ] Add a remote and push only under a separate explicit instruction.
