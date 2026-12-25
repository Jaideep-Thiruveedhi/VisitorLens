# UI redesign report

Date: 2026-12-25  
Scope: presentation only. The UCI dataset, preprocessing, KMeans model,
artifacts, cluster assignments, mappings, and verified statistics were not
changed.

## Before: audit findings

Before screenshots were captured at 1600×1000, 1440×900, 768×1024, and
390×844. The app was functional and had no horizontal overflow, but it read
as a technical demo because:

- It opened directly on the Overview dashboard with a technical subtitle
  and dense metadata chips; there was no product entry experience.
- The sidebar snapshot emphasised build metadata ("Frozen snapshot",
  artifacts-built date) over product context.
- Purple gradients and multicolour accents were used throughout, including
  non-data chrome, so the palette competed with the segment colours.
- Page headers duplicated eyebrow/topbar-style labelling and had limited
  breathing room.
- Behaviour Analysis grouped charts loosely, and some insight copy still
  described the segments in generic/legacy terms rather than the fitted UCI
  profiles.
- Mobile captures were usable, but navigation depended on the Streamlit
  sidebar overlay with no product landing route.

## What changed

### Product entry (new Landing page)

- Added a Landing page as the default first screen:
  “Understand Every Visit. Discover What Drives Conversion.”
- Primary CTA **Explore Dashboard** and secondary CTA **Explore Segments**
  (working Streamlit `on_click` navigation callbacks).
- Public Demo badge, UCI dataset 468 / CC BY 4.0 badge, KPI strip, four
  feature highlights, “how it works”, dataset panel, and a descriptive-only
  callout. No fabricated customers, testimonials, or business claims.

### Shared product shell

- Added a consistent top bar to analytics/setup page headers:
  `VisitorLens / <section>` plus a **Public Demo** badge.
- Removed the duplicated eyebrow line from page headers.
- Renamed the sidebar snapshot to “Public demo snapshot” with UCI-session
  wording and clearer public-demo footer copy.
- Restrained background gradients and neutralised the KPI dot halo so
  the accent is used sparingly; segment colours remain reserved for segment
  data encoding.
- Locked palette (chosen from four previews): **Midnight Blue / Black /
  Hot Magenta** — midnight surfaces (`#050816`/`#0B1026`), blue secondary
  (`#7AA2FF`), hot-magenta primary/CTA and high-segment colours
  (`#FF2FB3`/`#F72585`). Screenshots were recaptured in this palette.
- Final UI QA purge: removed the remaining pre-palette literals from
  `ui/charts.py`, `ui/theme.py`, `ui/components.py`,
  `ui/views/landing.py`, and `ui/views/overview.py`; chart accents and KPI
  dots now use the shared palette constants.
- Fixed the k-diagnostics charts: the silhouette chart y-range now covers
  the full sampled range (peak 0.3677 at k=3) instead of clipping at 0.335,
  its “Best silhouette” annotation now marks the diagnostic peak k=3 rather
  than selected k=7, and the inertia-drop chart uses a dynamic y-range.
- Recaptured all desktop/mobile screenshots with the main scroll container
  reset to the top, restoring page headers in `behaviour-analysis.png`,
  `methodology.png`, and the mobile views.

### Page polish

- **Overview:** clearer source subtitle, honest k=7 vs diagnostic-best-k=3
  KPI detail, product top bar; data/charts unchanged.
- **Segment Explorer:** benefits from the shared shell/top bar and existing
  evidence-based UCI descriptions.
- **Behaviour Analysis:** regrouped section kickers into
  Engagement/Browsing depth, Session quality (distribution & skew; exit
  friction), Page value, and Visitor behaviour. Corrected insight copy to
  match UCI profiles (for example: median PageValues are zero in five of
  seven segments; the largest group is Light Product Browsers; segment 1 is
  the SpecialDay-tilted group).
- **Session Explorer:** unchanged logic/validation; benefits from restrained
  theme, top bar, and clearer landing-route context. Observed rates remain
  explicitly descriptive, never individual predictions.
- **Methodology:** unchanged numbers; presented through the consistent
  product shell.

### Responsive behaviour

- Added landing/feature-grid responsive rules (4 → 2 → 1 columns) and
  small-screen top-bar tightening.
- Verified at 1600×1000, 1440×900, 768×1024, and 390×844: no horizontal
  overflow (`scrollWidth == clientWidth`) on Landing or the five analytics
  pages; desktop remains primary, mobile forms/charts remain usable with
  the collapsible Streamlit sidebar.

## Verification

- Browser: fresh desktop/mobile/setup screenshots recaptured in
  `docs/screenshots/` (including new `landing.png`); zero console/page
  errors on the desktop capture pass. The final palette-cleanup pass
  refreshed all 16 screenshots from the top of each page.
- Live deployment: <https://visitorlens-demo.onrender.com> (Render free
  web service, built from `main`); browser-verified Landing → Overview →
  Segment Explorer → Methodology with no console or page errors.
- Tests: `python -m pytest -q` → **182 passed** (added one landing CTA
  navigation test and extended the k-diagnostics chart assertions; the
  prior 181-test suite remains green).
- ML untouched: no changes to dataset, preprocessing, segmentation,
  artifacts, assignments, or verified statistics.

## Remaining limitations (Streamlit)

- Navigation is still Streamlit's sidebar radio (polished, not a custom
  top-nav web app); a true SaaS frontend would require a framework rewrite,
  explicitly out of scope here.
- Landing CTAs navigate via callbacks rather than URL routes.
- Some Streamlit DOM selectors remain necessary for card/button polish;
  they are centralised in `ui/theme.py` and covered by AppTest/browser QA.
- Segment colours are intentionally categorical and therefore colourful in
  data charts; chrome/accents around them were calmed instead.
