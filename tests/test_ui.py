"""Tests for the VisitorLens Stage 2 UI layer (formatting, charts, Streamlit app).

Integration tests that depend on the private artifacts skip cleanly when the
artifacts are absent. App-level tests use Streamlit's ``AppTest`` harness and
never fit an estimator.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import pytest

from src.artifacts import ArtifactError, load_artifact_bundle
from src.config import ARTIFACT_FILENAMES, K_CLUSTERS, NUMERIC_FEATURES, SEGMENT_LABELS
from src.preprocessing import ValidationError
from ui import charts, components, content
from ui.data import (
    SESSION_PRESETS,
    AppData,
    build_app_data,
    category_share,
    clear_app_caches,
    feature_input_rule,
    overall_category_share,
    overall_mean,
    overall_median,
    peak_silhouette,
    preset_session,
    segment_by_id,
    transform_trace,
)
from ui.formatting import (
    METRIC_META,
    chart_scale_value,
    fmt_duration,
    fmt_input_value,
    fmt_int,
    fmt_metric,
    fmt_number,
    fmt_pct,
    fmt_ratio,
    fmt_timestamp,
    metric_axis_title,
)
from ui.theme import (
    ACCENT,
    CATEGORY_COLORS,
    MEAN_COLOR,
    MEDIAN_COLOR,
    SEGMENT_COLORS,
    build_css,
    segment_color,
)
from ui.views import session as session_view

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"
MODELS_DIR = PROJECT_ROOT / "models" / "public_demo"


def app_data_fixture_from_bundle(bundle: Any) -> AppData:
    return build_app_data(bundle)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def app_data(public_bundle: Any) -> AppData:
    return build_app_data(public_bundle)


def _run_app(**kwargs: Any) -> Any:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_PATH), default_timeout=90)
    at.run()
    return at


def _html_text(at: Any) -> str:
    return "\n".join(str(element.value) for element in at.get("html"))


def _page_html(at: Any, page: str) -> str:
    at.radio(key="vl_nav").set_value(page).run()
    return _html_text(at)


# ---------------------------------------------------------------------------
# Formatting helpers (pure)
# ---------------------------------------------------------------------------
class TestFormatting:
    def test_counts_and_numbers(self) -> None:
        assert fmt_int(12330) == "12,330"
        assert fmt_int(1908.4) == "1,908"
        assert fmt_int(None) == "—"
        assert fmt_int(float("nan")) == "—"
        assert fmt_number(2.5, 1) == "2.5"
        assert fmt_number(3.0) == "3"
        assert fmt_number(1234.56, 1) == "1,234.6"

    def test_percentages_and_ratios(self) -> None:
        assert fmt_pct(0.154745) == "15.5%"
        assert fmt_pct(0.66199, 2) == "66.20%"
        assert fmt_pct(None) == "—"
        assert fmt_ratio(4.2803) == "4.28×"
        assert fmt_ratio(1.0) == "1.00×"

    def test_durations(self) -> None:
        assert fmt_duration(0) == "0 s"
        assert fmt_duration(45.0) == "45 s"
        assert fmt_duration(45.5) == "45.5 s"
        assert fmt_duration(90) == "1m 30s"
        assert fmt_duration(3900) == "1h 05m"
        assert fmt_duration(None) == "—"

    def test_metric_formatting_follows_kind(self) -> None:
        assert fmt_metric("BounceRates", 0.0224) == "2.2%"
        assert fmt_metric("ProductRelated_Duration", 600.0) == "10m 00s"
        assert fmt_metric("PageValues", 34.98) == "34.98"
        assert fmt_metric("ProductRelated", 31.695) == "31.7"
        assert fmt_metric("SpecialDay", 0.0607) == "0.06"
        assert fmt_input_value("BounceRates", 0.031) == "3.10%"
        assert fmt_input_value("SpecialDay", 0.3) == "0.3"
        assert fmt_input_value("Administrative", 2.0) == "2"

    def test_chart_scaling_and_axis_titles(self) -> None:
        assert chart_scale_value("BounceRates", 0.05) == pytest.approx(5.0)
        assert chart_scale_value("ProductRelated_Duration", 600.0) == pytest.approx(10.0)
        assert chart_scale_value("PageValues", 7.5) == pytest.approx(7.5)
        assert chart_scale_value("BounceRates", None) == 0.0
        assert "(%)" in metric_axis_title("ExitRates")
        assert "(minutes)" in metric_axis_title("Administrative_Duration")
        assert "(pages)" in metric_axis_title("ProductRelated")
        assert "(0–1)" in metric_axis_title("SpecialDay")

    def test_metric_meta_covers_numeric_features(self) -> None:
        assert tuple(METRIC_META) == NUMERIC_FEATURES
        for meta in METRIC_META.values():
            assert meta["label"] and meta["short"] and meta["option"] and meta["description"]
        log1p = [name for name, meta in METRIC_META.items() if meta["log1p"]]
        assert len(log1p) == 7

    def test_timestamp_formatting(self) -> None:
        assert fmt_timestamp("2026-12-24T12:49:14+00:00") == "24 Dec 2026 · 12:49 UTC"
        assert fmt_timestamp("") == "—"


# ---------------------------------------------------------------------------
# Content, theme and components (pure)
# ---------------------------------------------------------------------------
class TestContentAndTheme:
    def test_page_definitions(self) -> None:
        assert content.PAGE_KEYS == (
            "Landing",
            "Overview",
            "Segment Explorer",
            "Behaviour Analysis",
            "Session Explorer",
            "Methodology",
        )
        assert [page["title"] for page in content.PAGE_DEFINITIONS] == [
            "Understand Every Visit. Discover What Drives Conversion.",
            "The behavioural landscape",
            "Inside each behavioural segment",
            "What separates the segments",
            "Where does a session sit?",
            "How VisitorLens works",
        ]
        for page in content.PAGE_DEFINITIONS:
            assert page["kicker"] and page["nav_note"]
            assert content.PAGE_BY_SLUG[page["slug"]] is page
            assert content.PAGE_BY_KEY[page["key"]] is page

    def test_segment_labels_and_colours_are_fixed(self) -> None:
        assert tuple(SEGMENT_LABELS.values()) == (
            "Bounce-Heavy Brief Sessions",
            "Special-Day Browsers",
            "Light Product Browsers",
            "Admin-Focused Product Browsers",
            "Informational Browsers",
            "Deep Engaged Browsers",
            "High-Value Sessions",
        )
        assert list(SEGMENT_LABELS) == list(range(7))
        assert set(SEGMENT_COLORS) == set(range(K_CLUSTERS))
        assert len(set(SEGMENT_COLORS.values())) == K_CLUSTERS
        assert segment_color(5) == "#F72585"
        assert segment_color(99) == ACCENT

    def test_segment_tags_cover_all_segments_without_overclaiming(self) -> None:
        assert set(content.SEGMENT_TAGS) == set(range(K_CLUSTERS))
        for sid, tags in content.SEGMENT_TAGS.items():
            assert len(tags) == 2
            joined = " ".join(tags).lower()
            assert "funnel" not in joined and "persona" not in joined
        assert "Highest PageValues" in content.SEGMENT_TAGS[6]

    def test_segment_descriptions_are_evidence_based(self, app_data: AppData) -> None:
        for segment in app_data.segments:
            text = content.segment_description(segment, app_data.overall)
            assert len(text) > 80
            assert fmt_pct(segment.purchase_rate) in text
            assert "persona" not in text.lower() and "funnel" not in text.lower()
        description = content.segment_description(app_data.segments[6], app_data.overall)
        assert "not a probability" in description
        assert "36.19" in description
        assert "median 25.00" in description
        assert "34.98" not in description
        assert content.segment_tags(app_data.segments[3]) == content.SEGMENT_TAGS[3]

    def test_theme_css_includes_fonts_and_key_classes(self) -> None:
        css = build_css()
        assert "@font-face" in css
        assert "Inter-latin.woff2" in css or "font/woff2" in css
        for cls in (
            ".vl-brand",
            ".vl-kpi-grid",
            ".vl-result-hero",
            ".vl-stepper",
            ".vl-form-section",
            ".vl-callout.is-warning",
            ".vl-callout.is-danger",
            ".vl-table tr.is-selected",
        ):
            assert cls in css
        assert "stToolbar" in css and "display: none" in css

    def test_component_helpers_escape_and_render(self) -> None:
        assert components.esc('<script>"x"</script>') == "&lt;script&gt;&quot;x&quot;&lt;/script&gt;"
        header = components.page_header("Kick", "Title", "Sub", chips=[{"html": "<b>1</b>", "tone": "is-mint"}])
        assert header is None  # writes via st.html in bare mode

        callout = components.callout("Label", "<strong>Body</strong>", tone="is-warning", icon="!")
        assert "vl-callout is-warning" in callout
        assert "vl-callout-label" in callout

        table = components.html_table(
            ["A", "B"], [["1", "2"], ["3", "4"]], aligns=["l", "r"], row_classes=["is-selected", "is-total"], note="n"
        )
        assert 'class="num"' in table
        assert '<tr class="is-selected">' in table
        assert '<tr class="is-total">' in table
        assert "vl-table-note" in table

        mixed = components.mix_bars(
            [
                {"label": "A", "share": 0.6, "sessions": 60, "color": "#111111"},
                {"label": "B", "share": 0.4, "sessions": 40, "color": "#222222"},
            ],
            [("Fact", "Value")],
            two_col=True,
        )
        assert "width:60.00%" in mixed
        assert "vl-mix-legend is-two-col" in mixed
        assert "60 sessions" in mixed
        assert "Fact" in mixed

        legend = components.swatch_legend([{"label": "X", "color": "#ABCDEF"}])
        assert "--sw:#ABCDEF" in legend

        badge = components.segment_badge("Bounce-Heavy Brief Sessions", "#8B84A8", 0)
        assert "vl-seg-id" in badge and "Bounce-Heavy Brief Sessions" in badge


# ---------------------------------------------------------------------------
# Data layer reconciliation
# ---------------------------------------------------------------------------
class TestAppData:
    def test_summary_reconciles_with_verified_metadata(self, app_data: AppData) -> None:
        summary = app_data.summary
        assert summary["sessions"] == 12330
        assert summary["buyers"] == 1908
        assert summary["purchase_rate"] == pytest.approx(1908 / 12330)
        assert fmt_pct(summary["purchase_rate"]) == "15.5%"
        assert len(app_data.segments) == 7
        assert app_data.bundle.metadata["dataset"]["sha256"] == (
            "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9"
        )
        assert app_data.models_dir is not None

    def test_segments_are_ordered_by_observed_purchase_rate(self, app_data: AppData) -> None:
        rates = [segment.purchase_rate for segment in app_data.segments]
        assert rates == sorted(rates)
        assert [segment.segment_id for segment in app_data.segments] == list(range(7))
        assert [segment.label for segment in app_data.segments] == list(SEGMENT_LABELS.values())
        assert sum(segment.sessions for segment in app_data.segments) == 12330
        assert sum(segment.buyers for segment in app_data.segments) == 1908
        assert sum(segment.share for segment in app_data.segments) == pytest.approx(1.0)
        high_value = segment_by_id(app_data, 6)
        assert high_value.sessions == 1497
        assert high_value.buyers == 991
        assert fmt_pct(high_value.purchase_rate) == "66.2%"
        bouncers = segment_by_id(app_data, 0)
        assert bouncers.buyers == 3
        assert fmt_pct(bouncers.purchase_rate) == "0.4%"

    def test_raw_cluster_mapping_is_invertible(self, app_data: AppData) -> None:
        assert list(app_data.bundle.segment_to_raw) == [2, 1, 5, 3, 0, 6, 4]
        assert list(app_data.bundle.raw_to_segment) == [4, 1, 0, 3, 6, 2, 5]
        for segment in app_data.segments:
            assert app_data.bundle.raw_to_segment[segment.raw_cluster] == segment.segment_id

    def test_peak_silhouette_is_diagnostic_k3_while_selected_k_is_7(self, app_data: AppData) -> None:
        best_k, best_value = peak_silhouette(app_data)
        assert best_k == 3
        assert best_value == pytest.approx(0.3677, abs=1e-4)
        assert app_data.bundle.diagnostics["selected_k"] == 7
        assert app_data.bundle.diagnostics["silhouette_best_k"] == 3

    def test_profile_lookup_helpers(self, app_data: AppData) -> None:
        assert overall_mean(app_data, "ProductRelated") == pytest.approx(31.7315, abs=1e-3)
        assert overall_median(app_data, "ProductRelated") == 18.0
        engaged = segment_by_id(app_data, 5)
        assert category_share(engaged, "VisitorType", "New_Visitor") == pytest.approx(0.0628, abs=5e-4)
        assert overall_category_share(app_data, "VisitorType", "New_Visitor") == pytest.approx(0.1374, abs=5e-4)
        assert segment_by_id(app_data, 3).label == "Admin-Focused Product Browsers"
        with pytest.raises(ValueError):
            segment_by_id(app_data, 9)

    def test_feature_input_rules_come_from_schema(self, app_data: AppData) -> None:
        assert feature_input_rule(app_data, "Administrative") == "integer ≥ 0"
        assert feature_input_rule(app_data, "ProductRelated") == "integer ≥ 0"
        assert feature_input_rule(app_data, "PageValues") == "number ≥ 0"
        assert feature_input_rule(app_data, "BounceRates") == "number in [0, 1]"
        assert feature_input_rule(app_data, "SpecialDay") == "number in [0, 1]"

    def test_presets_are_valid_and_round_trip_to_expected_segments(self, app_data: AppData) -> None:
        from src.preprocessing import validate_session_input
        from src.segmentation import assign_session

        assert len(SESSION_PRESETS) == 5
        overall = preset_session(app_data, None)
        assert set(overall) == set(NUMERIC_FEATURES)
        assert overall["ProductRelated"] == 18
        # Every preset passes strict validation and lands in the segment it was drawn from.
        for preset in SESSION_PRESETS:
            values = preset_session(app_data, preset["segment_id"])
            normalized = validate_session_input(values)
            assignment = assign_session(normalized, app_data.bundle)
            if preset["segment_id"] is not None:
                assert assignment.segment_id == preset["segment_id"]
                assert assignment.runner_up_segment != assignment.segment_id
            else:
                assert assignment.segment_id in range(7)
            assert 0.0 <= assignment.relative_margin < 1.0

    def test_transform_trace_matches_saved_preprocessing(self, app_data: AppData) -> None:
        values = preset_session(app_data, 6)
        rows = transform_trace(values, app_data.bundle)
        assert [row["feature"] for row in rows] == list(NUMERIC_FEATURES)
        trace = {row["feature"]: row for row in rows}
        assert trace["ProductRelated"]["transform"] == "log1p"
        assert trace["BounceRates"]["transform"] == "passthrough"
        assert trace["SpecialDay"]["transform"] == "passthrough"
        assert float(trace["PageValues"]["after"].replace(",", "")) == pytest.approx(
            float(pd.Series([values["PageValues"]]).map(lambda v: __import__("math").log1p(v))[0]), abs=1e-4
        )
        assert trace["BounceRates"]["scaled"].startswith(("+", "-"))

    def test_missing_artifacts_raise_artifact_error(self, tmp_path: Path) -> None:
        with pytest.raises(ArtifactError):
            load_artifact_bundle(tmp_path / "does-not-exist")
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(ArtifactError):
            load_artifact_bundle(empty)
        with pytest.raises(TypeError):
            build_app_data(object())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------
class TestCharts:
    def test_all_charts_are_plotly_figures_with_transparent_background(self, app_data: AppData) -> None:
        figures: list[go.Figure] = [
            charts.segment_distribution_donut(app_data),
            charts.purchase_rate_bars(app_data),
            charts.share_vs_buyer_dumbbell(app_data),
            charts.segment_metric_bars(app_data, "PageValues", "mean"),
            charts.segment_metric_bars(app_data, "BounceRates", "median"),
            charts.value_rate_scatter(app_data),
            charts.mean_median_dumbbell(app_data, "ProductRelated_Duration"),
            charts.stacked_pages(app_data),
            charts.stacked_time(app_data),
            charts.bounce_exit_scatter(app_data),
            charts.visitor_type_mix(app_data),
            charts.silhouette_chart(app_data),
            charts.inertia_drop_chart(app_data),
        ]
        for feature in NUMERIC_FEATURES:
            figures.append(charts.quantile_distribution(app_data, feature))
            figures.append(charts.mean_median_dumbbell(app_data, feature))
        for segment in app_data.segments:
            figures.append(charts.fingerprint_vs_overall(app_data, segment))
        for figure in figures:
            assert isinstance(figure, go.Figure)
            assert figure.layout.paper_bgcolor == "rgba(0, 0, 0, 0)"
            assert figure.layout.plot_bgcolor == "rgba(0, 0, 0, 0)"
            assert len(figure.to_json()) > 200
        with pytest.raises(ValueError):
            charts.segment_metric_bars(app_data, "PageValues", "max")

    def test_donut_slices_reconcile_with_segment_sizes(self, app_data: AppData) -> None:
        fig = charts.segment_distribution_donut(app_data)
        pie = fig.data[0]
        assert list(pie.values) == [segment.sessions for segment in app_data.segments]
        assert sum(pie.values) == 12330
        assert pie.hole == 0.67
        assert pie.showlegend is False
        center = fig.layout.annotations[0].text
        assert center == "12,330"
        assert "TRAINING SESSIONS" in fig.layout.annotations[1].text

    def test_purchase_rate_bars_match_segment_rates(self, app_data: AppData) -> None:
        fig = charts.purchase_rate_bars(app_data)
        bar = fig.data[0]
        assert bar.orientation == "h"
        assert list(bar.y) == [f"{s.segment_id} · {s.label}" for s in app_data.segments]
        assert list(bar.x) == pytest.approx([s.purchase_rate * 100 for s in app_data.segments])
        assert list(bar.text)[-1] == "66.2%"
        assert list(bar.text)[0] == "0.4%"
        assert bar.y[0].startswith("0 · Bounce-Heavy") and bar.y[-1].startswith("6 · High-Value")
        assert "Overall 15.5%" in fig.layout.annotations[0].text
        assert tuple(bar.marker.color) == tuple(SEGMENT_COLORS[sid] for sid in range(7))

    def test_segment_metric_bars_switch_statistic(self, app_data: AppData) -> None:
        mean_fig = charts.segment_metric_bars(app_data, "ProductRelated_Duration", "mean")
        median_fig = charts.segment_metric_bars(app_data, "ProductRelated_Duration", "median")
        assert list(mean_fig.data[0].x) == pytest.approx(
            [s.numeric["ProductRelated_Duration"]["mean"] / 60.0 for s in app_data.segments]
        )
        assert list(median_fig.data[0].x) == pytest.approx(
            [s.numeric["ProductRelated_Duration"]["median"] / 60.0 for s in app_data.segments]
        )
        rate_fig = charts.segment_metric_bars(app_data, "BounceRates", "mean")
        assert rate_fig.layout.xaxis.ticksuffix == "%"
        assert list(rate_fig.data[0].x) == pytest.approx(
            [s.numeric["BounceRates"]["mean"] * 100 for s in app_data.segments]
        )
        assert "Overall mean 2.2%" in rate_fig.layout.annotations[0].text

    def test_value_and_rate_scatter(self, app_data: AppData) -> None:
        fig = charts.value_rate_scatter(app_data)
        scatter = fig.data[0]
        assert list(scatter.x) == pytest.approx(
            [s.numeric["PageValues"]["mean"] for s in app_data.segments]
        )
        assert list(scatter.y) == pytest.approx([s.purchase_rate * 100 for s in app_data.segments])
        assert list(scatter.text) == [str(sid) for sid in range(7)]
        assert fig.layout.xaxis.type == "log"

    def test_quantile_distribution_uses_saved_quantiles(self, app_data: AppData) -> None:
        fig = charts.quantile_distribution(app_data, "ProductRelated_Duration")
        # trace 0: q10-q90 whisker line, 1: IQR bar, 2: median dot, 3: mean diamond
        assert len(fig.data) == 4
        high_value = app_data.segments[6].numeric["ProductRelated_Duration"]
        bars = fig.data[1]
        assert bars.orientation == "h"
        assert list(bars.y) == [f"{s.segment_id} · {s.label}" for s in app_data.segments]
        assert list(bars.base) == pytest.approx(
            [s.numeric["ProductRelated_Duration"]["q25"] / 60.0 for s in app_data.segments]
        )
        assert (bars.base[-1] + bars.x[-1]) == pytest.approx(high_value["q75"] / 60.0)
        assert list(fig.data[2].x)[-1] == pytest.approx(high_value["median"] / 60.0)
        assert list(fig.data[3].x)[-1] == pytest.approx(high_value["mean"] / 60.0)
        assert fig.data[2].marker.color == MEDIAN_COLOR
        assert fig.data[3].marker.color == MEAN_COLOR
        assert fig.data[3].marker.symbol == "diamond"
        assert tuple(fig.data[1].marker.color) == tuple(SEGMENT_COLORS[sid] for sid in range(7))
        whisker = fig.data[0]
        assert any(value is None for value in whisker.x)

        page_values = charts.quantile_distribution(app_data, "PageValues")
        assert list(page_values.data[2].x) == pytest.approx(
            [s.numeric["PageValues"]["median"] for s in app_data.segments]
        )
        assert page_values.data[2].x[6] == pytest.approx(25.0042, abs=1e-3)
        exit_fig = charts.quantile_distribution(app_data, "ExitRates")
        assert exit_fig.layout.xaxis.ticksuffix == "%"
        assert list(exit_fig.data[2].x)[0] == pytest.approx(20.00, abs=0.2)

    def test_mean_median_dumbbell(self, app_data: AppData) -> None:
        fig = charts.mean_median_dumbbell(app_data, "PageValues")
        assert len(fig.data) == 3
        assert [trace.name for trace in fig.data[1:]] == ["Median", "Mean"]
        assert list(fig.data[1].x) == pytest.approx(
            [s.numeric["PageValues"]["median"] for s in app_data.segments]
        )
        assert list(fig.data[2].x) == pytest.approx(
            [s.numeric["PageValues"]["mean"] for s in app_data.segments]
        )
        assert fig.layout.showlegend is True
        assert any(v is None for v in fig.data[0].x)

    def test_stacked_activity_charts(self, app_data: AppData) -> None:
        pages = charts.stacked_pages(app_data)
        assert len(pages.data) == 3
        assert [trace.name for trace in pages.data] == [
            "Product pages",
            "Administrative pages",
            "Informational pages",
        ]
        high_value = app_data.segments[6]
        total_pages = sum(
            high_value.numeric[f]["mean"]
            for f in ("ProductRelated", "Administrative", "Informational")
        )
        assert sum(float(trace.x[-1]) for trace in pages.data) == pytest.approx(total_pages)
        assert pages.layout.barmode == "stack"

        time = charts.stacked_time(app_data)
        assert len(time.data) == 3
        engaged = app_data.segments[5]
        total_minutes = sum(
            engaged.numeric[f]["mean"] / 60.0
            for f in (
                "ProductRelated_Duration",
                "Administrative_Duration",
                "Informational_Duration",
            )
        )
        assert sum(float(trace.x[5]) for trace in time.data) == pytest.approx(total_minutes)
        assert list(time.data[0].x)[5] == pytest.approx(
            engaged.numeric["ProductRelated_Duration"]["mean"] / 60.0
        )

    def test_bounce_exit_scatter(self, app_data: AppData) -> None:
        fig = charts.bounce_exit_scatter(app_data)
        assert len(fig.data) == 2  # diagonal + bubbles
        bubbles = fig.data[1]
        assert list(bubbles.x) == pytest.approx(
            [s.numeric["ExitRates"]["mean"] * 100 for s in app_data.segments]
        )
        assert list(bubbles.y) == pytest.approx(
            [s.numeric["BounceRates"]["mean"] * 100 for s in app_data.segments]
        )
        assert fig.layout.xaxis.type == "log" and fig.layout.yaxis.type == "log"
        assert fig.layout.xaxis.ticksuffix is None  # tick text carries the % sign

    def test_visitor_type_mix_sums_to_100_per_row(self, app_data: AppData) -> None:
        fig = charts.visitor_type_mix(app_data)
        assert len(fig.data) == 3
        assert [trace.name for trace in fig.data] == ["Returning visitor", "New visitor", "Other"]
        assert len(fig.data[0].y) == 8  # seven segments + overall benchmark
        assert fig.data[0].y[-1] == "Overall · benchmark"
        totals = [sum(float(trace.x[i]) for trace in fig.data) for i in range(8)]
        assert totals == pytest.approx([100.0] * 8, abs=1e-6)
        assert fig.layout.barmode == "stack"
        assert fig.data[1].marker.color == CATEGORY_COLORS["VisitorType"]["New_Visitor"]
        new_visitor_last_row = float(fig.data[1].x[-1])
        assert new_visitor_last_row == pytest.approx(13.7388, abs=0.05)

    def test_fingerprint_vs_overall(self, app_data: AppData) -> None:
        engaged = app_data.segments[5]
        fig = charts.fingerprint_vs_overall(app_data, engaged)
        bar = fig.data[0]
        assert len(bar.y) == 7
        ratios = {label: ratio for label, ratio in zip(bar.y, bar.x)}
        info_mean = engaged.numeric["Informational"]["mean"]
        info_overall = app_data.overall["numeric"]["Informational"]["mean"]
        assert ratios["Info pages"] == pytest.approx(info_mean / info_overall, abs=0.05)
        assert ratios["Info pages"] == pytest.approx(5.9022, abs=0.05)
        assert ratios["Product pages"] == pytest.approx(
            engaged.numeric["ProductRelated"]["mean"]
            / app_data.overall["numeric"]["ProductRelated"]["mean"],
            abs=0.02,
        )
        # Sorted ascending -> the largest ratio sits at the top (last in y).
        assert list(bar.x) == sorted(bar.x)
        assert bar.y[-1] == "Info pages"
        assert list(bar.x) == pytest.approx(list(bar.x)[::-1][::-1])
        assert bar.marker.color[-1] == SEGMENT_COLORS[5]
        assert fig.layout.annotations[0].text == "Overall = 1.0×"

    def test_k_diagnostics_charts_highlight_selected_k(self, app_data: AppData) -> None:
        silhouette = charts.silhouette_chart(app_data)
        assert list(silhouette.data[0].x) == list(range(2, 11))
        assert len(silhouette.data[0].y) == 9
        colors = list(silhouette.data[0].marker.color)
        assert colors[list(silhouette.data[0].x).index(7)] == ACCENT
        assert colors.count(ACCENT) == 1
        assert silhouette.data[0].y[5] == pytest.approx(0.35847, abs=1e-4)
        # Bars must not be clipped by a hard-coded y range, and the
        # silhouette-best annotation must mark the diagnostic peak (k=3),
        # not the selected k=7 bar.
        silhouette_max = max(float(value) for value in silhouette.data[0].y)
        assert float(silhouette.layout.yaxis.range[1]) >= silhouette_max
        peak_annotations = [a for a in silhouette.layout.annotations if a.text.startswith("Best silhouette")]
        assert len(peak_annotations) == 1
        assert peak_annotations[0].x == 3
        assert "k=3" in peak_annotations[0].text

        inertia = charts.inertia_drop_chart(app_data)
        assert list(inertia.data[0].x) == list(range(3, 11))
        assert len(inertia.data[0].y) == 8
        assert inertia.data[0].y[0] == pytest.approx(25.7686, abs=0.01)
        assert inertia.layout.yaxis.ticksuffix == "%"
        inertia_max = max(float(value) for value in inertia.data[0].y)
        assert float(inertia.layout.yaxis.range[1]) >= inertia_max

    def test_centroid_distance_bars_roles(self, app_data: AppData) -> None:
        from src.preprocessing import validate_session_input
        from src.segmentation import assign_session

        values = preset_session(app_data, 5)
        assignment = assign_session(validate_session_input(values), app_data.bundle)
        fig = charts.centroid_distance_bars(app_data, assignment)
        bar = fig.data[0]
        assert len(bar.y) == 7
        label_ids = [int(label.split(" · ", 1)[0]) for label in bar.y]
        assert sorted(label_ids) == list(range(7))
        roles = list(bar.customdata)
        nearest_rows = [i for i, row in enumerate(roles) if row[1] == "Nearest centroid"]
        runner_rows = [i for i, row in enumerate(roles) if row[1] == "Runner-up centroid"]
        assert len(nearest_rows) == 1 and len(runner_rows) == 1
        assert bar.x[nearest_rows[0]] == pytest.approx(assignment.closest_distance)
        assert bar.x[runner_rows[0]] == pytest.approx(assignment.runner_up_distance)
        # Descending sort means the nearest centroid is drawn at the top.
        assert list(bar.x) == sorted(bar.x, reverse=True)
        assert bar.y[nearest_rows[0]] == f"{assignment.segment_id} · {app_data.segments[assignment.segment_id].label}"


# ---------------------------------------------------------------------------
# Streamlit app (AppTest)
# ---------------------------------------------------------------------------
@pytest.fixture
def _clean_app_caches() -> Any:
    clear_app_caches()
    yield
    clear_app_caches()


@pytest.mark.usefixtures("_clean_app_caches")
class TestApp:
    def test_all_five_pages_render_without_exception(self, public_bundle: Any) -> None:
        at = _run_app()
        assert not at.exception
        assert at.radio(key="vl_nav").options == list(content.PAGE_KEYS)
        assert at.radio(key="vl_nav").value == "Landing"

        expected_plots = {
            "Overview": 3,
            "Segment Explorer": 2,
            "Behaviour Analysis": 7,
            "Session Explorer": 0,
            "Methodology": 2,
        }
        for page, plot_count in expected_plots.items():
            html = _page_html(at, page)
            assert not at.exception, page
            assert len(at.get("plotly_chart")) == plot_count, page
            assert content.PAGE_BY_KEY[page]["title"] in html
            assert 'class="vl-page-head"' in html

        overview_html = _page_html(at, "Overview")
        assert "Observed purchase rate" in overview_html
        assert "Total sessions" in overview_html
        assert "What stands out" in overview_html
        assert "not definitive customer personas" in overview_html
        assert "12,330" in overview_html and "1,908" in overview_html
        assert "Public demo snapshot" in _html_text(at)  # sidebar snapshot survives nav

    def test_landing_page_ctas_navigate_to_workspace(self, public_bundle: Any) -> None:
        at = _run_app()
        assert not at.exception
        assert at.radio(key="vl_nav").value == "Landing"
        html = _html_text(at)
        assert "Understand Every Visit" in html
        assert "Discover What Drives Conversion" in html
        assert "Public Demo" in html
        assert "UCI dataset 468" in html
        assert at.button(key="vl_landing_explore_dashboard") is not None
        assert at.button(key="vl_landing_explore_segments") is not None
        assert len(at.get("plotly_chart")) == 0

        at.button(key="vl_landing_explore_dashboard").click().run()
        assert not at.exception
        assert at.radio(key="vl_nav").value == "Overview"
        assert "The behavioural landscape" in _html_text(at)

        at.radio(key="vl_nav").set_value("Landing").run()
        at.button(key="vl_landing_explore_segments").click().run()
        assert not at.exception
        assert at.radio(key="vl_nav").value == "Segment Explorer"

    def test_segment_explorer_selection_and_metric_controls(self, public_bundle: Any) -> None:
        at = _run_app()
        html = _page_html(at, "Segment Explorer")
        assert "Deep Engaged Browsers" in html
        selected_radio = at.radio(key="vl_segment_choice")
        assert selected_radio.value == 5

        selected_radio.set_value(0).run()
        assert not at.exception
        html = _html_text(at)
        assert "Segment 0 · 6.7% of sessions" in html
        assert "Bounce-Heavy Brief Sessions" in html
        assert "Raw KMeans cluster <code>2</code> → ordered segment <code>0</code>" in html
        selected_rows = re.findall(r'<tr class="is-selected">(.*?)</tr>', html, flags=re.S)
        assert len(selected_rows) == 1
        assert "Bounce-Heavy Brief Sessions" in selected_rows[0]

        metric_select = at.selectbox(key="vl_segment_metric")
        assert metric_select.value == "PageValues"
        metric_select.set_value("BounceRates").run()
        assert not at.exception
        assert len(at.get("plotly_chart")) == 2
        html = _html_text(at)
        assert "Bounce rate · segment means" in html
        at.radio(key="vl_segment_stat").set_value("Median").run()
        assert not at.exception
        assert "Bounce rate · segment medians" in _html_text(at)

    def test_behaviour_analysis_focus_metric_selector(self, public_bundle: Any) -> None:
        at = _run_app()
        html = _page_html(at, "Behaviour Analysis")
        assert at.selectbox(key="vl_focus_metric").value == "ProductRelated_Duration"
        assert "Product browsing time — spread by segment" in html
        assert "Product browsing time — mean vs median" in html
        assert "What PageValues shows" in html
        assert "Two different leaving patterns" in html
        assert "What differs by visitor type" in html

        at.selectbox(key="vl_focus_metric").set_value("PageValues").run()
        assert not at.exception
        html = _html_text(at)
        assert "PageValues — spread by segment" in html
        assert "PageValues — mean vs median" in html
        assert len(at.get("plotly_chart")) == 7

    def test_methodology_renders_required_explanations(self, public_bundle: Any) -> None:
        at = _run_app()
        html = _page_html(at, "Methodology")
        for needle in (
            "Ten numeric behavioural inputs",
            "StandardScaler",
            "Why seven clusters?",
            "From raw clusters to segments 0–6",
            "Observed purchase rate is not a predicted probability",
            "Non-causal by design",
            "Frozen artifact summary",
            "Public Demo — UCI Online Shoppers Purchasing Intention Dataset",
            "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9",
            "exploratory behavioural segments, not definitive customer personas",
            "log1p",
        ):
            assert needle in html, needle
        assert "0.3677" in html and "0.3585" in html

    def test_session_explorer_presets_and_no_probability_claims(self, public_bundle: Any) -> None:
        at = _run_app()
        _page_html(at, "Session Explorer")
        assert not at.exception
        assert len(at.get("plotly_chart")) == 0
        assert len(at.number_input) == 10
        html = _html_text(at)
        assert "No session assigned yet" in html

        # Preset: Deep engaged median -> Deep Engaged Browsers, runner-up reported.
        at.button(key="vl_preset_engaged").click().run()
        assert not at.exception
        result = at.session_state["vl_session_result"]
        assignment = result["assignment"]
        assert assignment.segment_id == 5
        assert assignment.runner_up_segment in range(7)
        assert assignment.runner_up_segment != 5
        assert assignment.relative_margin == pytest.approx(
            1.0 - assignment.closest_distance / assignment.runner_up_distance
        )
        assert len(at.get("plotly_chart")) == 1
        html = _html_text(at)
        assert "Nearest segment &amp; runner-up" in html or "Nearest segment & runner-up" in html
        assert "Deep Engaged Browsers" in html
        assert "Frozen artifacts · no retraining" in html
        assert "Raw cluster 6" in html
        assert "not a predicted probability" in html
        assert "distance to each segment centroid" in html.lower()
        # The relative margin must be described with its exact definition:
        # gap / runner-up distance. Never say the runner-up is "farther than
        # the nearest centroid" (that would compare against the wrong base).
        assert "nearest centroid is" in html
        assert "closer than the runner-up" in html
        assert "farther than the nearest" not in html
        assert "runner-up centroid is" not in html

        # Every occurrence of "predicted (purchase) probability" must be negated.
        for match in re.finditer(r"predicted (?:purchase )?probability", html, flags=re.I):
            prefix = html[max(0, match.start() - 60) : match.start()].lower()
            assert re.search(r"\b(no|not|never|without)\b", prefix), prefix

        # Presets for all segments round-trip.
        expected = {"overall": {3}, "bouncer": {0}, "window": {3}, "engaged": {5}, "high_value": {6}}
        for key, allowed in expected.items():
            at.button(key=f"vl_preset_{key}").click().run()
            assert not at.exception, key
            result = at.session_state["vl_session_result"]
            assert result["assignment"].segment_id in allowed, key
            if key == "high_value":
                assert result["assignment"].segment_id == 6
                assert result["assignment"].runner_up_segment != 6

    def test_session_explorer_form_submission_updates_result(self, public_bundle: Any) -> None:
        at = _run_app()
        assert public_bundle is not None
        _page_html(at, "Session Explorer")
        at.button(key="vl_preset_window").click().run()
        assert not at.exception
        version = at.session_state["vl_session_version"]
        # Bump product depth and PageValues inside the form, then submit.
        at.number_input(key=f"vl_input_{version}_ProductRelated").set_value(60)
        at.number_input(key=f"vl_input_{version}_PageValues").set_value(30.0)
        submit = [b for b in at.button if b.label == "Find nearest segment"][0]
        submit.click().run()
        assert not at.exception
        result = at.session_state["vl_session_result"]
        assert result["input"]["ProductRelated"] == 60
        assert result["input"]["PageValues"] == pytest.approx(30.0)
        assert result["assignment"].segment_id in range(7)
        assert result["assignment"].relative_margin >= 0.0
        html = _html_text(at)
        assert "Your ten inputs against the typical session" in html
        trace = transform_trace(result["input"], public_bundle)
        assert len(trace) == 10
        assert trace[8]["feature"] == "PageValues"
        # The result never exposes a probability column or score.
        assert "probability score" not in html.lower()
        assert "confidence" in html.lower()  # only in caveat wording ("not confidence scores")

    def test_invalid_session_inputs_raise_validation_error(self, app_data: AppData, valid_session: dict[str, Any]) -> None:
        good = session_view._assign(app_data, valid_session)
        assert good["assignment"].segment_id in range(7)
        assert good["input"]["ProductRelated"] == 25

        bad = dict(valid_session)
        bad["BounceRates"] = 1.5
        with pytest.raises(ValidationError):
            session_view._assign(app_data, bad)

        bad = dict(valid_session)
        bad["Administrative"] = -1
        with pytest.raises(ValidationError):
            session_view._assign(app_data, bad)

        bad = dict(valid_session)
        bad.pop("PageValues")
        with pytest.raises(ValidationError):
            session_view._assign(app_data, bad)

    def test_field_help_uses_schema_and_observed_range(self, app_data: AppData) -> None:
        help_text = session_view._field_help(app_data, "BounceRates")
        assert "fraction, not a percentage" in help_text
        assert "0–0.2" in help_text
        assert "Whole number" in session_view._field_help(app_data, "ProductRelated")
        assert session_view._field_step("ProductRelated") == 1.0
        assert session_view._field_step("BounceRates") == 0.01
        assert session_view._field_format("ProductRelated") == "%d"
        assert session_view._field_format("PageValues") == "%.2f"

    def test_missing_artifacts_shows_setup_screen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        missing_dir = tmp_path / "no-artifacts"
        missing_dir.mkdir()
        monkeypatch.setenv("VISITORLENS_MODELS_DIR", str(missing_dir))
        clear_app_caches()
        at = _run_app()
        assert not at.exception
        html = _html_text(at)
        assert "VisitorLens needs its frozen artifacts" in html
        assert "Setup required" in html
        assert "No estimator was fitted" in html
        assert "python scripts/build_artifacts.py" in html
        assert str(missing_dir) in html
        assert "Overview" in at.radio(key="vl_nav").options
        assert len(at.get("plotly_chart")) == 0
        assert not at.number_input

    def test_runtime_never_fits_estimators_or_reads_raw_csv(
        self, public_bundle: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sklearn.cluster
        import sklearn.preprocessing

        def _forbidden(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("The Streamlit runtime must never fit an estimator.")

        monkeypatch.setattr(sklearn.cluster.KMeans, "fit", _forbidden)
        monkeypatch.setattr(sklearn.cluster.KMeans, "fit_predict", _forbidden)
        monkeypatch.setattr(sklearn.cluster.KMeans, "fit_transform", _forbidden)
        monkeypatch.setattr(sklearn.preprocessing.StandardScaler, "fit", _forbidden)
        monkeypatch.setattr(sklearn.preprocessing.StandardScaler, "fit_transform", _forbidden)

        def _no_csv(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("The Streamlit runtime must not read raw CSV data.")

        monkeypatch.setattr(pd, "read_csv", _no_csv)
        clear_app_caches()

        at = _run_app()
        assert not at.exception
        for page in content.PAGE_KEYS:
            at.radio(key="vl_nav").set_value(page).run()
            assert not at.exception, page
        at.radio(key="vl_nav").set_value("Session Explorer").run()
        at.button(key="vl_preset_high_value").click().run()
        assert not at.exception
        assert at.session_state["vl_session_result"]["assignment"].segment_id == 6
        # Loading an external UCI demo session also never fits or reads a CSV.
        at.selectbox(key="vl_demo_session").set_value("uci_high_value").run()
        at.button(key="vl_demo_load").click().run()
        assert not at.exception
        assert at.session_state["vl_session_result"]["assignment"].segment_id == 6
        assert at.session_state["vl_session_result"]["input"]["PageValues"] == pytest.approx(204.01)
        # A direct submit path also never fits anything.
        good = session_view._assign(
            app_data_fixture_from_bundle(public_bundle),
            at.session_state["vl_session_result"]["input"],
        )
        assert good["assignment"].segment_id == 6

    def test_overview_kpis_and_all_segments_match_verified_artifacts(self, public_bundle: Any) -> None:
        at = _run_app()
        html = _page_html(at, "Overview")
        assert not at.exception
        # Verified headline values (see docs/verified_results.md).
        for needle in (
            "Total sessions",
            "Observed purchase rate",
            "Segments",
            "Largest segment",
            "Highest observed rate",
            "Buyer concentration",
            "12,330",
            "1,908",
            "15.5%",
            "31.5%",
            "66.2%",
            "51.9%",
            "Light Product Browsers",
            "High-Value Sessions",
        ):
            assert needle in html, needle
        # The three Overview charts plus the mix-bar breakdown show all seven segments.
        assert len(at.get("plotly_chart")) == 3
        data = build_app_data(public_bundle)
        donut = charts.segment_distribution_donut(data)
        assert list(donut.data[0].labels) == list(SEGMENT_LABELS.values())
        assert len(donut.data[0].values) == 7
        for label in SEGMENT_LABELS.values():
            assert label in html
        assert html.count('class="vl-mix-row"') == 7  # mix-bar breakdown lists all seven
        # Largest segment share, highest rate and buyer concentration reconcile.
        segments = {segment.segment_id: segment for segment in build_app_data(public_bundle).segments}
        assert segments[2].sessions == 3889 and segments[2].label == "Light Product Browsers"
        assert f"{segments[2].share:.1%}" == "31.5%"
        assert f"{segments[6].purchase_rate:.1%}" == "66.2%"
        assert f"{segments[6].buyers / 1908:.1%}" == "51.9%"
        assert f"{1908 / 12330:.1%}" == "15.5%"

    def test_segment_explorer_lists_all_seven_segments_in_pills_and_scorecard(self, public_bundle: Any) -> None:
        at = _run_app()
        html = _page_html(at, "Segment Explorer")
        assert not at.exception
        choice = at.radio(key="vl_segment_choice")
        assert choice.value == 5
        expected_options = [f"{sid} · {label}" for sid, label in SEGMENT_LABELS.items()]
        assert list(choice.options) == expected_options
        assert list(at.radio(key="vl_segment_stat").options) == ["Mean", "Median"]
        assert len(at.radio(key="vl_segment_choice").options) == 7

        # Scorecard: seven segment rows plus the reconciled overall row.
        scorecard_html = html[html.index("All seven segments at a glance") :]
        table_rows = re.findall(r"<tr[^>]*>(.*?)</tr>", scorecard_html, flags=re.S)
        assert len(table_rows) == 9  # header + 7 segments + overall
        assert "Overall · all sessions" in scorecard_html
        assert ">12,330<" in scorecard_html
        assert ">100.0%<" in scorecard_html
        for label in SEGMENT_LABELS.values():
            assert label in scorecard_html, label
        # Every segment's sessions figure appears in the scorecard table.
        for sessions in ("828", "849", "3,889", "3,028", "981", "1,258", "1,497"):
            assert f">{sessions}<" in scorecard_html, sessions
        # The scorecard is 13 columns: identity, sessions/share/rate, 9 metric means.
        headers = re.findall(r"<th\s[^>]*>(.*?)</th>", scorecard_html, flags=re.S)
        assert headers[:5] == ["Segment", "Sessions", "Share", "Obs. rate", "Product pages"]
        assert "Returning" not in headers
        assert "New" not in headers
        assert "Other" not in headers
        assert len(headers) == 13
        assert "scroll horizontally if the table extends beyond the card" in html
        assert "Visitor-type and visit-context mixes are shown in the visitor profile panel" in html

        # Selecting each segment shows that segment's verified session share and rate.
        app_data = build_app_data(public_bundle)
        for segment in app_data.segments:
            at.radio(key="vl_segment_choice").set_value(segment.segment_id).run()
            assert not at.exception, segment.segment_id
            page_html = _html_text(at)
            assert f"Segment {segment.segment_id} · {segment.share:.1%} of sessions" in page_html
            assert segment.label in page_html

    def test_session_validation_error_callout_renders_from_state(self, public_bundle: Any) -> None:
        at = _run_app()
        _page_html(at, "Session Explorer")
        assert at.session_state.get("vl_session_result") is None

        # Simulate server-side validation errors from a rejected submission.
        messages = [
            "BounceRates must be between 0 and 1, got 1.5.",
            "Administrative must be a non-negative whole number, got -1.",
        ]
        at.session_state["vl_session_errors"] = messages
        at.session_state["vl_session_result"] = None
        at.run()
        assert not at.exception
        html = _html_text(at)
        assert "Input validation failed" in html
        assert "2 input(s) need attention" in html
        for message in messages:
            assert message in html
        assert "The session was not assigned" in html
        assert "No session assigned yet" not in html
        assert len(at.get("plotly_chart")) == 0

        # A valid preset clears the error state and restores a result.
        at.button(key="vl_preset_high_value").click().run()
        assert not at.exception
        assert at.session_state["vl_session_errors"] == []
        result = at.session_state["vl_session_result"]
        assert result["assignment"].segment_id == 6
        html = _html_text(at)
        assert "Input validation failed" not in html
        assert "Nearest segment &amp; runner-up" in html or "Nearest segment & runner-up" in html
        assert len(at.get("plotly_chart")) == 1

    def test_corrupt_and_incomplete_artifacts_show_actionable_setup_screen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import shutil

        if not all((MODELS_DIR / name).is_file() for name in ARTIFACT_FILENAMES):
            pytest.skip("Built artifacts are not present; setup-state test needs models/public_demo/.")

        corrupt_dir = tmp_path / "corrupt-models"
        shutil.copytree(MODELS_DIR, corrupt_dir)
        (corrupt_dir / "segment_mapping.json").write_text("{ not json", encoding="utf-8")
        monkeypatch.setenv("VISITORLENS_MODELS_DIR", str(corrupt_dir))
        clear_app_caches()
        at = _run_app()
        assert not at.exception
        html = _html_text(at)
        assert "VisitorLens needs its frozen artifacts" in html
        assert "Could not read segment_mapping.json" in html
        assert "No estimator was fitted" in html
        assert "python scripts/build_artifacts.py" in html
        assert str(corrupt_dir) in html
        assert len(at.get("plotly_chart")) == 0
        assert not at.number_input
        assert not any(select.key == "vl_demo_session" for select in at.selectbox)

        incomplete_dir = tmp_path / "incomplete-models"
        shutil.copytree(MODELS_DIR, incomplete_dir)
        (incomplete_dir / "kmeans.joblib").unlink()
        monkeypatch.setenv("VISITORLENS_MODELS_DIR", str(incomplete_dir))
        clear_app_caches()
        at = _run_app()
        assert not at.exception
        html = _html_text(at)
        assert "Missing artifact file(s)" in html
        assert "kmeans.joblib" in html
        assert "python scripts/verify_reproduction.py" in html
        assert len(at.get("plotly_chart")) == 0
