"""Tests for the public UCI dataset and its example sessions.

The UCI Online Shoppers Purchasing Intention Dataset (dataset 468, CC BY 4.0)
lives under ``data/demo/uci_online_shoppers/`` and is the sole fitting source
for the independently built public-demo artifacts. The six JSON sessions are
provenance-checked examples from that same public CSV.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.config import DEFAULT_TRAIN_PATH, NUMERIC_FEATURES
from ui.demo import (
    DEMO_CSV_PATH,
    DEMO_DIR,
    DEMO_LICENSE,
    DEMO_SESSIONS_PATH,
    DemoDataError,
    demo_session_by_key,
    load_demo_sessions,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"

EXPECTED_CSV_SHA256 = "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9"
EXPECTED_CSV_BYTES = 1_072_063
EXPECTED_ROWS = 12_330
EXPECTED_REVENUE_TRUE = 1_908

EXPECTED_DEMO_ASSIGNMENTS = {
    "uci_bounce": 0,
    "uci_deep_research": 5,
    "uci_high_value": 6,
    "uci_info_deep": 5,
    "uci_special_day": 1,
    "uci_new_short": 2,
}

COUNT_FEATURES = ("Administrative", "Informational", "ProductRelated")
TWO_DP_FEATURES = ("Administrative_Duration", "Informational_Duration", "ProductRelated_Duration", "PageValues")
THREE_DP_FEATURES = ("BounceRates", "ExitRates")
SPECIAL_DAY = "SpecialDay"


def _demo_csv() -> pd.DataFrame:
    return pd.read_csv(DEMO_CSV_PATH, encoding="utf-8")


@pytest.fixture(scope="module")
def demo_frame() -> pd.DataFrame:
    return _demo_csv()


# ---------------------------------------------------------------------------
# Files, integrity and attribution
# ---------------------------------------------------------------------------
class TestDemoFiles:
    def test_demo_files_are_present_and_csv_is_unmodified(self) -> None:
        assert DEMO_DIR.is_dir()
        assert DEMO_CSV_PATH.is_file()
        assert DEMO_SESSIONS_PATH.is_file()
        digest = hashlib.sha256(DEMO_CSV_PATH.read_bytes()).hexdigest()
        assert digest == EXPECTED_CSV_SHA256
        assert DEMO_CSV_PATH.stat().st_size == EXPECTED_CSV_BYTES

    def test_csv_shape_columns_and_revenue_counts(self, demo_frame: pd.DataFrame) -> None:
        assert demo_frame.shape == (EXPECTED_ROWS, 18)
        assert list(demo_frame.columns) == [
            *NUMERIC_FEATURES[:2],
            "Informational",
            "Informational_Duration",
            *NUMERIC_FEATURES[4:],
            "Month",
            "OperatingSystems",
            "Browser",
            "Region",
            "TrafficType",
            "VisitorType",
            "Weekend",
            "Revenue",
        ]
        assert int(demo_frame["Revenue"].sum()) == EXPECTED_REVENUE_TRUE
        assert int(demo_frame.isna().sum().sum()) == 0
        assert set(demo_frame["Month"].unique()) == {
            "Feb",
            "Mar",
            "May",
            "June",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        }
        assert set(demo_frame["VisitorType"].unique()) == {
            "Returning_Visitor",
            "New_Visitor",
            "Other",
        }
        assert demo_frame["Weekend"].dtype == bool
        assert demo_frame["Revenue"].dtype == bool

    def test_attribution_and_licence_files_are_explicit(self) -> None:
        readme = (DEMO_DIR / "README.md").read_text(encoding="utf-8")
        licence = (DEMO_DIR / "LICENSE").read_text(encoding="utf-8")
        for text in (readme, licence):
            assert "CC BY 4.0" in text
            assert "10.24432/C5F88Q" in text
            assert "Sakar" in text and "Kastro" in text
            assert "creativecommons.org/licenses/by/4.0" in text
        assert "dataset 468" in readme
        assert "sole fitting source" in readme
        assert "12,330" in readme and "1,908" in readme
        assert "15.4745" in readme
        assert EXPECTED_CSV_SHA256 in readme

    def test_manifest_records_provenance_and_licence(self) -> None:
        payload = json.loads(DEMO_SESSIONS_PATH.read_text(encoding="utf-8"))
        assert payload["schema_version"] == 1
        assert payload["license"] == DEMO_LICENSE == "CC BY 4.0"
        assert payload["doi"] == "10.24432/C5F88Q"
        assert payload["source"] == "UCI Machine Learning Repository, dataset 468"
        assert "archive.ics.uci.edu" in payload["source_url"]
        assert payload["csv_file"] == "online_shoppers_intention.csv"
        assert payload["csv_sha256"] == EXPECTED_CSV_SHA256
        assert payload["csv_sha256"] == hashlib.sha256(DEMO_CSV_PATH.read_bytes()).hexdigest()
        assert "Sakar" in payload["citation"] and "Kastro" in payload["citation"]
        assert "fills the form only" in payload["usage_note"]
        assert len(payload["sessions"]) == len(EXPECTED_DEMO_ASSIGNMENTS)


# ---------------------------------------------------------------------------
# Row-level provenance
# ---------------------------------------------------------------------------
class TestDemoProvenance:
    def test_every_demo_session_matches_its_source_csv_row(self, demo_frame: pd.DataFrame) -> None:
        payload = json.loads(DEMO_SESSIONS_PATH.read_text(encoding="utf-8"))
        seen_keys = set()
        for session in payload["sessions"]:
            key = session["key"]
            assert key not in seen_keys
            seen_keys.add(key)
            row = demo_frame.iloc[session["row_index"]]
            features = session["features"]
            assert set(features) == set(NUMERIC_FEATURES)
            for name in COUNT_FEATURES:
                assert isinstance(features[name], int)
                assert features[name] == int(row[name])
            for name in TWO_DP_FEATURES:
                assert features[name] == pytest.approx(round(float(row[name]), 2), abs=1e-9)
            for name in THREE_DP_FEATURES:
                assert features[name] == pytest.approx(round(float(row[name]), 3), abs=1e-9)
            assert features[SPECIAL_DAY] == pytest.approx(round(float(row[SPECIAL_DAY]), 2), abs=1e-9)
            assert session["context"] == {
                "Month": row["Month"],
                "VisitorType": row["VisitorType"],
                "Weekend": bool(row["Weekend"]),
            }
            assert session["uci_observed_revenue"] is bool(row["Revenue"])
        assert seen_keys == set(EXPECTED_DEMO_ASSIGNMENTS)
        assert len({s["row_index"] for s in payload["sessions"]}) == len(payload["sessions"])

    def test_demo_sessions_are_rows_from_the_public_training_csv(
        self, demo_frame: pd.DataFrame, public_df: pd.DataFrame
    ) -> None:
        # In the public release the UCI CSV is the training source, so the
        # example sessions are provenance rows from that same file.
        assert demo_frame.shape == public_df.shape
        pd.testing.assert_frame_equal(
            demo_frame.reset_index(drop=True),
            public_df.reset_index(drop=True).assign(Revenue=demo_frame["Revenue"].astype(bool)),
            check_dtype=False,
        )

    def test_public_training_statistics_match_the_uci_csv(
        self, demo_frame: pd.DataFrame, public_df: pd.DataFrame
    ) -> None:
        assert float(public_df["Revenue"].mean()) == pytest.approx(1908 / 12330)
        assert float(demo_frame["Revenue"].mean()) == pytest.approx(1908 / 12330)
        assert len(public_df) == EXPECTED_ROWS


# ---------------------------------------------------------------------------
# Loader validation
# ---------------------------------------------------------------------------
class TestDemoLoader:
    def test_loads_all_validated_sessions(self) -> None:
        sessions = load_demo_sessions()
        assert len(sessions) == 6
        assert [s["key"] for s in sessions] == list(EXPECTED_DEMO_ASSIGNMENTS)
        for session in sessions:
            assert set(session["features"]) == set(NUMERIC_FEATURES)
            assert session["features"]["BounceRates"] <= 1.0
            assert session["label"] and session["description"]
            assert isinstance(session["row_index"], int)
            assert set(session["context"]) == {"Month", "VisitorType", "Weekend"}
        assert demo_session_by_key(sessions, "uci_high_value")["row_index"] == 5464
        assert demo_session_by_key(sessions, "missing") is None

    def test_missing_demo_file_is_optional(self, tmp_path: Path) -> None:
        assert load_demo_sessions(tmp_path / "absent.json") == ()

    def test_malformed_demo_file_raises(self, tmp_path: Path) -> None:
        good = json.loads(DEMO_SESSIONS_PATH.read_text(encoding="utf-8"))

        bad_json = tmp_path / "bad.json"
        bad_json.write_text("{ not json", encoding="utf-8")
        with pytest.raises(DemoDataError):
            load_demo_sessions(bad_json)

        def mutated(path: Path, change: Any) -> Path:
            payload = json.loads(json.dumps(good))
            change(payload)
            path.write_text(json.dumps(payload), encoding="utf-8")
            return path

        cases: list[Any] = [
            lambda p: p.__setitem__("license", "All rights reserved"),
            lambda p: p.__setitem__("source_url", ""),
            lambda p: p.__setitem__("sessions", []),
            lambda p: p["sessions"][0].__setitem__("key", p["sessions"][1]["key"]),
            lambda p: p["sessions"][0]["features"].__setitem__("BounceRates", 1.5),
            lambda p: p["sessions"][0]["features"].__setitem__("Revenue", True),
            lambda p: p["sessions"][0]["features"].pop("PageValues"),
            lambda p: p["sessions"][0].__setitem__("row_index", -1),
            lambda p: p["sessions"][0].__setitem__("label", ""),
            lambda p: p["sessions"][0].__setitem__("context", []),
        ]
        for index, change in enumerate(cases):
            target = mutated(tmp_path / f"case_{index}.json", change)
            with pytest.raises(DemoDataError) as excinfo:
                load_demo_sessions(target)
            assert str(excinfo.value).strip(), index
            assert "Traceback" not in str(excinfo.value)

    def test_demo_helpers_never_import_fitting_or_raw_csv_readers(self) -> None:
        demo_source = (PROJECT_ROOT / "ui" / "demo.py").read_text(encoding="utf-8")
        assert "src.artifacts" not in demo_source
        assert "load_artifact_bundle" not in demo_source
        assert "joblib" not in demo_source
        assert "KMeans" not in demo_source
        assert "read_csv" not in demo_source
        assert "fit(" not in demo_source
        # The runtime data layer must not load example sessions or the CSV;
        # only the build/verify scripts read the UCI training CSV.
        data_source = (PROJECT_ROOT / "ui" / "data.py").read_text(encoding="utf-8")
        assert "load_demo_sessions" not in data_source
        assert "read_csv" not in data_source


# ---------------------------------------------------------------------------
# Session Explorer integration
# ---------------------------------------------------------------------------
def _html_text(at: Any) -> str:
    return "\n".join(str(element.value) for element in at.get("html"))


@pytest.fixture
def _demo_clean_app_caches() -> Any:
    from ui.data import clear_app_caches

    clear_app_caches()
    yield
    clear_app_caches()


@pytest.mark.usefixtures("_demo_clean_app_caches")
class TestDemoUI:
    def _open_session(self) -> Any:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(APP_PATH), default_timeout=90)
        at.run()
        assert not at.exception
        at.radio(key="vl_nav").set_value("Session Explorer").run()
        assert not at.exception
        return at

    def test_demo_picker_is_labelled_public_uci_and_loads_sessions(self, public_bundle: Any) -> None:
        at = self._open_session()
        picker = at.selectbox(key="vl_demo_session")
        assert picker.value == "uci_bounce"
        assert picker.options == [
            "Bounce-heavy exit",
            "Deep product research",
            "High-value product journey",
            "Informational deep-dive",
            "Special-day visit",
            "New visitor short browse",
        ]

        html = _html_text(at)
        assert "Example UCI sessions — Online Shoppers" in html
        assert "CC BY 4.0" in html
        assert "loading one fills the form" in html
        assert "does not alter the saved public-demo profiles" in html
        assert "No session assigned yet" in html

        # Default selection (bounce-heavy demo row) loads and assigns to segment 0.
        at.button(key="vl_demo_load").click().run()
        assert not at.exception
        result = at.session_state["vl_session_result"]
        assert result["assignment"].segment_id == EXPECTED_DEMO_ASSIGNMENTS["uci_bounce"]
        html = _html_text(at)
        assert "UCI demo session loaded: Bounce-heavy exit (CSV row index 12180)" in html
        assert "CC BY 4.0 example inputs" in html
        assert "UCI row context (not a model input)" in html
        assert "Dec" in html and "weekday" in html
        assert "Bounce-Heavy Brief Sessions" in html

        # Every demo session loads through the UI and lands where the frozen
        # nearest-centroid lookup puts it.
        for key, expected_segment in EXPECTED_DEMO_ASSIGNMENTS.items():
            at.selectbox(key="vl_demo_session").set_value(key).run()
            at.button(key="vl_demo_load").click().run()
            assert not at.exception, key
            result = at.session_state["vl_session_result"]
            assert result["assignment"].segment_id == expected_segment, key
            assert len(result["input"]) == 10
            assert "Revenue" not in result["input"]

        # High-value demo row values copied into the form inputs.
        at.selectbox(key="vl_demo_session").set_value("uci_high_value").run()
        at.button(key="vl_demo_load").click().run()
        version = at.session_state["vl_session_version"]
        assert at.number_input(key=f"vl_input_{version}_PageValues").value == pytest.approx(204.01)
        assert at.number_input(key=f"vl_input_{version}_ProductRelated").value == 57
        html = _html_text(at)
        assert "UCI demo session loaded: High-value product journey (CSV row index 5464)" in html
        assert "Nov" in html and "weekend" in html
        assert "High-Value Sessions" in html
        # Demo provenance never introduces a probability claim.
        for match in re.finditer(r"predicted (?:purchase )?probability", html, flags=re.I):
            prefix = html[max(0, match.start() - 60) : match.start()].lower()
            assert re.search(r"\b(no|not|never|without)\b", prefix), prefix

    def test_missing_demo_files_hide_picker_without_breaking_session_explorer(
        self, public_bundle: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ui.views import session as session_module

        monkeypatch.setattr(session_module, "safe_demo_sessions", lambda: ())
        at = self._open_session()
        assert not at.exception
        assert not any(select.key == "vl_demo_session" for select in at.selectbox)
        html = _html_text(at)
        assert "Example UCI sessions" not in html
        assert "No session assigned yet" in html
        # Presets still work with no demo sample present.
        at.button(key="vl_preset_high_value").click().run()
        assert not at.exception
        assert at.session_state["vl_session_result"]["assignment"].segment_id == 6
        assert len(at.number_input) == 10

    def test_demo_ui_never_retrains_or_reads_csv(
        self, public_bundle: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sklearn.cluster
        import sklearn.preprocessing

        def _forbidden(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Demo loading must never fit an estimator.")

        monkeypatch.setattr(sklearn.cluster.KMeans, "fit", _forbidden)
        monkeypatch.setattr(sklearn.cluster.KMeans, "fit_predict", _forbidden)
        monkeypatch.setattr(sklearn.preprocessing.StandardScaler, "fit", _forbidden)
        monkeypatch.setattr(sklearn.preprocessing.StandardScaler, "fit_transform", _forbidden)

        def _no_csv(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Demo loading must not read raw CSV data via pandas.")

        monkeypatch.setattr(pd, "read_csv", _no_csv)
        at = self._open_session()
        at.selectbox(key="vl_demo_session").set_value("uci_high_value").run()
        at.button(key="vl_demo_load").click().run()
        assert not at.exception
        assert at.session_state["vl_session_result"]["assignment"].segment_id == 6


def test_public_uci_csv_and_demo_artifacts_are_not_gitignored() -> None:
    """Public UCI data/artifacts must be trackable; only secrets/caches are ignored."""

    import fnmatch

    gitignore_lines = [
        line.strip()
        for line in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    def is_ignored(relative: str) -> bool:
        ignored = False
        for line in gitignore_lines:
            negated = line.startswith("!")
            pattern = line[1:] if negated else line
            if pattern.endswith("/"):
                matched = relative.startswith(pattern)
            else:
                matched = fnmatch.fnmatch(relative, pattern)
            if matched:
                ignored = not negated
        return ignored

    assert not is_ignored("data/demo/uci_online_shoppers/online_shoppers_intention.csv")
    assert not is_ignored("data/demo/uci_online_shoppers/demo_sessions.json")
    assert not is_ignored("models/public_demo/kmeans.joblib")
    assert not is_ignored("models/public_demo/segment_profiles.json")
    assert is_ignored(".streamlit/secrets.toml")
    assert is_ignored(".env")
    assert not (PROJECT_ROOT / "data" / "raw").exists()
    assert not list((PROJECT_ROOT / "notebooks").glob("**/*.ipynb")) if (PROJECT_ROOT / "notebooks").exists() else True


def test_demo_sessions_point_at_the_public_uci_csv() -> None:
    """Example-session provenance points at the public UCI training CSV."""

    payload = json.loads(DEMO_SESSIONS_PATH.read_text(encoding="utf-8"))
    assert payload["csv_file"] == DEMO_CSV_PATH.name
    assert payload["csv_sha256"] == EXPECTED_CSV_SHA256
    assert DEFAULT_TRAIN_PATH.resolve() == DEMO_CSV_PATH.resolve()
    with DEMO_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))
    assert "id" not in header
