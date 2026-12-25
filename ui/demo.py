"""Read-only access to optional example UCI sessions for Session Explorer.

The UCI CSV under ``data/demo/uci_online_shoppers/`` is the public-demo
training source (CC BY 4.0). ``demo_sessions.json`` contains six example rows
from that same public dataset for form inspection only; selecting one fills
Session Explorer inputs and does not alter saved profiles.

If the demo-session file is absent, the loader returns an empty tuple and the
rest of the app is unaffected.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import NUMERIC_FEATURES
from src.preprocessing import ValidationError, validate_session_input

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = PROJECT_ROOT / "data" / "demo" / "uci_online_shoppers"
DEMO_SESSIONS_PATH = DEMO_DIR / "demo_sessions.json"
DEMO_CSV_PATH = DEMO_DIR / "online_shoppers_intention.csv"

DEMO_LICENSE = "CC BY 4.0"
DEMO_ATTRIBUTION = (
    "UCI Online Shoppers Purchasing Intention Dataset (dataset 468, "
    "DOI 10.24432/C5F88Q), CC BY 4.0"
)
DEMO_USAGE_NOTE = (
    "Example UCI sessions for inspection only — loading one fills the form and "
    "does not alter the saved public-demo profiles."
)


class DemoDataError(ValueError):
    """Raised when the demo sample is present but malformed or mislabelled."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DemoDataError(f"Demo sample check failed: {message}")


def load_demo_sessions(path: str | Path | None = None) -> tuple[dict[str, Any], ...]:
    """Load and validate optional example UCI sessions (never touches artifacts).

    Returns an empty tuple when the demo file is absent. Raises
    :class:`DemoDataError` when the file exists but is malformed, so tests and
    tooling never silently consume unverified demo content.
    """

    target = Path(path) if path is not None else DEMO_SESSIONS_PATH
    if not target.is_file():
        return ()
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DemoDataError(f"Could not read demo sessions from {target}: {exc}") from exc

    _require(isinstance(payload, dict), "top-level JSON value must be an object.")
    _require(payload.get("license") == DEMO_LICENSE, f"license must be {DEMO_LICENSE!r}.")
    _require(bool(payload.get("source_url")), "source_url must be recorded.")
    raw_sessions = payload.get("sessions")
    _require(isinstance(raw_sessions, list) and len(raw_sessions) > 0, "no demo sessions found.")

    sessions: list[dict[str, Any]] = []
    for index, entry in enumerate(raw_sessions):
        _require(isinstance(entry, dict), f"session {index} must be an object.")
        key = str(entry.get("key", "")).strip()
        label = str(entry.get("label", "")).strip()
        description = str(entry.get("description", "")).strip()
        _require(bool(key) and bool(label) and bool(description), f"session {index} needs key, label and description.")
        features = entry.get("features")
        _require(
            isinstance(features, dict) and set(features) == set(NUMERIC_FEATURES),
            f"session {key!r} features must be exactly the ten clustering inputs.",
        )
        try:
            normalized = validate_session_input(features)
        except ValidationError as exc:
            raise DemoDataError(f"session {key!r} has invalid feature values: {exc}") from exc
        row_index = entry.get("row_index")
        _require(
            isinstance(row_index, int) and not isinstance(row_index, bool) and row_index >= 0,
            f"session {key!r} needs a non-negative integer row_index.",
        )
        context = entry.get("context", {})
        _require(isinstance(context, dict), f"session {key!r} context must be an object.")
        sessions.append(
            {
                "key": key,
                "label": label,
                "description": description,
                "row_index": row_index,
                "features": normalized,
                "context": dict(context),
                "uci_observed_revenue": bool(entry.get("uci_observed_revenue", False)),
            }
        )

    keys = [session["key"] for session in sessions]
    _require(len(set(keys)) == len(keys), "session keys must be unique.")
    return tuple(sessions)


def demo_session_by_key(
    sessions: tuple[dict[str, Any], ...] | list[dict[str, Any]], key: str
) -> dict[str, Any] | None:
    for session in sessions:
        if session["key"] == key:
            return session
    return None


def safe_demo_sessions() -> tuple[dict[str, Any], ...]:
    """UI helper: load demo sessions, hiding an absent/broken demo sample."""

    try:
        return load_demo_sessions()
    except DemoDataError:
        return ()


__all__ = [
    "DEMO_ATTRIBUTION",
    "DEMO_CSV_PATH",
    "DEMO_DIR",
    "DEMO_LICENSE",
    "DEMO_SESSIONS_PATH",
    "DEMO_USAGE_NOTE",
    "DemoDataError",
    "demo_session_by_key",
    "load_demo_sessions",
    "safe_demo_sessions",
]
