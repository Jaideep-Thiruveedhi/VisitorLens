"""Formatting helpers and metric metadata shared by the VisitorLens UI.

Pure functions only: this module has no Streamlit dependency so it can be
unit-tested directly. All percentages are formatted from fractions in [0, 1].
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from src.config import NUMERIC_FEATURES

# Human labels, groups and display rules for the ten clustering features.
# ``kind`` drives both formatting and chart scaling:
#   count   -> pages (raw)
#   duration-> seconds stored, minutes shown on chart axes
#   rate    -> fraction stored, percent shown
#   value   -> PageValues score (raw)
#   index   -> SpecialDay closeness (raw, 0-1)
METRIC_META: dict[str, dict[str, Any]] = {
    "Administrative": {
        "label": "Administrative pages",
        "short": "Admin pages",
        "group": "Navigation",
        "kind": "count",
        "log1p": True,
        "option": "Administrative pages · navigation",
        "description": "Pages visited in the administrative section, such as account or cart pages.",
    },
    "Administrative_Duration": {
        "label": "Administrative time",
        "short": "Admin time",
        "group": "Navigation",
        "kind": "duration",
        "log1p": True,
        "option": "Administrative time · navigation effort",
        "description": "Seconds spent on administrative pages.",
    },
    "Informational": {
        "label": "Informational pages",
        "short": "Info pages",
        "group": "Navigation",
        "kind": "count",
        "log1p": True,
        "option": "Informational pages · research",
        "description": "Pages visited in the informational section, such as help or FAQ content.",
    },
    "Informational_Duration": {
        "label": "Informational time",
        "short": "Info time",
        "group": "Navigation",
        "kind": "duration",
        "log1p": True,
        "option": "Informational time · research effort",
        "description": "Seconds spent on informational pages.",
    },
    "ProductRelated": {
        "label": "Product pages",
        "short": "Product pages",
        "group": "Product engagement",
        "kind": "count",
        "log1p": True,
        "option": "Product pages · product engagement",
        "description": "Pages visited in the product-related section.",
    },
    "ProductRelated_Duration": {
        "label": "Product browsing time",
        "short": "Product time",
        "group": "Product engagement",
        "kind": "duration",
        "log1p": True,
        "option": "Product browsing time · session effort",
        "description": "Seconds spent on product-related pages.",
    },
    "BounceRates": {
        "label": "Bounce rate",
        "short": "Bounce rate",
        "group": "Exit behaviour",
        "kind": "rate",
        "log1p": False,
        "option": "Bounce rate · exit friction",
        "description": "Average bounce rate of the pages visited in the session (fraction in [0, 1]).",
    },
    "ExitRates": {
        "label": "Exit rate",
        "short": "Exit rate",
        "group": "Exit behaviour",
        "kind": "rate",
        "log1p": False,
        "option": "Exit rate · exit friction",
        "description": "Average exit rate of the pages visited in the session (fraction in [0, 1]).",
    },
    "PageValues": {
        "label": "PageValues",
        "short": "PageValues",
        "group": "Value signal",
        "kind": "value",
        "log1p": True,
        "option": "PageValues · value signal",
        "description": "Average value of pages visited before a transaction. Higher values indicate more transaction-linked browsing.",
    },
    "SpecialDay": {
        "label": "Special-day closeness",
        "short": "SpecialDay",
        "group": "Visit context",
        "kind": "index",
        "log1p": False,
        "option": "Special-day closeness · visit context",
        "description": "How close the visit is to a special day (0 = not close, 1 = close).",
    },
}

RATE_METRICS = ("BounceRates", "ExitRates")

assert tuple(METRIC_META) == NUMERIC_FEATURES

DASH = "—"


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def fmt_int(value: Any) -> str:
    number = _finite(value)
    if number is None:
        return DASH
    return f"{int(round(number)):,}"


def fmt_number(value: Any, digits: int = 1) -> str:
    """Format a number with separators, trimming integer-like values."""

    number = _finite(value)
    if number is None:
        return DASH
    if abs(number - round(number)) < 1e-9:
        return f"{int(round(number)):,}"
    return f"{number:,.{digits}f}"


def fmt_pct(fraction: Any, digits: int = 1) -> str:
    """Format a fraction in [0, 1] as a percentage string."""

    number = _finite(fraction)
    if number is None:
        return DASH
    return f"{number * 100:,.{digits}f}%"


def fmt_duration(seconds: Any, *, digits: int = 1) -> str:
    """Format seconds as a compact human-readable duration."""

    number = _finite(seconds)
    if number is None:
        return DASH
    if abs(number) < 1e-9:
        return "0 s"
    if number < 0:
        return f"{number:,.{digits}f} s"
    if number < 59.95:
        if abs(number - round(number)) < 1e-9:
            return f"{int(round(number)):,} s"
        return f"{number:,.{digits}f} s"
    total_seconds = int(round(number))
    minutes, secs = divmod(total_seconds, 60)
    if minutes < 60:
        return f"{minutes}m {secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def fmt_metric(feature: str, value: Any, *, digits: int | None = None) -> str:
    """Format a metric value for display in cards, tables and hover text."""

    number = _finite(value)
    if number is None:
        return DASH
    kind = METRIC_META[feature]["kind"]
    if kind == "rate":
        return fmt_pct(number, 1 if digits is None else digits)
    if kind == "duration":
        return fmt_duration(number)
    if kind == "value":
        return fmt_number(number, 2 if digits is None else digits)
    if kind == "index":
        return fmt_number(number, 2 if digits is None else digits)
    return fmt_number(number, 1 if digits is None else digits)


def fmt_input_value(feature: str, value: Any) -> str:
    """Format a raw user-entered session value with a little more precision."""

    number = _finite(value)
    if number is None:
        return DASH
    kind = METRIC_META[feature]["kind"]
    if kind == "rate":
        return fmt_pct(number, 2)
    if kind == "duration":
        return fmt_duration(number)
    if kind == "index":
        return f"{number:.3f}".rstrip("0").rstrip(".") or "0"
    if kind == "value":
        return fmt_number(number, 2)
    return fmt_int(number)


def fmt_ratio(value: Any, digits: int = 2) -> str:
    number = _finite(value)
    if number is None:
        return DASH
    return f"{number:,.{digits}f}×"


def fmt_timestamp(iso_value: str | None) -> str:
    if not iso_value:
        return DASH
    try:
        parsed = datetime.fromisoformat(str(iso_value).replace("Z", "+00:00"))
    except ValueError:
        return str(iso_value)
    return parsed.strftime("%d %b %Y · %H:%M UTC")


def chart_scale_value(feature: str, value: Any) -> float:
    """Convert a stored value to chart-axis units (percent or minutes)."""

    number = _finite(value)
    if number is None:
        return 0.0
    kind = METRIC_META[feature]["kind"]
    if kind == "rate":
        return number * 100.0
    if kind == "duration":
        return number / 60.0
    return number


def metric_axis_title(feature: str) -> str:
    meta = METRIC_META[feature]
    kind = meta["kind"]
    if kind == "rate":
        return f"{meta['label']} (%)"
    if kind == "duration":
        return f"{meta['label']} (minutes)"
    if kind == "count":
        return f"{meta['label']} (pages)"
    if kind == "index":
        return f"{meta['label']} (0–1)"
    return meta["label"]


def top_level(mix: dict[str, dict[str, Any]], *, exclude: tuple[str, ...] = ()) -> tuple[str, float]:
    """Return the level with the largest share (optionally excluding levels)."""

    candidates = [
        (str(level), float(values.get("share", 0.0)))
        for level, values in mix.items()
        if str(level) not in exclude
    ]
    if not candidates:
        return DASH, 0.0
    return max(candidates, key=lambda item: (item[1], item[0]))
