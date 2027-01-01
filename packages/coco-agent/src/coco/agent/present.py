"""Format-value helper shared by every front.

``format_value`` turns one projected value and its closed format into display
text, so fronts agree on wording and math.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from typing import Any


def format_value(value: Any, fmt: str = "plain") -> str:
    """Display text for one projected value and its closed format."""
    if value is None:
        return ""
    if fmt == "timestamp":
        try:
            number = float(value)
        except TypeError, ValueError:
            return str(value)
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(number))
    if fmt == "duration":
        try:
            seconds = float(value)
        except TypeError, ValueError:
            return str(value)
        if seconds < 0.05:
            return ""
        if seconds < 60:
            return f"{seconds:.1f}s"
        minutes, rest = divmod(int(seconds), 60)
        return f"{minutes}:{rest:02d}"
    if fmt == "bytes":
        try:
            size = float(value)
        except TypeError, ValueError:
            return str(value)
        if size < 1024:
            return f"{int(size)} B"
        return f"{size / 1024:.1f} KB"
    if fmt == "tokens":
        try:
            count = int(value)
        except TypeError, ValueError:
            return str(value)
        return f"{count / 1000:.1f}k" if count >= 1000 else str(count)
    if isinstance(value, (list, tuple)):
        return ", ".join(format_value(item, "plain") for item in value)
    if isinstance(value, Mapping):
        return json.dumps(dict(value), ensure_ascii=False, sort_keys=True)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)
