"""Time zones, with or without the zoneinfo module.

zoneinfo arrived in Python 3.9. A web host can have an older Python, and the
forecast still has to run there, so without it a fixed offset from UTC stands in:
right except for the hours on the far side of a change of clocks.
"""
from __future__ import annotations

from datetime import timedelta, timezone, tzinfo
from typing import Optional

try:
    from zoneinfo import ZoneInfo
except ImportError:          # Python 3.7 and 3.8
    ZoneInfo = None          # type: ignore[assignment,misc]


def zone(name: str, offset_seconds: Optional[float] = None) -> tzinfo:
    """The named time zone, or, where it cannot be had, a fixed offset of ``offset_seconds``."""
    if ZoneInfo is not None:
        try:
            return ZoneInfo(name)
        except Exception:    # a name this machine's zone database lacks
            pass
    if name in ("UTC", "Etc/UTC", "GMT"):
        return timezone.utc
    return timezone(timedelta(seconds=float(offset_seconds or 0)))
