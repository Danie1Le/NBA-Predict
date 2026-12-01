"""
The live data folder (live/ at the repo root): where its files are, and how
the UTC times written in them, and in ESPN's feed, are read.

Standard library only, so picksGuard.py runs in CI without installing anything.
"""

from datetime import datetime, timezone


def parse_utc(text):
    """
    A UTC time written with a trailing Z, with or without seconds
    ('2026-11-29T20:30:00Z', or ESPN's '2026-11-29T20:30Z'), as an aware
    datetime in UTC. Raises ValueError for anything else, including a time
    with no time zone.
    """
    if not isinstance(text, str):
        raise ValueError(f'{text!r} is not a time')
    parsed = datetime.fromisoformat(text.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError(f'{text!r} has no time zone')
    return parsed.astimezone(timezone.utc)
