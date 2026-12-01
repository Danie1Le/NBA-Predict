"""
The live data folder (live/ at the repo root): where its files are, and how
the UTC times written in them, and in ESPN's feed, are read.

Standard library only, so picksGuard.py runs in CI without installing anything.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
LIVE_DIR = BACKEND_DIR.parent / 'live'

# The files in the live data folder.
TEAM_GAMES_FILE = 'team_games_2026_27.csv'
PICKS_FILE = 'picks.csv'
RESULTS_FILE = 'results.csv'
LIVE_RECORD_FILE = 'live_record.json'
# What the static site's predictor reads (browserFiles.py).
MODEL_FILE = 'model.json'
FORM_FILE = 'form.json'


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


def json_text(data):
    """How the live folder's JSON files are written: indented, and never with NaN."""
    return json.dumps(data, indent=2, allow_nan=False) + '\n'
