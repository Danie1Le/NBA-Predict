"""
The live data folder (live/ at the repo root): where its files are, and how
the UTC times written in them, and in ESPN's feed, are read.

Standard library only, so picksGuard.py runs in CI without installing anything.
"""

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
LIVE_DIR = BACKEND_DIR.parent / 'live'

# The files in the live data folder. Each season's team games have their own
# file (Season.team_games_file); Picks and results run on across seasons.
PICKS_FILE = 'picks.csv'
RESULTS_FILE = 'results.csv'
SKIPPED_FILE = 'skipped_games.csv'
LIVE_RECORD_FILE = 'live_record.json'
# What the static site's predictor reads (browserFiles.py).
MODEL_FILE = 'model.json'
FORM_FILE = 'form.json'


@dataclass(frozen=True)
class Season:
    """
    An NBA season, named by the year it ends, as ESPN's season.year does
    (2027 is 2026-27). Each season's form starts fresh: its own team-games
    file, so Elo starts at 1500 (#45).
    """
    end_year: int

    @property
    def name(self):
        """'2026-27'."""
        return f'{self.end_year - 1}-{self.end_year % 100:02d}'

    @property
    def first_slate(self):
        """1 October, before the opener; preseason games in between are skipped."""
        return date(self.end_year - 1, 10, 1)

    @property
    def team_games_file(self):
        """'team_games_2026_27.csv'."""
        return f'team_games_{self.name.replace("-", "_")}.csv'


def season_of(day):
    """
    The season a US-Eastern day belongs to: a new one from 1 October, so May
    and June playoff games stay in the season they finish.
    """
    return Season(day.year + 1 if day.month >= 10 else day.year)


def latest_season(live_dir):
    """The newest season with a team-games file in live_dir, or None if there is none."""
    years = [int(m[1]) + 1 for p in Path(live_dir).glob('team_games_*.csv')
             if (m := re.fullmatch(r'team_games_(\d{4})_\d{2}\.csv', p.name))]
    return Season(max(years)) if years else None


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
