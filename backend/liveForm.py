"""
Each team's 2026-27 form, built from the live team games, and reading the live
folder's CSV files.

The daily run builds a Pick's form with these, and the API builds a
Prediction's form with the same functions, so a Prediction and a Pick for the
same teams on the same day differ only in rest and back-to-back.
"""

import io
from datetime import date

import numpy as np
import pandas as pd

from featureEngineering import MODEL_FEATURES, matchup_features
from preprocessing import ELO_START, HISTORY_COLS, current_team_state, load_team_games

# The season the live form covers.
LIVE_SEASON = '2026-27'

# With no team games recorded yet, form is built from this Slate on. It is
# before the 2026-27 opener; preseason games in between are skipped.
SEASON_FIRST_SLATE = date(2026, 10, 1)

# Same columns, in the same order, as the 2024-25 training export.
TEAM_GAMES_COLUMNS = [
    'Team_ID', 'Game_ID', 'GAME_DATE', 'MATCHUP', 'WL', 'W', 'L', 'W_PCT', 'MIN',
    'FGM', 'FGA', 'FG_PCT', 'FG3M', 'FG3A', 'FG3_PCT', 'FTM', 'FTA', 'FT_PCT',
    'OREB', 'DREB', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PF', 'PTS',
    'GAME_DATE_REAL', 'DATE_ADDED',
]


def read_text(path):
    """A live file's text, or '' if it doesn't exist yet."""
    return path.read_text(encoding='utf-8') if path.exists() else ''


def read_csv(text, columns, path):
    """
    A live CSV file's text as a frame of strings. Empty text gives an empty
    frame; columns other than the expected ones raise ValueError naming path.
    """
    if not text.strip():
        return pd.DataFrame(columns=columns, dtype=str)
    frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    if list(frame.columns) != columns:
        raise ValueError(f'{path} has columns {list(frame.columns)}, expected {columns}')
    return frame


def team_state(team_games):
    """
    Each team's form going into its next game, built from 2026-27 games only,
    and the date of each team's latest game in that form.
    """
    if not len(team_games):
        return pd.DataFrame(columns=HISTORY_COLS), {}
    frame = _numeric(team_games)
    state = current_team_state(frame, start_date=SEASON_FIRST_SLATE.isoformat())
    latest = frame.groupby('Team_ID')['GAME_DATE_REAL'].max()
    return state, {int(t): date.fromisoformat(d) for t, d in latest.items()}


def _numeric(team_games):
    frame = team_games.copy()
    for column in TEAM_GAMES_COLUMNS:
        if column not in ('Game_ID', 'GAME_DATE', 'MATCHUP', 'WL', 'GAME_DATE_REAL', 'DATE_ADDED'):
            frame[column] = pd.to_numeric(frame[column])
    frame['Team_ID'] = frame['Team_ID'].astype(int)
    return frame


def team_panel(team_games):
    """The 2026-27 team games as preprocessing's per-team rows (WON, PTS...), for team_stats."""
    return load_team_games(_numeric(team_games), SEASON_FIRST_SLATE.isoformat())


def team_stats(panel, team_id):
    """
    One team's box-score numbers for the local API's /team-stats, from preprocessing's per-team
    rows: the season so far, then the last 5 and last 10 games. A team with no
    games gets zeros.
    """
    games = (panel[panel['Team_ID'] == team_id]
             .sort_values(['GAME_DATE_REAL', 'Game_ID'], ascending=False))
    last_5, last_10 = games.head(5), games.head(10)

    def mean(frame, column):
        return float(frame[column].mean()) if len(frame) else 0.0

    def wins(frame):
        return int(frame['WON'].sum())

    return {
        'season_wins': wins(games),
        'season_games': len(games),
        'season_win_pct': mean(games, 'WON'),
        'season_pts': mean(games, 'PTS'),
        'season_fg_pct': mean(games, 'FG_PCT'),
        'season_fg3_pct': mean(games, 'FG3_PCT'),
        'season_ft_pct': mean(games, 'FT_PCT'),
        'last_5_wins': wins(last_5),
        'last_5_games': len(last_5),
        'last_5_pts': mean(last_5, 'PTS'),
        'last_5_fg_pct': mean(last_5, 'FG_PCT'),
        'last_5_fg3_pct': mean(last_5, 'FG3_PCT'),
        'last_5_ft_pct': mean(last_5, 'FT_PCT'),
        'last_5_reb': mean(last_5, 'REB'),
        'last_5_ast': mean(last_5, 'AST'),
        'last_5_tov': mean(last_5, 'TOV'),
        'last_10_wins': wins(last_10),
        'last_10_games': len(last_10),
    }


def team_form(state, nba_id):
    """A team's state row; a team with no 2026-27 games has no form and a 1500 Elo."""
    if nba_id in state.index:
        return state.loc[nba_id]
    empty = pd.Series(np.nan, index=HISTORY_COLS, dtype=float)
    empty[['ELO_PRE', 'ELO_SLOW_PRE']] = ELO_START
    empty['GAMES_PLAYED'] = 0
    return empty


def prediction_row(state, home_id, away_id):
    """
    A Prediction's model inputs in MODEL_FEATURES order, from both teams' form
    with rest left equal. NaN where a team has no form yet, which the model's
    pipeline imputes, as it does for a Pick.
    """
    row = matchup_features(team_form(state, home_id), team_form(state, away_id))
    return [float(row.get(name, np.nan)) for name in MODEL_FEATURES]
