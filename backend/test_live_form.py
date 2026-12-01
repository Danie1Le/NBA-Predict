"""
The interactive predictor and team stats use 2026-27 form, driven through the
API's existing endpoints. Run: python test_live_form.py (also works under pytest)

Each test starts the real app on a live data folder. Expected numbers are
re-derived from the raw team-game rows or from the daily run's Picks, never
copied from the code under test.
"""

import csv
import pickle
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

from dailyRun import PICKS_FILE, TEAM_GAMES_FILE
from featureEngineering import MODEL_FEATURES
from frozenModel import PICKING_MODEL_PATH
from test_daily_run import STARTING_TEAM_GAMES, morning_feed, run, starting_live_folder
from test_frozen_model import _api

warnings.filterwarnings('ignore')

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')

TRAINING_CSV = 'Data/NBA_GAMES.csv'


def read_rows(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def expected_team_stats(rows, team_id):
    """Team-stats numbers worked out from raw team-game rows, newest game first."""
    games = {}
    for r in rows:
        if r['Team_ID'] == str(team_id):
            games.setdefault(r['Game_ID'], r)   # the 2024-25 export repeats playoff rows
    games = sorted(games.values(), key=lambda r: r['GAME_DATE_REAL'], reverse=True)

    def mean(rs, col):
        return sum(float(r[col]) for r in rs) / len(rs)

    def wins(rs):
        return sum(r['WL'] == 'W' for r in rs)

    last5, last10 = games[:5], games[:10]
    return {
        'season_games': len(games), 'season_wins': wins(games),
        'season_win_pct': wins(games) / len(games),
        'season_pts': mean(games, 'PTS'), 'season_fg_pct': mean(games, 'FG_PCT'),
        'season_fg3_pct': mean(games, 'FG3_PCT'), 'season_ft_pct': mean(games, 'FT_PCT'),
        'last_5_games': len(last5), 'last_5_wins': wins(last5),
        'last_5_pts': mean(last5, 'PTS'), 'last_5_fg_pct': mean(last5, 'FG_PCT'),
        'last_5_fg3_pct': mean(last5, 'FG3_PCT'), 'last_5_ft_pct': mean(last5, 'FT_PCT'),
        'last_5_reb': mean(last5, 'REB'), 'last_5_ast': mean(last5, 'AST'),
        'last_5_tov': mean(last5, 'TOV'),
        'last_10_games': len(last10), 'last_10_wins': wins(last10),
    }


def assert_stats_match(body, expected, label):
    wrong = {k: (body[k], v) for k, v in expected.items() if abs(body[k] - v) > 1e-9}
    assert not wrong, f'{label}: (served, expected) {wrong}'


# Teams picked for the checks: one from each conference, plus BOS and LAL.
TEAMS = [1610612738, 1610612747, 1610612765, 1610612744]


def test_team_stats_show_the_committed_2026_27_team_games():
    rows = read_rows(STARTING_TEAM_GAMES)
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        with _api(live_dir=live) as client:
            served = {t: client.get(f'/team-stats/{t}') for t in TEAMS}

    for team_id, body in served.items():
        expected = expected_team_stats(rows, team_id)
        assert expected['season_games'] > 10, 'fixture too small to tell last 10 from season'
        assert_stats_match(body, expected, team_id)
        assert body['form_season'] == '2026-27'
        assert body['form_through'] == max(r['GAME_DATE_REAL'] for r in rows), body['form_through']


def test_a_prediction_matches_the_daily_runs_pick_apart_from_rest():
    """
    After the morning run of 2026-11-30, the API is started on the folder it
    left. For each of today's Picks, the committed model fed the Pick's stored
    inputs (ADR-0004) with equal rest and no back-to-back is what a Prediction
    for the same home and away teams must give.
    """
    with open(PICKING_MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', morning_feed())
        picks = read_rows(live / PICKS_FILE)
        latest = max(r['GAME_DATE_REAL'] for r in read_rows(live / TEAM_GAMES_FILE))
        with _api(live_dir=live) as client:
            served = [client.post('/predict', json={
                'home_team_id': int(p['HOME_TEAM_ID']), 'away_team_id': int(p['AWAY_TEAM_ID']),
                'model_type': 'logreg'}) for p in picks]

    assert len(picks) == 7
    rested = 0
    for pick, body in zip(picks, served):
        inputs = {f: float(pick[f]) for f in MODEL_FEATURES}
        rested += inputs['D_REST'] != 0 or inputs['D_B2B'] != 0
        inputs['D_REST'] = inputs['D_B2B'] = 0.0
        expected = model.predict_proba(np.array([[inputs[f] for f in MODEL_FEATURES]]))[0, 1]
        assert abs(body['home_win_probability'] - expected) < 1e-12, \
            (pick['HOME_TEAM'], pick['AWAY_TEAM'], body['home_win_probability'], expected)
        assert body['form_season'] == '2026-27'
        assert body['form_through'] == latest == '2026-11-29'
    # Rest must actually differ somewhere, or this would not show it is the only gap.
    assert rested >= 3, rested


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failed = []
    for test in tests:
        try:
            test()
            print(f'ok   {test.__name__}')
        except AssertionError as exc:
            print(f'FAIL {test.__name__}: {exc}')
            failed.append(test.__name__)
    print(f'\n{len(tests) - len(failed)}/{len(tests)} passed')
    sys.exit(1 if failed else 0)
