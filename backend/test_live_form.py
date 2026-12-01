"""
The interactive predictor and team stats use 2026-27 form, driven through the
API's existing endpoints. Run: python test_live_form.py (also works under pytest)

Each test starts the real app on a live data folder. Expected numbers are
re-derived from the raw team-game rows or from the daily run's Picks, never
copied from the code under test.
"""

import csv
import json
import pickle
import shutil
import sys
import tempfile
import warnings
from datetime import date
from pathlib import Path

import numpy as np

from dailyRun import PICKS_FILE
from liveFiles import FORM_FILE
from featureEngineering import MODEL_FEATURES
from frozenModel import PICKING_MODEL_PATH
from test_daily_run import (STARTING_TEAM_GAMES, TEAM_GAMES_FILE, morning_feed, moved, recorded,
                            run, season_feed, shift_to, starting_live_folder, utc,
                            today_before_tip_off)
from test_frozen_model import api_for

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
            # The 2024-25 export repeats playoff rows, with and without the
            # Game_ID's leading zeros.
            games.setdefault(int(r['Game_ID']), r)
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
        with api_for(live_dir=live) as client:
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
        with api_for(live_dir=live) as client:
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


def test_with_no_2026_27_team_games_the_api_serves_2024_25_form_and_says_so():
    """
    Before the bot's first run live/ holds nothing; a header-only or unreadable
    team-games file is no better. Each still serves every team, from 2024-25.
    """
    rows = read_rows(TRAINING_CSV)
    with tempfile.TemporaryDirectory() as tmp:
        empty = Path(tmp) / 'empty'
        empty.mkdir()
        header_only = Path(tmp) / 'header_only'
        header_only.mkdir()
        (header_only / TEAM_GAMES_FILE).write_text(
            STARTING_TEAM_GAMES.read_text(encoding='utf-8').splitlines()[0] + '\n',
            encoding='utf-8')
        unreadable = Path(tmp) / 'unreadable'
        unreadable.mkdir()
        (unreadable / TEAM_GAMES_FILE).write_text('not,the,columns\n1,2,3\n', encoding='utf-8')

        for live in (empty, header_only, unreadable):
            with api_for(live_dir=live) as client:
                teams = client.get('/teams')
                stats = {t: client.get(f'/team-stats/{t}') for t in TEAMS}
                body = client.post('/predict', json={'home_team_id': TEAMS[0],
                                                     'away_team_id': TEAMS[1],
                                                     'model_type': 'logreg'})
            assert len(teams) == 30
            for team_id, served in stats.items():
                assert_stats_match(served, expected_team_stats(rows, team_id), (live.name, team_id))
                assert served['form_season'] == '2024-25'
                assert served['form_through'] == max(r['GAME_DATE_REAL'] for r in rows)
            assert body['form_season'] == '2024-25', live.name
            assert 0 < body['home_win_probability'] < 1


def test_a_team_with_no_2026_27_games_yet_is_still_served():
    """
    Early in the season a team may have no committed games. Its stats are
    zeros, and a Prediction treats it as its Pick would: a 1500 Elo and no form.
    """
    rows = read_rows(STARTING_TEAM_GAMES)
    bos = '1610612738'
    with tempfile.TemporaryDirectory() as tmp:
        live = Path(tmp)
        with open(STARTING_TEAM_GAMES, newline='', encoding='utf-8') as f:
            header = f.readline()
        bos_games = {r['Game_ID'] for r in rows if r['Team_ID'] == bos}
        kept = [r for r in rows if r['Game_ID'] not in bos_games]
        with open(live / TEAM_GAMES_FILE, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=header.strip().split(','), lineterminator='\n')
            writer.writeheader()
            writer.writerows(kept)
        with api_for(live_dir=live) as client:
            stats = client.get(f'/team-stats/{bos}')
            body = client.post('/predict', json={'home_team_id': int(bos),
                                                 'away_team_id': TEAMS[1],
                                                 'model_type': 'logreg'})

    assert stats['season_games'] == stats['last_5_games'] == stats['last_10_games'] == 0
    assert stats['season_wins'] == 0 and stats['season_pts'] == 0.0
    assert stats['form_season'] == '2026-27'
    assert body['form_season'] == '2026-27'
    assert 0 < body['home_win_probability'] < 1


def test_after_the_october_rollover_the_api_serves_the_new_seasons_form():
    """
    With 2026-27's team games and 2027-28's first night both in live/, the API
    serves 2027-28's: CLE has played once (MIA @ CLE, moved to 2027-10-26).
    """
    opener = date(2027, 10, 27)
    feed = season_feed(opener, moved(today_before_tip_off(), shift_to(opener), 2028),
                       moved(recorded('scoreboard_20261129.json'), shift_to(opener), 2028))
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2027-10-27T15:00:00', feed)
        with api_for(live_dir=live, clock=lambda: utc('2027-10-27T15:00:00')) as client:
            stats = client.get('/team-stats/1610612739')

    assert stats['season_games'] == 1 and stats['season_pts'] == 119.0, stats
    assert stats['form_season'] == '2027-28'
    assert stats['form_through'] == '2027-10-26'



def test_from_1_october_until_the_first_game_the_api_serves_the_new_season_as_the_daily_run_does():
    """
    On 1 Oct 2027 live/ holds only 2026-27's team games. The daily run's form.json
    says 2027-28 with no games yet; the API must say the same, and serve fresh
    form (no games, a 1500 Elo prediction) rather than last season's.
    """
    clock = lambda: utc('2027-10-01T15:00:00')
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2027-10-01T15:00:00')
        form = json.loads((live / FORM_FILE).read_text(encoding='utf-8'))
        with api_for(live_dir=live, clock=clock) as client:
            stats = client.get(f'/team-stats/{TEAMS[0]}')
            body = client.post('/predict', json={'home_team_id': TEAMS[0],
                                                 'away_team_id': TEAMS[1],
                                                 'model_type': 'logreg'})

    assert form['season'] == '2027-28' and form['through'] is None
    assert stats['form_season'] == body['form_season'] == form['season']
    assert stats['form_through'] is None and body['form_through'] is None
    assert stats['season_games'] == 0
    assert 0 < body['home_win_probability'] < 1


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
