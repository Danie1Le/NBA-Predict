"""
The files the static site reads: the frozen Model Version's parameters and each
team's 2026-27 form (docs/adr/0005). Run: python test_browser_files.py (also
works under pytest)

Expected probabilities come from the Python frozen model itself, fed the same
matchup row the API builds; the published files are only trusted if plain
arithmetic on them gives the same number.
"""

import json
import math
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

from browserFiles import PARITY_FIXTURE, form_file, model_file, parity_fixture
from dailyRun import FORM_FILE, MODEL_FILE, TEAM_GAMES_FILE
from featureEngineering import MODEL_FEATURES, matchup_features
from frozenModel import load_picking_model, model_version
from liveForm import TEAM_GAMES_COLUMNS, read_csv, team_form, team_state
from test_daily_run import STARTING_TEAM_GAMES, morning_feed, run, starting_live_folder
from test_live_form import TEAMS, assert_stats_match, expected_team_stats, read_rows

warnings.filterwarnings('ignore')

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')


def starting_team_games(through=None):
    games = read_csv(STARTING_TEAM_GAMES.read_text(encoding='utf-8'), TEAM_GAMES_COLUMNS,
                     STARTING_TEAM_GAMES)
    return games if through is None else games[games['GAME_DATE_REAL'] <= through]


def probability_from_files(model, home, away):
    """The logistic regression worked by hand from the published numbers."""
    row = matchup_features(pd.Series(home, dtype=float), pd.Series(away, dtype=float))
    logit = model['intercept']
    for i, name in enumerate(model['features']):
        value = row.get(name, math.nan)
        if math.isnan(value):
            value = model['medians'][i]
        logit += model['coefficients'][i] * (value - model['means'][i]) / model['scales'][i]
    return 1 / (1 + math.exp(-logit))


def test_published_model_and_form_reproduce_the_python_prediction():
    """
    Every ordered pair of teams, on full form (2026-11-28) and on opening-week
    form (through 2026-10-21: two teams with no games, the rest with one, so
    most inputs are missing and the imputer's medians are used).
    """
    model = load_picking_model()
    published = model_file(model, model_version())
    assert published['model_version'] == model_version()
    assert published['features'] == MODEL_FEATURES

    for through in (None, '2026-10-21'):
        games = starting_team_games(through)
        form = form_file(games)
        state, _ = team_state(games)
        ids = [int(t) for t in form['teams']]
        assert len(ids) == 30
        worst = 0.0
        for home in ids:
            for away in ids:
                if home == away:
                    continue
                row = matchup_features(team_form(state, home), team_form(state, away))
                x = np.array([[row.get(f, np.nan) for f in MODEL_FEATURES]], dtype=float)
                expected = model.predict_proba(x)[0, 1]
                got = probability_from_files(published, form['teams'][str(home)]['inputs'],
                                             form['teams'][str(away)]['inputs'])
                worst = max(worst, abs(got - expected))
        assert worst < 1e-12, (through, worst)


def test_published_form_carries_the_team_stats_and_its_date():
    rows = read_rows(STARTING_TEAM_GAMES)
    form = form_file(starting_team_games())

    assert form['season'] == '2026-27'
    assert form['through'] == max(r['GAME_DATE_REAL'] for r in rows) == '2026-11-28'
    for team_id in TEAMS:
        assert_stats_match(form['teams'][str(team_id)]['stats'],
                           expected_team_stats(rows, team_id), team_id)


def test_with_no_team_games_every_team_has_empty_form_and_a_1500_elo():
    form = form_file(starting_team_games('2000-01-01'))

    assert form['through'] is None
    assert len(form['teams']) == 30
    for team in form['teams'].values():
        assert team['inputs']['ELO_PRE'] == team['inputs']['ELO_SLOW_PRE'] == 1500
        assert team['inputs']['MARGIN_r10'] is None
        assert team['stats']['season_games'] == 0 and team['stats']['season_pts'] == 0


def test_the_daily_run_publishes_the_model_and_form_next_to_the_picks():
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', morning_feed())
        model = json.loads((live / MODEL_FILE).read_text(encoding='utf-8'))
        form = json.loads((live / FORM_FILE).read_text(encoding='utf-8'))
        latest = max(r['GAME_DATE_REAL'] for r in read_rows(live / TEAM_GAMES_FILE))

    assert model['model_version'] == model_version()
    assert form['through'] == latest == '2026-11-29'


def test_the_browsers_parity_fixture_is_up_to_date():
    """frontend/src/matchupParity.json is what `python browserFiles.py` writes."""
    committed = json.loads(PARITY_FIXTURE.read_text(encoding='utf-8'))
    assert committed == parity_fixture(), 'run: cd backend && python browserFiles.py'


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
