"""
The files the static site reads to make a Prediction in the browser
(docs/adr/0005). The daily run writes them to the live data folder next to the
Picks:

- model.json: the frozen Model Version's parameters (feature order, the
  imputer's medians, the scaler's mean and scale, coefficients, intercept);
- form.json: each team's 2026-27 form, as the matchup row's inputs and the
  team-stats panel's numbers.

Both come from the same code the Python predictor uses (frozenModel, liveForm,
featureEngineering), so they can't drift from it.

    cd backend && python browserFiles.py    # rewrite the browser's parity fixture

The fixture (frontend/src/matchupParity.json) holds published files built from
test data and the Python frozen model's probability for a fixed set of
matchups, so the
browser's arithmetic is checked against Python's (frontend/src/matchup.test.js).
"""

import json
import math

import numpy as np

from espnFeed import ESPN_TEAMS
from featureEngineering import MATCHUP_INPUTS, MODEL_FEATURES, matchup_features
from frozenModel import load_picking_model, model_version
from liveFiles import BACKEND_DIR
from liveForm import (LIVE_SEASON, TEAM_GAMES_COLUMNS, read_csv, team_form, team_panel,
                      team_state, team_stats)

NBA_TEAM_IDS = sorted(nba_id for nba_id, _ in ESPN_TEAMS.values())

PARITY_FIXTURE = BACKEND_DIR.parent / 'frontend' / 'src' / 'matchupParity.json'
PARITY_TEAM_GAMES = BACKEND_DIR / 'test_data' / 'team_games_2026_27_through_20261128.csv'
# Full form, and opening-week form where most inputs are missing and imputed.
PARITY_FORMS = ['2026-11-28', '2026-10-21']


def model_file(model, version):
    """The frozen logistic regression pipeline's parameters, in MODEL_FEATURES order."""
    imputer, scaler, logreg = (model.named_steps[name] for name in
                               ('simpleimputer', 'standardscaler', 'logisticregression'))
    return {
        'model_version': version,
        'features': list(MODEL_FEATURES),
        'medians': imputer.statistics_.tolist(),
        'means': scaler.mean_.tolist(),
        'scales': scaler.scale_.tolist(),
        'coefficients': logreg.coef_[0].tolist(),
        'intercept': float(logreg.intercept_[0]),
    }


def _number(value):
    """JSON has no NaN: a missing input is null, which the browser imputes."""
    value = float(value)
    return None if math.isnan(value) else value


def form_file(team_games):
    """Every team's form going into its next game, built from the 2026-27 team games."""
    state, latest = team_state(team_games)
    panel = team_panel(team_games)
    return {
        'season': LIVE_SEASON,
        'through': max(latest.values()).isoformat() if latest else None,
        'teams': {
            str(nba_id): {
                'inputs': {c: _number(v) for c, v in
                           team_form(state, nba_id)[MATCHUP_INPUTS].items()},
                'stats': team_stats(panel, nba_id),
            } for nba_id in NBA_TEAM_IDS
        },
    }


def parity_fixture():
    """Published files built from test data, and Python's probability for a fixed set of matchups."""
    model, version = load_picking_model(), model_version()
    all_games = read_csv(PARITY_TEAM_GAMES.read_text(encoding='utf-8'), TEAM_GAMES_COLUMNS,
                         PARITY_TEAM_GAMES)
    forms, cases = {}, []
    for through in PARITY_FORMS:
        games = all_games[all_games['GAME_DATE_REAL'] <= through]
        forms[through] = form_file(games)
        state, _ = team_state(games)
        # Each team at home to three others; test_browser_files.py covers every pairing.
        pairs = [(h, NBA_TEAM_IDS[(i + k) % len(NBA_TEAM_IDS)])
                 for i, h in enumerate(NBA_TEAM_IDS) for k in (1, 7, 15)]
        rows = [matchup_features(team_form(state, h), team_form(state, a)) for h, a in pairs]
        x = np.array([[row.get(f, np.nan) for f in MODEL_FEATURES] for row in rows], dtype=float)
        for (home, away), p in zip(pairs, model.predict_proba(x)[:, 1]):
            cases.append({'form': through, 'home': str(home), 'away': str(away),
                          'home_win_prob': float(p)})
    return {'model': model_file(model, version), 'forms': forms, 'cases': cases}


def json_text(data):
    """How the published files are written: indented, and never with NaN."""
    return json.dumps(data, indent=2, allow_nan=False) + '\n'


if __name__ == '__main__':
    # Compact: it is test data, not a file anyone reads diffs of.
    PARITY_FIXTURE.write_text(json.dumps(parity_fixture(), allow_nan=False, separators=(',', ':')),
                              encoding='utf-8')
    print(f'Wrote {PARITY_FIXTURE}')
