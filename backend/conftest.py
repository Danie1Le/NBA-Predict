"""Shared pytest setup. The test files also run without it, as plain scripts, only slower."""

import pandas as pd
import pytest

import liveForm


@pytest.fixture(autouse=True, scope='session')
def team_state_is_not_rebuilt_for_the_same_games():
    """
    Rebuilding every team's form was most of the suite's time: the daily-run
    tests did it 168 times for 19 different sets of team games (#70). It depends
    only on its arguments, so each distinct input is computed twice, which must
    agree exactly, and later calls get a copy of that result.
    """
    compute = liveForm.current_team_state
    first, confirmed = {}, set()

    def current_team_state(team_games, start_date):
        key = (start_date, tuple(map(str, team_games.dtypes)), team_games.to_csv())
        if key not in confirmed:
            state = compute(team_games, start_date=start_date)
            if key in first:
                pd.testing.assert_frame_equal(state, first[key], check_exact=True)
                confirmed.add(key)
            first[key] = state.copy()
            return state
        return first[key].copy()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(liveForm, 'current_team_state', current_team_state)
        yield
