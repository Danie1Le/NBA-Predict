"""
The daily run, driven through its entry point. Run: python test_daily_run.py
(also works under pytest)

Each test sets up a live data folder, a fixed clock and a fake feed that serves
recorded ESPN JSON from test_data/espn, runs one daily run, and checks the files
it leaves behind. Expected numbers are read by hand from the recorded JSON or
re-derived from raw rows, never copied from the code under test.

The recorded JSON was trimmed to the fields the adapter reads (ids, dates,
status, season, teams, scores and the team box-score statistics); nothing in
those fields was edited. Where a test needs a situation ESPN did not show on
those days (a missing box score, a preseason game), it changes a loaded copy in
the test and says so.
"""

import copy
import csv
import hashlib
import io
import json
import pickle
import sys
import tempfile
import warnings
from collections import Counter
from contextlib import redirect_stdout
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from confidence import confidence_label
from dailyRun import (LIVE_RECORD_FILE, PICK_COLUMNS, PICKS_FILE, RESULTS_FILE, _slates_to_fetch,
                      daily_run)
from espnFeed import FeedError
from featureEngineering import MODEL_FEATURES
from liveFiles import FORM_FILE, SKIPPED_FILE, season_of

warnings.filterwarnings('ignore')
ESPN = Path(__file__).resolve().parent / 'test_data' / 'espn'
# The live folder's 2026-27 team games.
TEAM_GAMES_FILE = 'team_games_2026_27.csv'

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')


def recorded(name):
    with open(ESPN / name, encoding='utf-8') as f:
        return json.load(f)


class FakeFeed:
    """
    Serves recorded scoreboards by ET date (YYYYMMDD) and summaries by event id.
    A date with no recording is an empty slate, as ESPN returns for a day off.
    """

    def __init__(self, scoreboards=None, summaries=None):
        self.scoreboards = {}
        self.summaries = {}
        for path in ESPN.glob('scoreboard_*.json'):
            self.scoreboards[path.stem.split('_')[1]] = recorded(path.name)
        for path in ESPN.glob('summary_*.json'):
            self.summaries[path.stem.split('_')[1]] = recorded(path.name)
        self.scoreboards.update(scoreboards or {})
        self.summaries.update(summaries or {})

    def scoreboard(self, day):
        return copy.deepcopy(self.scoreboards.get(day.strftime('%Y%m%d'), {'events': []}))

    def summary(self, event_id):
        return copy.deepcopy(self.summaries[event_id])


def utc(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def run(live, now, feed=None):
    return daily_run(lambda: utc(now), feed or FakeFeed(), live)


def read_rows(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def test_box_scores_map_into_the_training_columns():
    """
    MIA @ CLE on 2026-11-29 (event 401910054), read by hand from
    summary_401910054.json. CLE had 14 player turnovers plus 2 team turnovers;
    the training export's TOV counts only the players' 14.
    """
    with tempfile.TemporaryDirectory() as live:
        run(live, '2026-11-30T13:00:00')
        rows = [r for r in read_rows(Path(live) / TEAM_GAMES_FILE) if r['Game_ID'] == '401910054']

    assert len(rows) == 2, rows
    cle = next(r for r in rows if r['Team_ID'] == '1610612739')
    mia = next(r for r in rows if r['Team_ID'] == '1610612748')
    expected_cle = {
        'MATCHUP': 'CLE vs. MIA', 'WL': 'L', 'MIN': '240', 'GAME_DATE': 'NOV 29, 2026',
        'GAME_DATE_REAL': '2026-11-29', 'PTS': '119',
        'FGM': '43', 'FGA': '87', 'FG_PCT': '0.494', 'FG3M': '12', 'FG3A': '31',
        'FG3_PCT': '0.387', 'FTM': '21', 'FTA': '28', 'FT_PCT': '0.75',
        'OREB': '10', 'DREB': '23', 'REB': '33', 'AST': '30', 'STL': '12', 'BLK': '2',
        'TOV': '14', 'PF': '26',
    }
    expected_mia = {
        'MATCHUP': 'MIA @ CLE', 'WL': 'W', 'MIN': '240', 'GAME_DATE_REAL': '2026-11-29',
        'PTS': '124', 'FGM': '42', 'FGA': '81', 'FG_PCT': '0.519', 'FG3M': '14',
        'FG3A': '31', 'FG3_PCT': '0.452', 'FTM': '26', 'FTA': '30', 'FT_PCT': '0.867',
        'OREB': '11', 'DREB': '29', 'REB': '40', 'AST': '27', 'STL': '7', 'BLK': '4',
        'TOV': '20', 'PF': '26',
    }
    for row, expected in ((cle, expected_cle), (mia, expected_mia)):
        wrong = {k: (row.get(k), v) for k, v in expected.items() if row.get(k) != v}
        assert not wrong, f'{row["MATCHUP"]}: (written, expected) {wrong}'


# ---------------------------------------------------------------- the morning of 2026-11-30
#
# The live folder starts with every 2026-27 game through 2026-11-28 (a fixture
# the adapter built from ESPN, see STARTING_TEAM_GAMES). Yesterday's Slate
# (2026-11-29, ten finals) and today's (2026-11-30, seven games) are recorded.

STARTING_TEAM_GAMES = Path(__file__).resolve().parent / 'test_data' / \
    'team_games_2026_27_through_20261128.csv'
TODAY = ['401910061', '401910062', '401910063', '401910064', '401910065', '401910066',
         '401910067']   # in Tip-off order
YESTERDAY = ['401910051', '401910052', '401910053', '401910054', '401910055', '401910056',
             '401910057', '401910058', '401910059', '401910060']


def starting_live_folder(tmp):
    live = Path(tmp) / 'live'
    live.mkdir()
    (live / TEAM_GAMES_FILE).write_bytes(STARTING_TEAM_GAMES.read_bytes())
    return live


def today_before_tip_off():
    """
    2026-11-30's scoreboard was recorded after the first four games had tipped
    off. This is the same Slate as it looked that morning: those four get the
    scheduled status the other three carry, and a score of 0.
    """
    board = recorded('scoreboard_20261130.json')
    scheduled = next(e['status'] for e in board['events']
                     if e['status']['type']['name'] == 'STATUS_SCHEDULED')
    for event in board['events']:
        event['status'] = copy.deepcopy(scheduled)
        competition = event['competitions'][0]
        competition['status'] = copy.deepcopy(scheduled)
        for competitor in competition['competitors']:
            competitor['score'] = '0'
            competitor.pop('winner', None)
    return board


def morning_feed(today=None, **summaries):
    return FakeFeed(scoreboards={'20261130': today or today_before_tip_off()},
                    summaries=summaries)


def file_bytes(folder):
    return {p.name: p.read_bytes() for p in Path(folder).iterdir()}


def committed_model_sha256():
    return hashlib.sha256((Path(__file__).resolve().parent / 'frozen' /
                           'logreg-2024-25.pkl').read_bytes()).hexdigest()


def fixture_rows():
    return read_rows(STARTING_TEAM_GAMES)


def test_yesterdays_finals_join_the_form_and_todays_games_are_picked():
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        before = (live / TEAM_GAMES_FILE).read_bytes()
        run(live, '2026-11-30T15:00:00', morning_feed())
        after = (live / TEAM_GAMES_FILE).read_bytes()
        team_games = read_rows(live / TEAM_GAMES_FILE)
        picks = read_rows(live / PICKS_FILE)

    assert after.startswith(before), 'existing team-game rows were rewritten'
    added = team_games[len(fixture_rows()):]
    assert sorted({r['Game_ID'] for r in added}) == YESTERDAY, sorted({r['Game_ID'] for r in added})
    assert len(added) == 20

    assert [p['GAME_ID'] for p in picks] == TODAY
    first = picks[0]   # WSH @ CHA, 7:00 PM ET
    assert (first['HOME_TEAM'], first['AWAY_TEAM']) == ('CHA', 'WAS')
    assert (first['HOME_TEAM_ID'], first['AWAY_TEAM_ID']) == ('1610612766', '1610612764')
    assert first['TIP_OFF_UTC'] == '2026-12-01T00:00:00Z'
    assert first['PUBLISHED_UTC'] == '2026-11-30T15:00:00Z'
    assert first['SEASON_TYPE'] == 'regular-season'

    # Form includes last night: DET played (and lost to ORL) on 2026-11-29.
    det = next(p for p in picks if p['HOME_TEAM'] == 'DET')
    det_before = [r for r in fixture_rows() if r['Team_ID'] == '1610612765']
    assert det['HOME_LATEST_GAME'] == '2026-11-29'
    assert int(det['HOME_GAMES_PLAYED']) == len(det_before) + 1

    for pick in picks:
        p = float(pick['HOME_WIN_PROB'])
        assert 0 < p < 1
        assert pick['PICKED_WINNER'] == (pick['HOME_TEAM'] if p >= 0.5 else pick['AWAY_TEAM'])


def test_every_pick_carries_the_committed_model_version():
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', morning_feed())
        picks = read_rows(live / PICKS_FILE)
    assert picks
    assert {p['MODEL_VERSION'] for p in picks} == {committed_model_sha256()}


def test_a_picks_stored_inputs_reproduce_its_probability():
    """ADR-0004: the committed model, fed a Pick's stored values, gives its probability."""
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', morning_feed())
        picks = pd.read_csv(live / PICKS_FILE)

    assert all(f in picks.columns for f in MODEL_FEATURES), 'a model input has no column'
    with open(Path(__file__).resolve().parent / 'frozen' / 'logreg-2024-25.pkl', 'rb') as f:
        model = pickle.load(f)
    again = model.predict_proba(picks[MODEL_FEATURES].values.astype(float))[:, 1]
    gap = np.abs(again - picks['HOME_WIN_PROB'].values).max()
    assert gap < 1e-12, f'stored inputs give probabilities up to {gap:.2e} away from the Pick'
    # Inputs that were all blank would also reproduce; form must be real.
    assert picks[MODEL_FEATURES].notna().all().all()


def test_a_game_at_or_past_tip_off_gets_no_pick():
    # 8:00 PM ET: two games tip off right now and one at 10:00 PM. Every game
    # still reads as scheduled, so only the clock can hold them back.
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-12-01T01:00:00', morning_feed())
        picks = read_rows(live / PICKS_FILE)
    assert [p['GAME_ID'] for p in picks] == ['401910067']

    # As recorded: four games in progress, two at Tip-off, one to come.
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-12-01T01:00:00', FakeFeed())
        picks = read_rows(live / PICKS_FILE)
    assert [p['GAME_ID'] for p in picks] == ['401910067']


def test_a_run_from_00_00_to_03_59_utc_works_on_the_previous_eastern_evenings_slate():
    """
    The hourly schedule (#61) runs until 03:07 UTC, which is still the evening
    before in ET. At 02:07 UTC on Dec 1 (9:07 PM ET on Nov 30) the Slate is
    Nov 30: its 10:00 PM game is picked, and none of Dec 1's games, though
    they are recorded and scheduled. At 03:59:59 UTC the Slate is still Nov 30.
    """
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        report = run(live, '2026-12-01T02:07:00')
        picks = [p['GAME_ID'] for p in read_rows(live / PICKS_FILE)]
    assert report['today'] == '2026-11-30'
    assert '2026-12-01' not in report['slates_fetched'], report['slates_fetched']
    assert picks == ['401910067'], picks

    with tempfile.TemporaryDirectory() as tmp:
        report = run(starting_live_folder(tmp), '2026-12-01T03:59:59')
    assert report['today'] == '2026-11-30'
    assert report['picks_added'] == []


def test_a_game_tipping_off_within_the_publish_margin_gets_no_pick():
    """
    A Pick is published only for a game at least 10 minutes from Tip-off, so a
    push retried a few times still lands before it. At 6:51 PM ET the two
    7:00 PM games are 9 minutes away; the 7:30 PM games are 39.
    """
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-30T23:51:00', morning_feed())
        picks = [p['GAME_ID'] for p in read_rows(live / PICKS_FILE)]
    assert picks == TODAY[2:], picks

    # Exactly 10 minutes before Tip-off is still in time.
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-30T23:50:00', morning_feed())
        picks = [p['GAME_ID'] for p in read_rows(live / PICKS_FILE)]
    assert picks == TODAY, picks


def test_a_second_run_only_adds_picks_for_games_without_one():
    """
    Hourly runs on one Slate (#61): the 11:07 UTC run picks the five games
    ESPN lists, the 12:07 run adds the two listed late, and later runs that
    day, one at 01:07 UTC with games in progress included, change nothing.
    That run knows ESPN's names for a break in play, so it warns about nothing.
    """
    early = today_before_tip_off()
    early['events'] = early['events'][:5]   # ESPN listed two games late
    evening = recorded('scoreboard_20261130.json')   # four games in progress
    playing = [e for e in evening['events']
               if e['status']['type']['name'] == 'STATUS_IN_PROGRESS']
    for event, name in zip(playing, ('STATUS_HALFTIME', 'STATUS_END_PERIOD')):
        event['status']['type']['name'] = name
        event['competitions'][0]['status']['type']['name'] = name
    printed = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-30T11:07:00', morning_feed(early))
        first = file_bytes(live)
        run(live, '2026-11-30T12:07:00', morning_feed())
        second = file_bytes(live)
        run(live, '2026-11-30T13:07:00', morning_feed())
        third = file_bytes(live)
        with redirect_stdout(printed):
            run(live, '2026-12-01T01:07:00', FakeFeed(scoreboards={'20261130': evening}))
        night = file_bytes(live)
        picks = read_rows(live / PICKS_FILE)

    assert second[PICKS_FILE].startswith(first[PICKS_FILE]), 'an existing Pick row changed'
    assert [p['GAME_ID'] for p in picks] == TODAY
    assert [p['PUBLISHED_UTC'] for p in picks] == ['2026-11-30T11:07:00Z'] * 5 + \
        ['2026-11-30T12:07:00Z'] * 2
    assert second[TEAM_GAMES_FILE] == first[TEAM_GAMES_FILE], 'yesterday was added twice'
    assert third == second, 'a run with nothing new changed a file'
    assert night == second, 'a run during the games changed a file'
    assert 'WARNING' not in printed.getvalue(), printed.getvalue()


def test_a_game_postponed_before_tip_off_gets_no_pick():
    """
    The status is the one ESPN gave CHA @ LAC on 2025-01-11
    (samples of event 401705104), put on tonight's SAC game.
    """
    postponed = {'clock': 0.0, 'displayClock': '0.0', 'period': 0, 'type': {
        'id': '6', 'name': 'STATUS_POSTPONED', 'state': 'post', 'completed': False,
        'description': 'Postponed', 'detail': 'Postponed', 'shortDetail': 'Postponed'}}
    today = today_before_tip_off()
    event = next(e for e in today['events'] if e['id'] == '401910067')
    event['status'] = copy.deepcopy(postponed)
    event['competitions'][0]['status'] = copy.deepcopy(postponed)
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', morning_feed(today))
        picks = read_rows(live / PICKS_FILE)
    assert [p['GAME_ID'] for p in picks] == TODAY[:-1]


def test_preseason_and_all_star_games_are_skipped():
    """
    ESPN showed none of these on these days, so a copy of the recorded Slates
    is relabelled the way ESPN labels them (season.type, the competition type,
    the Cup's note headline).
    """
    today = today_before_tip_off()
    events = {e['id']: e for e in today['events']}
    events['401910061']['season'] = {'year': 2027, 'type': 1, 'slug': 'preseason'}
    star = events['401910062']['competitions'][0]
    star['type'] = {'id': '4', 'abbreviation': 'ALLSTAR'}
    star['notes'] = [{'type': 'event', 'headline': 'NBA All-Star - Round Robin'}]
    for competitor, name in zip(star['competitors'], ('STARS', 'STRIPES')):
        competitor['team'] = {'id': '9999' + name[-1], 'abbreviation': name, 'displayName': name}
    events['401910063']['competitions'][0]['notes'] = [
        {'type': 'event', 'headline': 'NBA Cup - Quarterfinals'}]
    events['401910064']['season'] = {'year': 2027, 'type': 5, 'slug': 'play-in-season'}
    events['401910065']['season'] = {'year': 2027, 'type': 3, 'slug': 'post-season'}

    yesterday = recorded('scoreboard_20261129.json')
    for event in yesterday['events']:
        if event['id'] == '401910051':
            event['season'] = {'year': 2027, 'type': 1, 'slug': 'preseason'}

    feed = FakeFeed(scoreboards={'20261130': today, '20261129': yesterday})
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', feed)
        picks = {p['GAME_ID']: p['SEASON_TYPE'] for p in read_rows(live / PICKS_FILE)}
        recorded_games = {r['Game_ID'] for r in read_rows(live / TEAM_GAMES_FILE)}

    assert picks == {'401910063': 'nba-cup', '401910064': 'play-in', '401910065': 'playoffs',
                     '401910066': 'regular-season', '401910067': 'regular-season'}, picks
    assert '401910051' not in recorded_games, 'a preseason game entered 2026-27 form'
    assert '401910052' in recorded_games


def _last_game_before(team_id, rows):
    dates = [r['GAME_DATE_REAL'] for r in rows if r['Team_ID'] == team_id]
    return date.fromisoformat(max(dates)) if dates else None


def test_rest_and_back_to_back_come_from_the_schedule():
    """
    Re-derived from the raw rows: each team's latest game in the starting
    fixture, or 2026-11-29 if it was on yesterday's Slate. Rest caps at 7.
    """
    played_yesterday = set()
    for event in recorded('scoreboard_20261129.json')['events']:
        for competitor in event['competitions'][0]['competitors']:
            played_yesterday.add(competitor['team']['abbreviation'])
    espn_abbr = {'WAS': 'WSH', 'SAS': 'SA', 'NOP': 'NO', 'NYK': 'NY', 'GSW': 'GS', 'UTA': 'UTAH'}

    def rest(abbr, team_id):
        if espn_abbr.get(abbr, abbr) in played_yesterday:
            return 1
        return min(7, (date(2026, 11, 30) - _last_game_before(team_id, fixture_rows())).days)

    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', morning_feed())
        picks = read_rows(live / PICKS_FILE)

    back_to_backs = 0
    for p in picks:
        home, away = rest(p['HOME_TEAM'], p['HOME_TEAM_ID']), rest(p['AWAY_TEAM'], p['AWAY_TEAM_ID'])
        assert float(p['D_REST']) == home - away, (p['HOME_TEAM'], p['AWAY_TEAM'], p['D_REST'])
        assert float(p['D_B2B']) == (home == 1) - (away == 1), (p['HOME_TEAM'], p['D_B2B'])
        back_to_backs += (home == 1) + (away == 1)
    # DEN, DET, LAL, BOS, SA, SAC and NO all played the night before.
    assert back_to_backs == 7, back_to_backs


def test_elo_for_2026_27_starts_at_1500():
    """With no 2026-27 games yet, every team rates 1500, whatever it did in 2024-25."""
    feed = FakeFeed(scoreboards={'20261130': today_before_tip_off(), '20261129': {'events': []}})
    with tempfile.TemporaryDirectory() as tmp:
        run(tmp, '2026-11-30T15:00:00', feed)
        picks = read_rows(Path(tmp) / PICKS_FILE)
    assert len(picks) == 7
    for p in picks:
        assert float(p['D_ELO_PRE']) == 0.0
        assert abs(float(p['ELO_EXP_HOME']) - 1 / (1 + 10 ** (-40 / 400))) < 1e-12
        assert abs(float(p['ELO_EXP_SLOW']) - 1 / (1 + 10 ** (-100 / 400))) < 1e-12
        assert p['HOME_GAMES_PLAYED'] == p['AWAY_GAMES_PLAYED'] == '0'
        assert p['HOME_LATEST_GAME'] == p['AWAY_LATEST_GAME'] == ''


def test_a_missing_box_score_still_gets_a_pick_that_records_its_form():
    """
    LAL @ MEM on 2026-11-29 (401910051) is served the way ESPN serves a game
    with no box score: boxscoreAvailable false, source "none", no statistics.
    """
    summary = recorded('summary_401910051.json')
    summary['header']['competitions'][0]['boxscoreAvailable'] = False
    summary['header']['competitions'][0]['boxscoreSource'] = 'none'
    for team in summary['boxscore']['teams']:
        team['statistics'] = []

    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        report = run(live, '2026-11-30T15:00:00', morning_feed(**{'401910051': summary}))
        picks = read_rows(live / PICKS_FILE)
        recorded_games = {r['Game_ID'] for r in read_rows(live / TEAM_GAMES_FILE)}

    assert report['missing_box_scores'] == ['401910051']
    assert '401910051' not in recorded_games
    assert len(recorded_games & set(YESTERDAY)) == 9
    lal = next(p for p in picks if p['AWAY_TEAM'] == 'LAL')   # LAL @ HOU tonight
    lal_rows = [r for r in fixture_rows() if r['Team_ID'] == '1610612747']
    assert int(lal['AWAY_GAMES_PLAYED']) == len(lal_rows)
    assert lal['AWAY_LATEST_GAME'] == max(r['GAME_DATE_REAL'] for r in lal_rows)
    # LAL still played last night, so it is still on a back-to-back.
    hou_rest = min(7, (date(2026, 11, 30) - _last_game_before('1610612745', fixture_rows())).days)
    assert float(lal['D_B2B']) == (hou_rest == 1) - 1


def test_a_box_score_that_does_not_add_up_is_treated_as_missing():
    """
    LAL @ MEM on 2026-11-29 (401910051) is served with one more field goal for
    each team than ESPN recorded, so shooting no longer adds up to the score.
    That game's box score is left out with a warning; the run goes on, and
    the next run tries it again, as its Slate is still the latest recorded.
    """
    summary = recorded('summary_401910051.json')
    for team in summary['boxscore']['teams']:
        for stat in team['statistics']:
            if stat['name'] == 'fieldGoalsMade-fieldGoalsAttempted':
                made, attempted = stat['displayValue'].split('-')
                stat['displayValue'] = f'{int(made) + 1}-{attempted}'

    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        printed = io.StringIO()
        with redirect_stdout(printed):
            report = run(live, '2026-11-30T15:00:00', morning_feed(**{'401910051': summary}))
        picks = read_rows(live / PICKS_FILE)
        results = {r['GAME_ID'] for r in read_rows(live / RESULTS_FILE)}
        recorded_games = {r['Game_ID'] for r in read_rows(live / TEAM_GAMES_FILE)}
        later = run(live, '2026-12-01T15:00:00', FakeFeed())

    assert report['missing_box_scores'] == ['401910051']
    assert 'WARNING' in printed.getvalue() and '401910051' in printed.getvalue(), \
        printed.getvalue()
    assert '401910051' not in recorded_games
    assert len(recorded_games & set(YESTERDAY)) == 9
    assert '401910051' in results, 'the final score is still recorded'
    assert [p['GAME_ID'] for p in picks] == TODAY
    lal = next(p for p in picks if p['AWAY_TEAM'] == 'LAL')   # LAL @ HOU tonight
    lal_rows = [r for r in fixture_rows() if r['Team_ID'] == '1610612747']
    assert int(lal['AWAY_GAMES_PLAYED']) == len(lal_rows)
    # Its Slate is still the latest recorded, so the box score ESPN has fixed by then is added.
    assert later['team_games_added'] == 1, later


# ---------------------------------------------------------------- scoring and the Live Record

def slate_before_tip_off(day):
    """A recorded Slate as it looked that morning: every game scheduled, scores 0."""
    board = recorded(f'scoreboard_{day}.json')
    scheduled = {'clock': 0.0, 'displayClock': '0.0', 'period': 0, 'type': {
        'id': '1', 'name': 'STATUS_SCHEDULED', 'state': 'pre', 'completed': False,
        'description': 'Scheduled', 'detail': 'Scheduled', 'shortDetail': 'Scheduled'}}
    for event in board['events']:
        event['status'] = copy.deepcopy(scheduled)
        competition = event['competitions'][0]
        competition['status'] = copy.deepcopy(scheduled)
        for competitor in competition['competitors']:
            competitor['score'] = '0'
            competitor.pop('winner', None)
    return board


def read_live_record(live):
    with open(Path(live) / LIVE_RECORD_FILE, encoding='utf-8') as f:
        return json.load(f)


def test_last_nights_picks_are_scored_before_todays_are_picked():
    """
    The morning of 2026-11-29 picks that night's ten games; the next morning
    scores them from the recorded finals and picks 2026-11-30's seven.
    Scores read by hand from scoreboard_20261129.json.
    """
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-29T15:00:00',
            FakeFeed(scoreboards={'20261129': slate_before_tip_off('20261129')}))
        assert not (live / RESULTS_FILE).exists() or not read_rows(live / RESULTS_FILE)
        run(live, '2026-11-30T15:00:00', morning_feed())
        results = {r['GAME_ID']: r for r in read_rows(live / RESULTS_FILE)}
        record = read_live_record(live)

    assert sorted(results) == YESTERDAY
    cle = results['401910054']   # MIA 124 @ CLE 119
    assert (cle['STATUS'], cle['HOME_POINTS'], cle['AWAY_POINTS'], cle['HOME_WON']) == \
        ('final', '119', '124', '0')
    sas = results['401910052']   # BOS 105 @ SA 126
    assert (sas['STATUS'], sas['HOME_POINTS'], sas['AWAY_POINTS'], sas['HOME_WON']) == \
        ('final', '126', '105', '1')

    assert record['as_of'] == '2026-11-30'
    [version] = record['model_versions']
    assert version['model_version'] == committed_model_sha256()
    assert version['scored_games'] == 10
    assert [p['game_id'] for p in record['today']] == TODAY
    assert all(p['result'] is None for p in record['today'])
    assert sorted(p['game_id'] for p in record['recent']) == YESTERDAY
    mia = next(p for p in record['recent'] if p['game_id'] == '401910054')
    assert mia['result']['home_points'] == 119 and mia['result']['away_points'] == 124
    assert mia['result']['winner'] == 'MIA'
    assert mia['result']['correct'] == (mia['picked_winner'] == 'MIA')


FRONTEND_SRC = Path(__file__).resolve().parent.parent / 'frontend' / 'src'


def assert_same_keys(fixture, real, where):
    """
    Every object in fixture has exactly the keys of its counterpart in real, all
    the way down; a list's items are matched to real's first. A null on either
    side matches anything, since most fields are nullable.
    """
    if fixture is None or real is None:
        return
    if isinstance(real, dict):
        assert isinstance(fixture, dict), (where, fixture)
        assert fixture.keys() == real.keys(), (where, sorted(fixture.keys() ^ real.keys()))
        for key in real:
            assert_same_keys(fixture[key], real[key], f'{where}.{key}')
    elif isinstance(real, list) and real:
        assert isinstance(fixture, list), (where, fixture)
        for i, item in enumerate(fixture):
            assert_same_keys(item, real[0], f'{where}[{i}]')


def test_the_sites_hand_made_summaries_have_the_daily_runs_shape():
    """
    The frontend's tests run on hand-made summaries, liveRecordFixture.json and
    tonightFixture.json (a list of Picks). If the summary gains, loses or renames
    a field, this fails until the fixtures follow (#49).
    """
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-29T15:00:00',
            FakeFeed(scoreboards={'20261129': slate_before_tip_off('20261129')}))
        run(live, '2026-11-30T15:00:00', morning_feed())
        real = read_live_record(live)
    scored_pick = real['recent'][0]
    assert scored_pick['result'] and scored_pick['contributions'] and real['model_versions']

    fixture = lambda name: json.loads((FRONTEND_SRC / name).read_text(encoding='utf-8'))
    assert_same_keys(fixture('liveRecordFixture.json'), real, 'liveRecordFixture')
    assert_same_keys(fixture('tonightFixture.json'), [scored_pick], 'tonightFixture')


def test_a_quiet_day_changes_only_the_check():
    """
    The summary is dated by its latest data, not by the run, so a day with
    nothing to score or pick changes only the Slate it records as checked, and
    a second run that day changes no file, so the job makes no commit.
    2026-11-29's games are picked, scored the next morning (a day with no
    games), and the morning after that is quiet too.
    """
    no_games = {'events': []}
    quiet_feed = FakeFeed(scoreboards={'20261130': no_games, '20261201': no_games})
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-29T15:00:00',
            FakeFeed(scoreboards={'20261129': slate_before_tip_off('20261129')}))
        run(live, '2026-11-30T15:00:00', FakeFeed(scoreboards={'20261130': no_games}))
        scored = file_bytes(live)
        record = read_live_record(live)
        run(live, '2026-12-01T15:00:00', quiet_feed)
        quiet = file_bytes(live)
        quiet_record = read_live_record(live)
        run(live, '2026-12-01T16:00:00', quiet_feed)
        again = file_bytes(live)

    assert record['as_of'] == '2026-11-29'
    assert record['model_versions'][0]['as_of'] == '2026-11-29'
    assert [p['game_id'] for p in record['today']] == [p['GAME_ID'] for p in
                                                        read_rows_from(scored[PICKS_FILE])]
    assert record['checked'] == {'date': '2026-11-30', 'games': 0}
    assert quiet_record == {**record, 'checked': {'date': '2026-12-01', 'games': 0}}
    assert {k for k in quiet if quiet[k] != scored[k]} == {LIVE_RECORD_FILE}
    assert again == quiet, 'a second run on a quiet day changed a file'


# ---------------------------------------------------------------- the check of today's Slate (#63)

def checked_after(now, feed=None):
    """What a run at `now` on the starting folder records as checked."""
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, now, feed)
        return read_live_record(live)['checked']


def test_the_summary_records_the_slate_checked_and_its_games_even_with_no_pick():
    """
    2026-11-30 has seven games. The morning run counts them with their Picks; a
    first run at 11 PM ET, after every Tip-off, still counts them without one.
    """
    assert checked_after('2026-11-30T15:00:00', morning_feed()) == \
        {'date': '2026-11-30', 'games': 7}
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        report = run(live, '2026-12-01T04:00:00', morning_feed())
        record = read_live_record(live)
    assert report['picks_added'] == []
    assert record['checked'] == {'date': '2026-11-30', 'games': 7}
    assert record['as_of'] is None


def test_only_counting_games_still_to_be_played_are_checked():
    """A preseason game doesn't count, and a postponed game is no longer on the Slate."""
    board = today_before_tip_off()
    board['events'][0]['season']['type'] = 1
    status = board['events'][1]['competitions'][0]['status']['type']
    status.update(name='STATUS_POSTPONED', state='post', description='Postponed')
    board['events'][1]['status'] = board['events'][1]['competitions'][0]['status']
    assert checked_after('2026-11-30T15:00:00', morning_feed(board)) == \
        {'date': '2026-11-30', 'games': 5}


def test_the_checked_date_turns_over_at_midnight_eastern_time():
    """05:00 UTC in winter, 04:00 UTC once clocks go forward on 2027-03-14."""
    assert checked_after('2026-12-01T04:59:59')['date'] == '2026-11-30'
    assert checked_after('2026-12-01T05:00:00')['date'] == '2026-12-01'

    sunday = date(2027, 3, 14)
    feed = season_feed(sunday, moved(today_before_tip_off(), shift_to(sunday), 2027),
                       moved(recorded('scoreboard_20261129.json'), shift_to(sunday), 2027))
    assert checked_after('2027-03-14T04:59:59', feed)['date'] == '2027-03-13'
    assert checked_after('2027-03-14T05:00:00', feed) == {'date': '2027-03-14', 'games': 7}
    assert checked_after('2027-03-15T03:59:59', feed) == {'date': '2027-03-14', 'games': 7}
    assert checked_after('2027-03-15T04:00:00', feed) == {'date': '2027-03-15', 'games': 0}


def test_the_offseason_records_no_check_so_it_makes_no_daily_commit():
    """
    The starting folder's last game is 2026-11-28. With no game for more than
    14 days (the page's cutoff in Tonight.js) the season is over: the check is
    cleared once, then a run on a new day changes no file. A new season's
    October, before its first game, is the same.
    """
    off = FakeFeed()
    off.scoreboards = {}
    assert checked_after('2026-12-12T15:00:00', off) == {'date': '2026-12-12', 'games': 0}
    for first, next_day in [('2026-12-13T15:00:00', '2026-12-14T15:00:00'),
                            ('2027-10-05T15:00:00', '2027-10-06T15:00:00')]:
        with tempfile.TemporaryDirectory() as tmp:
            live = starting_live_folder(tmp)
            run(live, first, off)
            assert read_live_record(live)['checked'] is None
            before = file_bytes(live)
            run(live, next_day, off)
            assert file_bytes(live) == before, next_day


def read_rows_from(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8'))))


def test_a_postponed_game_becomes_a_void_pick_and_its_rescheduled_game_is_picked():
    """
    SA's home game with BOS on 2026-11-29 (401910052) is picked that morning,
    then postponed. The status is the one ESPN gave CHA @ LAC on 2025-01-11
    (event 401705104). As ESPN does, the makeup game is a new event, here
    401910152 on 2026-12-01's Slate, noted "Rescheduled from Nov 29".
    """
    postponed = {'clock': 0.0, 'displayClock': '0.0', 'period': 0, 'type': {
        'id': '6', 'name': 'STATUS_POSTPONED', 'state': 'post', 'completed': False,
        'description': 'Postponed', 'detail': 'Postponed', 'shortDetail': 'Postponed'}}
    night = recorded('scoreboard_20261129.json')
    event = next(e for e in night['events'] if e['id'] == '401910052')
    event['status'] = copy.deepcopy(postponed)
    event['competitions'][0]['status'] = copy.deepcopy(postponed)
    for competitor in event['competitions'][0]['competitors']:
        competitor['score'] = '0'
        competitor.pop('winner', None)

    makeup_slate = recorded('scoreboard_20261201.json')
    makeup = copy.deepcopy(makeup_slate['events'][0])
    makeup['id'] = makeup['competitions'][0]['id'] = '401910152'
    makeup['date'] = makeup['competitions'][0]['date'] = '2026-12-02T00:30Z'
    makeup['competitions'][0]['notes'] = [{'type': 'event', 'headline': 'Rescheduled from Nov 29'}]
    for competitor in makeup['competitions'][0]['competitors']:
        espn_id, abbreviation = ('24', 'SA') if competitor['homeAway'] == 'home' else ('2', 'BOS')
        competitor['team'] = {'id': espn_id, 'abbreviation': abbreviation}
    makeup_slate['events'].append(makeup)

    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-29T15:00:00',
            FakeFeed(scoreboards={'20261129': slate_before_tip_off('20261129')}))
        run(live, '2026-11-30T15:00:00', FakeFeed(scoreboards={
            '20261129': night, '20261130': today_before_tip_off()}))
        after_postponement = read_live_record(live)
        # 2026-11-30's recording has games still on, which would hold their teams' Picks.
        run(live, '2026-12-01T15:00:00', FakeFeed(scoreboards={
            '20261130': {'events': []}, '20261201': makeup_slate}))
        picks = [p['GAME_ID'] for p in read_rows(live / PICKS_FILE)]
        results = {r['GAME_ID']: r for r in read_rows(live / RESULTS_FILE)}
        record = read_live_record(live)

    assert picks.count('401910052') == 1, 'the Void Pick must stay in the Picks file'
    assert picks.count('401910152') == 1, 'the rescheduled game has no Pick'
    void = results['401910052']
    assert (void['STATUS'], void['HOME_POINTS'], void['AWAY_POINTS'], void['HOME_WON']) == \
        ('postponed', '', '', '')

    for summary in (after_postponement, record):
        [version] = summary['model_versions']
        assert version['scored_games'] == 9
        assert '401910052' not in [p['game_id'] for p in summary['recent']]
    # Never played, so it is neither covered nor missed.
    assert after_postponement['coverage'] == {'games': 9, 'with_pick': 9, 'not_counted': 0}
    assert '401910152' in [p['game_id'] for p in record['today']]


def test_a_pick_still_in_progress_at_one_run_is_scored_at_a_later_one():
    """
    MIN @ SAC on 2026-11-29 (401910060) is still being played when the next
    morning's run looks. Its Pick must still be scored once ESPN shows it
    final (MIN won 116-98).
    """
    in_progress = recorded('scoreboard_20261130.json')['events'][0]['status']
    night = recorded('scoreboard_20261129.json')
    event = next(e for e in night['events'] if e['id'] == '401910060')
    event['status'] = copy.deepcopy(in_progress)
    event['competitions'][0]['status'] = copy.deepcopy(in_progress)

    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-29T15:00:00',
            FakeFeed(scoreboards={'20261129': slate_before_tip_off('20261129')}))
        run(live, '2026-11-30T15:00:00', FakeFeed(scoreboards={
            '20261129': night, '20261130': today_before_tip_off()}))
        unscored = {r['GAME_ID'] for r in read_rows(live / RESULTS_FILE)}
        run(live, '2026-12-01T15:00:00', FakeFeed())
        results = {r['GAME_ID']: r for r in read_rows(live / RESULTS_FILE)}
        record = read_live_record(live)

    assert '401910060' not in unscored, 'a game in progress was given a result'
    sac = results['401910060']
    assert (sac['STATUS'], sac['HOME_POINTS'], sac['AWAY_POINTS'], sac['HOME_WON']) == \
        ('final', '98', '116', '0')
    [version] = record['model_versions']
    assert version['scored_games'] == 10
    assert '401910060' in [p['game_id'] for p in record['recent']]


def test_an_unscored_picks_slate_is_fetched_until_it_has_a_result():
    """
    A Pick from 2026-11-29 with later Slates already recorded, through
    2026-12-14, and more than the week every run fetches behind it: only the Pick
    itself makes a run go back for its game, and only until it has a result.
    """
    team_games = pd.DataFrame({'GAME_DATE_REAL': ['2026-11-29', '2026-12-14']})
    picks = pd.DataFrame({'GAME_ID': ['401910060'], 'TIP_OFF_UTC': ['2026-11-30T02:00:00Z']})
    today = date(2026, 12, 15)
    week = [f'2026-12-{day:02}' for day in range(8, 16)]

    def fetched(settled):
        days = _slates_to_fetch(team_games, season_of(today), today, picks,
                                pd.DataFrame({'GAME_ID': settled}), utc('2026-12-15T15:00:00'))
        return [d.isoformat() for d in days]

    assert fetched([]) == ['2026-11-29', *week]
    assert fetched(['401910060']) == week


def night_with(game_id, status_name, description):
    """2026-11-29's recorded finals with one game given another ESPN status, scores 0."""
    status = {'clock': 0.0, 'displayClock': '0.0', 'period': 0, 'type': {
        'id': '5', 'name': status_name, 'state': 'post', 'completed': True,
        'description': description, 'detail': description, 'shortDetail': description}}
    night = recorded('scoreboard_20261129.json')
    event = next(e for e in night['events'] if e['id'] == game_id)
    event['status'] = copy.deepcopy(status)
    event['competitions'][0]['status'] = copy.deepcopy(status)
    for competitor in event['competitions'][0]['competitors']:
        competitor['score'] = '0'
        competitor.pop('winner', None)
    return night


def test_a_canceled_or_forfeited_game_becomes_a_void_pick():
    """
    ESPN showed neither status on the recorded days (explore notes list them
    as unverified), so SA-BOS (401910052) is given each name in turn. Either
    way the game is over without being played: a Void Pick, recorded once.
    """
    for status_name, description, recorded_as in (
            ('STATUS_CANCELED', 'Canceled', 'canceled'),
            ('STATUS_FORFEIT', 'Forfeit', 'forfeit')):
        night = night_with('401910052', status_name, description)
        with tempfile.TemporaryDirectory() as tmp:
            live = starting_live_folder(tmp)
            run(live, '2026-11-29T15:00:00',
                FakeFeed(scoreboards={'20261129': slate_before_tip_off('20261129')}))
            run(live, '2026-11-30T15:00:00', FakeFeed(scoreboards={
                '20261129': night, '20261130': today_before_tip_off()}))
            results = {r['GAME_ID']: r for r in read_rows(live / RESULTS_FILE)}
            record = read_live_record(live)
            later = run(live, '2026-12-01T15:00:00', FakeFeed())

        void = results['401910052']
        assert (void['STATUS'], void['HOME_POINTS'], void['HOME_WON']) == (recorded_as, '', ''), \
            void
        [version] = record['model_versions']
        assert version['scored_games'] == 9, status_name
        assert later['results_added'] == [], (status_name, later)


def test_a_pick_with_no_result_a_week_after_tip_off_becomes_void():
    """
    MIN @ SAC (401910060, Tip-off 2026-11-30T02:00Z) never shows a result:
    ESPN keeps it suspended. Its Slate is refetched for 7 days after Tip-off,
    then the Pick is recorded with no result, void, once.
    """
    suspended = night_with('401910060', 'STATUS_SUSPENDED', 'Suspended')
    no_games = {'events': []}
    feed = FakeFeed(scoreboards={'20261129': suspended, '20261130': no_games,
                                 '20261201': no_games})
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-29T15:00:00',
            FakeFeed(scoreboards={'20261129': slate_before_tip_off('20261129')}))
        run(live, '2026-11-30T15:00:00', feed)
        day_six = run(live, '2026-12-06T15:00:00', feed)
        unsettled = {r['GAME_ID'] for r in read_rows(live / RESULTS_FILE)}
        day_seven = run(live, '2026-12-07T15:00:00', feed)
        results = {r['GAME_ID']: r for r in read_rows(live / RESULTS_FILE)}
        record = read_live_record(live)
        day_eight = run(live, '2026-12-08T15:00:00', feed)

    assert '2026-11-29' in day_six['slates_fetched']
    assert '401910060' not in unsettled
    assert day_seven['results_added'] == ['401910060'], day_seven
    sac = results['401910060']
    assert (sac['STATUS'], sac['HOME_POINTS'], sac['HOME_WON']) == ('no_result', '', ''), sac
    listed = next(p for p in record['today'] if p['game_id'] == '401910060')
    assert (listed['void'], listed['void_reason'], listed['result']) == (True, 'no_result', None)
    assert record['model_versions'][0]['scored_games'] == 9
    assert day_eight['results_added'] == [], day_eight


def test_an_unknown_espn_status_or_season_type_is_warned_about():
    """
    A status or season type the feed module doesn't know passes through, but
    the run says so, which also puts it in the bot's commit message.
    """
    night = night_with('401910060', 'STATUS_SUSPENDED', 'Suspended')
    next(e for e in night['events'] if e['id'] == '401910054')['season']['type'] = 9
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        printed = io.StringIO()
        with redirect_stdout(printed):
            run(live, '2026-11-30T15:00:00', FakeFeed(scoreboards={'20261129': night}))

    out = printed.getvalue()
    assert 'WARNING: unknown ESPN status STATUS_SUSPENDED for event 401910060' in out, out
    assert 'WARNING: unknown ESPN season type unknown-9 for event 401910054' in out, out
    # SAC plays again that night, so its Pick waits for the suspended game.
    assert 'WARNING: no Pick yet for event 401910067' in out, out
    assert out.count('WARNING') == 3, out


# A small hand-made record. Picks with made-up probabilities for 2026-11-29's
# games (outcomes from scoreboard_20261129.json) and one earlier game whose
# result is already committed. NEWER is a second Model Version.
NEWER = 'b' * 64
#  game id      tip-off (UTC)          published (UTC)        home   away   P(home)  version
HAND_PICKS = [
    ('401900001', '2026-11-29T00:30:00Z', '2026-11-28T15:00:00Z', 'BOS', 'NYK', 0.62, None),
    ('401910054', '2026-11-29T20:30:00Z', '2026-11-29T15:00:00Z', 'CLE', 'MIA', 0.70, None),
    ('401910051', '2026-11-29T21:00:00Z', '2026-11-29T15:00:00Z', 'MEM', 'LAL', 0.40, None),
    ('401910052', '2026-11-29T21:00:00Z', '2026-11-29T15:00:00Z', 'SAS', 'BOS', 0.65, None),
    ('401910056', '2026-11-29T23:00:00Z', '2026-11-29T15:00:00Z', 'NYK', 'ATL', 0.30, None),
    ('401910057', '2026-11-29T23:00:00Z', '2026-11-29T15:00:00Z', 'TOR', 'DEN', 0.55, None),
    ('401910058', '2026-11-29T23:00:00Z', '2026-11-29T15:30:00Z', 'POR', 'NOP', 0.60, NEWER),
    ('401910059', '2026-11-30T01:30:00Z', '2026-11-29T15:30:00Z', 'GSW', 'LAC', 0.45, NEWER),
]


def hand_made_live_folder(tmp, picks=HAND_PICKS):
    """The starting fixture plus these Picks and the earlier game's result (BOS 110, NYK 100)."""
    live = starting_live_folder(tmp)
    with open(live / PICKS_FILE, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, PICK_COLUMNS, lineterminator='\n')
        writer.writeheader()
        for game_id, tip_off, published, home, away, p, version in picks:
            row = {c: '' for c in PICK_COLUMNS}
            row.update({f: '0.0' for f in MODEL_FEATURES})
            row.update(GAME_ID=game_id, SEASON_TYPE='regular-season', TIP_OFF_UTC=tip_off,
                       PUBLISHED_UTC=published, HOME_TEAM=home, AWAY_TEAM=away,
                       HOME_WIN_PROB=repr(p), PICKED_WINNER=home if p >= 0.5 else away,
                       MODEL_VERSION=version or committed_model_sha256())
            writer.writerow(row)
    (live / RESULTS_FILE).write_text(
        'GAME_ID,STATUS,HOME_POINTS,AWAY_POINTS,HOME_WON\n401900001,final,110,100,1\n',
        encoding='utf-8')
    return live


def close(a, b, tol=1e-9):
    return a is not None and abs(a - b) < tol


def test_live_record_matches_hand_computed_values():
    with tempfile.TemporaryDirectory() as tmp:
        live = hand_made_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', morning_feed())
        record = read_live_record(live)

    frozen, newer = record['model_versions']
    assert frozen['model_version'] == committed_model_sha256()
    assert newer['model_version'] == NEWER
    assert record['home_baseline_probability'] == 0.541

    # Frozen version, by hand:
    #   BOS-NYK .62 BOS, home won  -> right, (1-.62)^2 = .1444
    #   CLE-MIA .70 CLE, away won  -> wrong, (0-.70)^2 = .49
    #   MEM-LAL .40 LAL, away won  -> right, .16
    #   SAS-BOS .65 SAS, home won  -> right, .1225
    #   NYK-ATL .30 ATL, away won  -> right, .09
    #   TOR-DEN .55 TOR, home won  -> right, .2025
    # 5 of 6 right; Brier 1.2094 / 6. Home won 3 of 6.
    # Home Baseline Brier: 3 x (1-.541)^2 + 3 x .541^2 = 1.510086, / 6.
    # Wilson 95%, 5 of 6, z = 1.96: centre (5/6 + z^2/12) / (1 + z^2/6) = .70322,
    # half-width z sqrt(5/216 + z^2/144) / (1 + z^2/6) = .26672.
    assert frozen['start_date'] == '2026-11-28'
    assert frozen['as_of'] == '2026-11-30'
    assert (frozen['scored_games'], frozen['correct']) == (6, 5)
    assert close(frozen['accuracy'], 5 / 6)
    assert close(frozen['brier'], 0.201566666666667)
    assert close(frozen['home_baseline']['accuracy'], 0.5)
    assert close(frozen['home_baseline']['brier'], 0.251681)
    low, high = frozen['accuracy_ci95']
    assert close(low, 0.43650, 1e-4) and close(high, 0.96995, 1e-4), (low, high)

    # Newer version: POR-NOP .60 POR, home won -> right, .16;
    # GSW-LAC .45 LAC, home won -> wrong, .3025. Wilson for 1 of 2: .5 -+ .40547.
    assert newer['start_date'] == '2026-11-29'
    assert (newer['scored_games'], newer['correct']) == (2, 1)
    assert close(newer['accuracy'], 0.5)
    assert close(newer['brier'], 0.23125)
    assert close(newer['home_baseline']['accuracy'], 1.0)
    assert close(newer['home_baseline']['brier'], 0.210681)
    low, high = newer['accuracy_ci95']
    assert close(low, 0.09453, 1e-4) and close(high, 0.90547, 1e-4), (low, high)


def test_each_model_versions_scored_games_are_split_by_confidence():
    """
    Counted by hand from HAND_PICKS, by the gap between the two teams' chances
    (#65). Frozen: .70 (wrong), .65 and .30 are High (.65's gap is a hair over
    .30 in floating point), .62 and .40 Medium, .55 Low. Newer: .60 is Medium,
    .45 (wrong) is Low, and none is High.
    """
    with tempfile.TemporaryDirectory() as tmp:
        live = hand_made_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', morning_feed())
        frozen, newer = read_live_record(live)['model_versions']

    assert frozen['by_confidence'] == [
        {'confidence': 'High', 'scored_games': 3, 'correct': 2},
        {'confidence': 'Medium', 'scored_games': 2, 'correct': 2},
        {'confidence': 'Low', 'scored_games': 1, 'correct': 1}]
    assert newer['by_confidence'] == [
        {'confidence': 'High', 'scored_games': 0, 'correct': 0},
        {'confidence': 'Medium', 'scored_games': 1, 'correct': 1},
        {'confidence': 'Low', 'scored_games': 1, 'correct': 0}]


def test_the_confidence_labels_change_past_gaps_of_30_and_15_points():
    """The edges the 2024-25 Backtest's 74% / 61% / 53% were measured with (README)."""
    labels = {0.651: 'High', 0.649: 'Medium', 0.576: 'Medium', 0.574: 'Low', 0.5: 'Low',
              0.426: 'Low', 0.424: 'Medium', 0.351: 'Medium', 0.349: 'High',
              # At the edges as floats round them; PredictionResult.test.js has the same.
              0.65: 'High', 0.35: 'High', 0.575: 'Low', 0.425: 'Low'}
    assert {p: confidence_label(p) for p in labels} == labels


def test_the_running_accuracy_has_a_point_per_scored_date():
    with tempfile.TemporaryDirectory() as tmp:
        live = hand_made_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', morning_feed())
        frozen, newer = read_live_record(live)['model_versions']

    # 2026-11-28: BOS-NYK right, home won. 2026-11-29 adds 4 right of 5, home won 2.
    assert [p['date'] for p in frozen['running_accuracy']] == ['2026-11-28', '2026-11-29']
    first, second = frozen['running_accuracy']
    assert first['scored_games'] == 1
    assert close(first['accuracy'], 1.0) and close(first['home_baseline_accuracy'], 1.0)
    assert second['scored_games'] == 6
    assert close(second['accuracy'], 5 / 6) and close(second['home_baseline_accuracy'], 0.5)
    assert [(p['date'], p['scored_games']) for p in newer['running_accuracy']] == \
        [('2026-11-29', 2)]


def test_a_pick_the_record_may_not_count_is_left_unscored():
    """
    Which Picks may be scored is passed in (the commit-time rule plugs in
    here). Leaving out CLE-MIA, the frozen version's one wrong call, gives
    5 right of 5.
    """
    with tempfile.TemporaryDirectory() as tmp:
        live = hand_made_live_folder(tmp)
        daily_run(lambda: utc('2026-11-30T15:00:00'), morning_feed(), live,
                  counted=lambda pick: pick['GAME_ID'] != '401910054')
        record = read_live_record(live)
    frozen = record['model_versions'][0]
    assert (frozen['scored_games'], frozen['correct']) == (5, 5)
    assert '401910054' not in [p['game_id'] for p in record['recent']]


# ---------------------------------------------------------------- games with no Pick (#64)

def test_the_summary_counts_the_games_over_since_picks_began_and_those_with_a_pick():
    """
    HAND_PICKS has Picks for 2026-11-28's game and 7 of 2026-11-29's ten, so 8
    of 11 games had one. Two results from before the first Pick, and
    2026-11-30's seven games still to be played, are not among them. One of the
    three missed games (401910055) has no box score, so only its result is known.
    """
    no_box_score = recorded('summary_401910055.json')
    no_box_score['header']['competitions'][0].update(boxscoreAvailable=False, boxscoreSource='none')
    for team in no_box_score['boxscore']['teams']:
        team['statistics'] = []
    with tempfile.TemporaryDirectory() as tmp:
        live = hand_made_live_folder(tmp)
        results = live / RESULTS_FILE
        header, first_picked = results.read_text(encoding='utf-8').splitlines()
        results.write_text('\n'.join([header, '401899998,final,99,98,1', '401899999,final,90,98,0',
                                      first_picked]) + '\n', encoding='utf-8')
        report = run(live, '2026-11-30T15:00:00', morning_feed(**{'401910055': no_box_score}))
        record = read_live_record(live)
        assert len(read_rows(live / RESULTS_FILE)) == 13
    assert report['missing_box_scores'] == ['401910055']
    assert record['coverage'] == {'games': 11, 'with_pick': 8, 'not_counted': 0}


def test_a_pick_that_does_not_count_still_covers_its_game_and_is_reported():
    with tempfile.TemporaryDirectory() as tmp:
        live = hand_made_live_folder(tmp)
        daily_run(lambda: utc('2026-11-30T15:00:00'), morning_feed(), live,
                  counted=lambda pick: pick['GAME_ID'] != '401910054')
        record = read_live_record(live)
    assert record['coverage'] == {'games': 11, 'with_pick': 8, 'not_counted': 1}
    assert sum(v['scored_games'] for v in record['model_versions']) == 7


def test_a_missed_game_still_on_at_a_late_run_is_counted_even_after_a_day_with_no_run():
    """
    A run at 10:30pm ET on 2026-11-29 records nine finals, every one with a Pick,
    while MIN @ SAC (401910060), which has none, is still being played. No run
    lands on 2026-11-30 (a day off here). The next must go back for the missed
    game, so 9 of 10 games had a Pick.
    """
    night = recorded('scoreboard_20261129.json')
    on_now = recorded('scoreboard_20261130.json')['events'][0]['status']
    event = next(e for e in night['events'] if e['id'] == '401910060')
    event['status'] = copy.deepcopy(on_now)
    event['competitions'][0]['status'] = copy.deepcopy(on_now)
    before = slate_before_tip_off('20261129')
    before['events'] = [e for e in before['events'] if e['id'] != '401910060']

    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-29T15:00:00', FakeFeed(scoreboards={'20261129': before}))
        run(live, '2026-11-30T03:30:00', FakeFeed(scoreboards={'20261129': night}))
        assert read_live_record(live)['coverage'] == {'games': 9, 'with_pick': 9, 'not_counted': 0}
        run(live, '2026-12-01T15:00:00', FakeFeed(scoreboards={'20261130': {'events': []}}))
        assert read_live_record(live)['coverage'] == {'games': 10, 'with_pick': 9, 'not_counted': 0}


def test_there_is_no_coverage_until_a_game_is_over():
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', morning_feed())
        record = read_live_record(live)
        # The night before was over before Picks began, so none of it is missed.
        assert len(read_rows(live / RESULTS_FILE)) == 10 and record['today']
    assert record['coverage'] is None


def test_the_listed_scored_picks_hold_a_whole_15_game_slate():
    """
    The site counts the latest Slate's results from `recent` and links to them
    there (#66). Fifteen games is the most a Slate can have, with 30 teams.
    """
    earlier = [(f'4018{i:05}', '2026-11-28T00:30:00Z', '2026-11-27T15:00:00Z', 'BOS', 'NYK', 0.6, None)
               for i in range(10)]
    full = [(f'4019{i:05}', '2026-11-29T00:30:00Z', '2026-11-28T15:00:00Z', 'BOS', 'NYK', 0.6, None)
            for i in range(15)]
    with tempfile.TemporaryDirectory() as tmp:
        live = hand_made_live_folder(tmp, picks=earlier + full)
        (live / RESULTS_FILE).write_text(
            'GAME_ID,STATUS,HOME_POINTS,AWAY_POINTS,HOME_WON\n'
            + ''.join(f'{pick[0]},final,110,100,1\n' for pick in earlier + full), encoding='utf-8')
        run(live, '2026-11-29T15:00:00',
            FakeFeed(scoreboards={'20261129': slate_before_tip_off('20261129')}))
        recent = read_live_record(live)['recent']
    assert {p['game_id'] for p in recent if p['slate'] == '2026-11-28'} == {pick[0] for pick in full}
    assert [p['slate'] for p in recent[:15]] == ['2026-11-28'] * 15


def test_the_summary_counts_the_latest_scored_slates_picks_still_waiting_for_a_result():
    """
    A run at 12:30am ET on 2026-11-30 publishes that day's Picks while MIN @ SAC
    (401910060) from the night before is still on. `today` has moved to the new
    Slate, so only this count tells the site that 2026-11-29 isn't complete (#66).
    A Pick that ends up void is not waiting.
    """
    for status_name, waiting_after in (('STATUS_IN_PROGRESS', 1), ('STATUS_CANCELED', 0)):
        night = night_with('401910060', status_name, status_name)
        with tempfile.TemporaryDirectory() as tmp:
            live = starting_live_folder(tmp)
            run(live, '2026-11-29T15:00:00',
                FakeFeed(scoreboards={'20261129': slate_before_tip_off('20261129')}))
            assert read_live_record(live)['recent_waiting'] == 0, 'nothing scored yet'
            run(live, '2026-11-30T05:30:00', FakeFeed(scoreboards={
                '20261129': night, '20261130': today_before_tip_off()}))
            record = read_live_record(live)
            assert {p['slate'] for p in record['today']} == {'2026-11-30'}
            assert record['recent'][0]['slate'] == '2026-11-29'
            assert record['recent_waiting'] == waiting_after, status_name
            run(live, '2026-11-30T15:00:00', morning_feed())
            assert read_live_record(live)['recent_waiting'] == 0, status_name


def _logit(p):
    return float(np.log(p / (1 - p)))


def test_listed_picks_carry_their_top_five_contributions():
    """
    The committed model is the oracle: an input's Contribution is how far the
    Pick's log-odds move when that input alone is set to its training mean
    (a standardized value of 0), all from the values the Pick stored.
    """
    with tempfile.TemporaryDirectory() as tmp:
        live = hand_made_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', morning_feed())
        record = read_live_record(live)
        stored = {p['GAME_ID']: p for p in read_rows(live / PICKS_FILE)}
    with open(Path(__file__).resolve().parent / 'frozen' / 'logreg-2024-25.pkl', 'rb') as f:
        model = pickle.load(f)
    means = model.steps[1][1].mean_

    listed = record['today'] + record['recent']
    assert len(record['today']) == 7 and len(record['recent']) == 8
    for pick in listed:
        if pick['model_version'] == NEWER:   # no committed file has this version
            assert pick['contributions'] is None
            continue
        row = stored[pick['game_id']]
        x = np.array([[float(row[f]) for f in MODEL_FEATURES]])
        base = _logit(model.predict_proba(x)[0, 1])
        moves = {}
        for i, name in enumerate(MODEL_FEATURES):
            at_mean = x.copy()
            at_mean[0, i] = means[i]
            moves[name] = base - _logit(model.predict_proba(at_mean)[0, 1])
        top = sorted(moves, key=lambda n: -abs(moves[n]))[:5]

        given = pick['contributions']
        assert [c['feature'] for c in given] == top, (pick['game_id'], given, moves)
        for c in given:
            assert abs(c['contribution'] - moves[c['feature']]) < 1e-9
            assert c['feature_value'] == float(row[c['feature']])
            home = c['contribution'] > 0
            assert c['toward'] == ('home' if home else 'away')
            assert c['team'] == (pick['home_team'] if home else pick['away_team'])


def test_deleting_the_summary_and_rerunning_reproduces_it():
    """
    The second run's feed has only today's Slate, already picked, so all but the
    check can only come from the files.
    """
    with tempfile.TemporaryDirectory() as tmp:
        live = hand_made_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', morning_feed())
        first = (live / LIVE_RECORD_FILE).read_bytes()
        others = {k: v for k, v in file_bytes(live).items() if k != LIVE_RECORD_FILE}
        (live / LIVE_RECORD_FILE).unlink()
        today_only = FakeFeed()
        today_only.scoreboards = {'20261130': today_before_tip_off()}
        run(live, '2026-11-30T16:00:00', today_only)
        again = (live / LIVE_RECORD_FILE).read_bytes()
        assert {k: v for k, v in file_bytes(live).items() if k != LIVE_RECORD_FILE} == others
    assert again == first


# ---------------------------------------------------------------- records ESPN garbles (#71)

def event_of(board, game_id):
    return next(e for e in board['events'] if e['id'] == game_id)


def without_competitors(event):
    del event['competitions'][0]['competitors']


def without_scores(event):
    for competitor in event['competitions'][0]['competitors']:
        del competitor['score']


def with_an_infinite_score(event):
    event['competitions'][0]['competitors'][0]['score'] = float('inf')


def with_an_unknown_home_team(event):
    home = next(c for c in event['competitions'][0]['competitors'] if c['homeAway'] == 'home')
    home['team']['id'] = '999'


def without_a_date(event):
    del event['date']


def with_a_garbled_type(event):
    event['competitions'][0]['type'] = 'STD'


def garbled(board, breaking, *game_ids):
    """The board with these events broken by `breaking`."""
    for game_id in game_ids:
        breaking(event_of(board, game_id))
    return board


def run_printing(live, now, feed):
    """A run's report and what it printed."""
    printed = io.StringIO()
    with redirect_stdout(printed):
        report = run(live, now, feed)
    return report, printed.getvalue()


def assert_fails_and_writes_nothing(live, now, feed, message):
    before = file_bytes(live)
    try:
        run(live, now, feed)
    except FeedError as exc:
        assert message in str(exc), exc
    else:
        raise AssertionError(f'a feed that should fail with "{message}" was accepted')
    assert file_bytes(live) == before


def test_one_unreadable_event_is_skipped_and_the_other_games_are_picked():
    """
    401910063 cannot be read on today's Slate, in any of these ways. It gets no
    Pick and is logged by id; the other six Picks are the ones a clean feed
    gives. Once ESPN fixes it, the next run that day picks it.
    """
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', morning_feed())
        clean = read_rows(live / PICKS_FILE)
    for breaking in (without_competitors, without_scores, with_an_unknown_home_team,
                     without_a_date, with_an_infinite_score, with_a_garbled_type):
        with tempfile.TemporaryDirectory() as tmp:
            live = starting_live_folder(tmp)
            board = garbled(today_before_tip_off(), breaking, '401910063')
            report, printed = run_printing(live, '2026-11-30T15:00:00', morning_feed(board))
            picks = read_rows(live / PICKS_FILE)
            files = {p.name for p in live.iterdir()}
            checked = read_live_record(live)['checked']
            if breaking is with_a_garbled_type:   # the last; once is enough
                fixed = run(live, '2026-11-30T16:00:00', morning_feed())

        name = breaking.__name__
        assert picks == [p for p in clean if p['GAME_ID'] != '401910063'], name
        assert report['skipped_events'] == ['401910063'], name
        assert 'WARNING' in printed and '401910063' in printed, printed
        assert checked == {'date': '2026-11-30', 'games': 7}, name
        assert SKIPPED_FILE not in files, 'a game still to be played has not been lost'
    assert fixed['picks_added'] == ['401910063']


def without_turnovers(game_id):
    """A recorded summary whose box score has no turnovers, which the features need."""
    summary = recorded(f'summary_{game_id}.json')
    for team in summary['boxscore']['teams']:
        team['statistics'] = [s for s in team['statistics'] if s['name'] != 'turnovers']
    return summary


def test_a_malformed_feed_response_fails_the_run_and_writes_nothing():
    """
    A response malformed as a whole looks like a changed feed: no events list,
    an event with no id to log it by, a Slate of several events or a night of
    several box scores where none can be read. The other Slate reading fine
    doesn't excuse it.
    """
    no_id = today_before_tip_off()
    del no_id['events'][2]['id']
    no_event_reads = garbled(today_before_tip_off(), without_scores, *TODAY)
    no_box_score_reads = {game_id: without_turnovers(game_id) for game_id in YESTERDAY}
    for feed, message in ((morning_feed({'leagues': []}), 'missing events'),
                          (morning_feed({'events': {}}), 'events is dict'),
                          (morning_feed(no_id), 'missing id'),
                          (morning_feed(no_event_reads), 'none of 7 scheduled events'),
                          (morning_feed(**no_box_score_reads), 'none of 10 box scores')):
        with tempfile.TemporaryDirectory() as tmp:
            assert_fails_and_writes_nothing(starting_live_folder(tmp), '2026-11-30T15:00:00',
                                            feed, message)


def test_a_day_whose_only_event_is_unreadable_is_not_reported_as_having_no_games():
    """
    That is one bad event, so last night is still recorded.
    """
    only = garbled(today_before_tip_off(), without_scores, '401910061')
    only['events'] = only['events'][:1]
    assert only['events'][0]['id'] == '401910061'
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        report = run(live, '2026-11-30T15:00:00', morning_feed(only))
        checked = read_live_record(live)['checked']
    assert report['team_games_added'] == 10
    assert report['picks_added'] == []
    assert checked == {'date': '2026-11-30', 'games': 1}


def test_an_unreadable_event_that_would_not_count_is_not_taken_for_a_game():
    """Readably preseason, or readably postponed, though its scores are missing."""
    for days_ago, game_id in ((0, '401910061'), (1, '401910051')):
        for change in ('preseason', 'postponed'):
            boards = {0: today_before_tip_off(), 1: recorded('scoreboard_20261129.json')}
            event = event_of(garbled(boards[days_ago], without_scores, game_id), game_id)
            if change == 'preseason':
                event['season']['type'] = 1
            else:
                event['status']['type']['name'] = 'STATUS_POSTPONED'
            with tempfile.TemporaryDirectory() as tmp:
                live = starting_live_folder(tmp)
                report = run(live, '2026-11-30T15:00:00', FakeFeed(
                    scoreboards={'20261130': boards[0], '20261129': boards[1]}))
                checked = read_live_record(live)['checked']
                assert not (live / SKIPPED_FILE).exists(), change
            assert report['skipped_events'] == [game_id]
            assert checked['games'] == 7 - (days_ago == 0), change


def with_a_garbled_status(event):
    event['status']['type'] = {}


def without_a_season(event):
    del event['season']


def without_abbreviations(event):
    for competitor in event['competitions'][0]['competitors']:
        del competitor['team']['abbreviation']


def test_a_pick_waits_until_its_teams_last_games_are_known():
    """
    MIN @ SAC on 2026-11-29 (401910060) is garbled, and SAC hosts NOP the next
    day (401910067), a back-to-back. A Pick is permanent, so it is published
    with the right rest or not yet: when the event still says it is final and
    who played, the rest is known; when it doesn't, that Pick waits, and the
    first run that can read the game makes it. Nobody else's Pick waits, unless
    the event doesn't say who played.
    """
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2026-11-30T15:00:00', morning_feed())
        clean = {p['GAME_ID']: p for p in read_rows(live / PICKS_FILE)}
    assert float(clean['401910067']['D_REST']) == 0

    for breaking, known in ((without_scores, True), (without_abbreviations, True),
                            (without_a_season, True), (with_a_garbled_type, True),
                            (with_a_garbled_status, False), (without_competitors, False)):
        night = garbled(recorded('scoreboard_20261129.json'), breaking, '401910060')
        name = breaking.__name__
        with tempfile.TemporaryDirectory() as tmp:
            live = starting_live_folder(tmp)
            _, printed = run_printing(live, '2026-11-30T15:00:00', FakeFeed(
                {'20261130': today_before_tip_off(), '20261129': night}))
            picks = {p['GAME_ID']: p for p in read_rows(live / PICKS_FILE)}
            run(live, '2026-11-30T16:00:00', morning_feed())
            fixed = {p['GAME_ID']: p for p in read_rows(live / PICKS_FILE)}
        assert ('401910067' in picks) == known, name
        assert ('401910067' in printed) == (not known), printed
        for pick in picks.values():
            assert pick['D_REST'] == clean[pick['GAME_ID']]['D_REST'], (name, pick)
        assert fixed.keys() == clean.keys(), name
        assert fixed['401910067']['D_REST'] == clean['401910067']['D_REST'], name
        if breaking is with_a_garbled_status:   # it names both teams, so only theirs wait
            named = {'MIN', 'SAC'}
            waiting = {i for i, p in clean.items() if named & {p['HOME_TEAM'], p['AWAY_TEAM']}}
            assert clean.keys() - picks.keys() == waiting


def test_a_pick_waits_while_its_team_is_still_playing_the_night_before():
    """A run at 12:30am ET with MIN @ SAC still on: SAC's Pick for later that day waits."""
    night = night_with('401910060', 'STATUS_IN_PROGRESS', 'In Progress')
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        early = run(live, '2026-11-30T05:30:00', FakeFeed(
            {'20261130': today_before_tip_off(), '20261129': night}))
        later = run(live, '2026-11-30T15:00:00', morning_feed())
        [sac] = [p for p in read_rows(live / PICKS_FILE) if p['GAME_ID'] == '401910067']
    assert '401910067' not in early['picks_added'] and '401910067' in later['picks_added']
    assert float(sac['D_REST']) == 0 and sac['HOME_LATEST_GAME'] == '2026-11-29'


def test_rest_is_right_a_day_after_a_game_with_no_box_score():
    """
    MIN @ SAC on 2026-11-29 has no readable box score and MIN next plays on
    2026-12-01, with 2026-11-30 recorded in between: the scoreboard still says
    MIN played on the 29th.
    """
    boards, summaries = a_later_slate(date(2026, 11, 30))
    broken = without_turnovers('401910060')
    tonight = recorded('scoreboard_20261201.json')
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        feed = FakeFeed({**boards, '20261201': tonight}, {**summaries, '401910060': broken})
        run(live, '2026-12-01T03:00:00', feed)
        run(live, '2026-12-01T15:00:00', feed)
        picks = read_rows(live / PICKS_FILE)
    [pick] = [p for p in picks if 'MIN' in (p['HOME_TEAM'], p['AWAY_TEAM'])]
    side, other = ('HOME', 'AWAY') if pick['HOME_TEAM'] == 'MIN' else ('AWAY', 'HOME')
    assert pick[f'{side}_LATEST_GAME'] < '2026-11-29', 'its form still lacks that game'
    other_rest = min(7, (date(2026, 12, 1) - date.fromisoformat(pick[f'{other}_LATEST_GAME'])).days)
    home_minus_away = (2 - other_rest) if side == 'HOME' else (other_rest - 2)
    assert float(pick['D_REST']) == home_minus_away


def test_a_changed_kind_of_event_fails_the_run_even_if_others_read():
    """
    ESPN could change scheduled events and not the rest. Unreadable games are
    compared with readable ones of the same status, so a game in progress or a
    postponed one doesn't excuse six that can't be read.
    """
    evening = recorded('scoreboard_20261130.json')
    scheduled = [e['id'] for e in evening['events']
                 if e['status']['type']['name'] == 'STATUS_SCHEDULED']
    assert 1 < len(scheduled) < len(evening['events'])
    morning = garbled(today_before_tip_off(), without_scores, *TODAY[1:])
    event_of(morning, TODAY[0])['status']['type']['name'] = 'STATUS_POSTPONED'
    for board, now in ((garbled(evening, without_scores, *scheduled), '2026-12-01T01:00:00'),
                       (morning, '2026-11-30T15:00:00')):
        with tempfile.TemporaryDirectory() as tmp:
            assert_fails_and_writes_nothing(starting_live_folder(tmp), now, morning_feed(board),
                                            'scheduled events can be read')


def a_later_slate(day):
    """MIA @ CLE again under a new id as the only game on another day, with its box score."""
    event = event_of(recorded('scoreboard_20261129.json'), '401910054')
    event.update(id='401919999', date=f'{day:%Y-%m-%d}T20:30Z')
    summary = recorded('summary_401910054.json')
    summary['header']['id'] = '401919999'
    return {day.strftime('%Y%m%d'): {'events': [event]}}, {'401919999': summary}


def test_a_skipped_past_game_is_recorded_once_espn_fixes_it():
    """
    MIN @ SAC on 2026-11-29 (401910060), which had no Pick, is final with no
    scores. It gets no result and no team-game rows, and counts as a game
    without a Pick. SAC's Pick the next day has the form of the games before,
    says so, and still knows SAC is on a back-to-back, as with a missing box
    score. ESPN fixes it once a newer Slate is the latest recorded: it is
    recorded then, once.
    """
    night = garbled(recorded('scoreboard_20261129.json'), without_scores, '401910060')
    boards, summaries = a_later_slate(date(2026, 12, 1))
    no_games = {'20261130': {'events': []}}
    with tempfile.TemporaryDirectory() as tmp:
        live = hand_made_live_folder(tmp)
        feed = FakeFeed({'20261130': today_before_tip_off(), '20261129': night})
        report = run(live, '2026-11-30T15:00:00', feed)
        results = {r['GAME_ID'] for r in read_rows(live / RESULTS_FILE)}
        team_games = {r['Game_ID'] for r in read_rows(live / TEAM_GAMES_FILE)}
        picks = read_rows(live / PICKS_FILE)
        coverage = read_live_record(live)['coverage']
        skipped = (live / SKIPPED_FILE).read_text(encoding='utf-8')

        run(live, '2026-12-02T15:00:00', FakeFeed({**no_games, **boards, '20261129': night},
                                                  summaries))
        coverage_later = read_live_record(live)['coverage']
        skipped_later = (live / SKIPPED_FILE).read_text(encoding='utf-8')
        fixed_feed = FakeFeed({**no_games, **boards}, summaries)
        fixed = run(live, '2026-12-03T15:00:00', fixed_feed)
        result = [r for r in read_rows(live / RESULTS_FILE) if r['GAME_ID'] == '401910060']
        rows = [r for r in read_rows(live / TEAM_GAMES_FILE) if r['Game_ID'] == '401910060']
        coverage_fixed = read_live_record(live)['coverage']
        after = run(live, '2026-12-03T16:00:00', fixed_feed)

    assert report['skipped_events'] == ['401910060']
    assert '401910060' not in results and '401910060' not in team_games
    assert len(team_games & set(YESTERDAY)) == 9
    assert skipped == skipped_later == 'GAME_ID,SLATE\n401910060,2026-11-29\n'
    # One game on 11-28 and ten on 11-29; HAND_PICKS has eight of them.
    assert coverage == {'games': 11, 'with_pick': 8, 'not_counted': 0}

    sac = next(p for p in picks if 'SAC' in (p['HOME_TEAM'], p['AWAY_TEAM']))
    side, other = ('HOME', 'AWAY') if sac['HOME_TEAM'] == 'SAC' else ('AWAY', 'HOME')
    sac_rows = [r for r in fixture_rows() if r['Team_ID'] == sac[f'{side}_TEAM_ID']]
    assert int(sac[f'{side}_GAMES_PLAYED']) == len(sac_rows)
    assert sac[f'{side}_LATEST_GAME'] == max(r['GAME_DATE_REAL'] for r in sac_rows) < '2026-11-29'
    # Its opponent also played on 11-29, so both are on a back-to-back.
    assert sac[f'{other}_LATEST_GAME'] == '2026-11-29'
    assert float(sac['D_B2B']) == 0 and float(sac['D_REST']) == 0

    assert coverage_later == {'games': 12, 'with_pick': 8, 'not_counted': 0}
    assert '2026-11-29' in fixed['slates_fetched'], fixed
    assert [r['STATUS'] for r in result] == ['final'] and len(rows) == 2
    assert coverage_fixed == coverage_later, 'still one missed game, now with its result'
    assert after['results_added'] == [] and after['team_games_added'] == 0, after


def test_a_skipped_game_espn_never_fixes_stays_missed_or_becomes_a_void_pick():
    """
    Two of 2026-11-29's games stay unreadable: 401910060 has no Pick, 401910054
    has one. After seven days neither is fetched again. The first still counts
    as a game without a Pick; the second's Pick is void, as any Pick with no
    result by then is.
    """
    night = garbled(recorded('scoreboard_20261129.json'), without_scores, '401910060', '401910054')
    boards, summaries = a_later_slate(date(2026, 12, 1))
    feed = FakeFeed({'20261129': night, '20261130': {'events': []}, **boards}, summaries)
    with tempfile.TemporaryDirectory() as tmp:
        live = hand_made_live_folder(tmp)
        run(live, '2026-12-02T15:00:00', feed)
        waiting = read_live_record(live)['coverage']
        day_seven = run(live, '2026-12-06T15:00:00', feed)
        run(live, '2026-12-07T15:00:00', feed)   # voids the second's Pick
        after = run(live, '2026-12-08T15:00:00', feed)
        kept = read_live_record(live)['coverage']
        statuses = {r['GAME_ID']: r['STATUS'] for r in read_rows(live / RESULTS_FILE)}
    # Final: one on 11-28, eight on 11-29 and one on 12-01, seven with a Pick.
    assert waiting == {'games': 11, 'with_pick': 7, 'not_counted': 0}
    assert day_seven['skipped_events'] == ['401910054', '401910060'], day_seven
    assert '2026-11-29' not in after['slates_fetched'] and after['skipped_events'] == []
    assert statuses['401910054'] == 'no_result' and '401910060' not in statuses
    assert kept == waiting


def test_malformed_box_scores_among_readable_ones_are_treated_as_missing():
    """
    As one that doesn't add up is: the results count, the form leaves them out,
    and they are logged. An hour later only these two are still to be fetched;
    that neither fails the run nor takes them for a changed feed.
    """
    broken = {game_id: without_turnovers(game_id) for game_id in ('401910055', '401910056')}
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        report, printed = run_printing(live, '2026-11-30T15:00:00', morning_feed(**broken))
        results = {r['GAME_ID'] for r in read_rows(live / RESULTS_FILE)}
        team_games = {r['Game_ID'] for r in read_rows(live / TEAM_GAMES_FILE)}
        again = run(live, '2026-11-30T16:00:00', morning_feed(**broken))
    assert sorted(report['missing_box_scores']) == sorted(broken)
    assert all(f'box score left out as missing: summary {game_id}' in printed for game_id in broken), printed
    assert set(broken) <= results
    assert team_games & set(YESTERDAY) == set(YESTERDAY) - set(broken)
    assert report['picks_added'] == TODAY
    assert sorted(again['missing_box_scores']) == sorted(broken)


# ---------------------------------------------------------------- the season boundary
#
# ESPN labels a season by the year it ends (2027 for 2026-27). The recorded
# Slates of 2026-11-29 and 2026-11-30 are moved to other days and relabelled.

NEXT_TEAM_GAMES_FILE = 'team_games_2027_28.csv'


def moved(board, days, season_year, season_type=None):
    """A recorded Slate moved by a number of days and given another ESPN season year (and type)."""
    board = copy.deepcopy(board)
    for event in board['events']:
        tip_off = datetime.fromisoformat(event['date'].replace('Z', '+00:00')) + timedelta(days)
        event['date'] = tip_off.strftime('%Y-%m-%dT%H:%MZ')
        event['season']['year'] = season_year
        if season_type is not None:
            event['season']['type'] = season_type
    return board


def season_feed(today, today_board, yesterday_board):
    """Only these two Slates; every other day, including the recorded 2026 ones, is empty."""
    feed = FakeFeed()
    feed.scoreboards = {(today - timedelta(1)).strftime('%Y%m%d'): yesterday_board,
                        today.strftime('%Y%m%d'): today_board}
    return feed


def shift_to(day):
    return (day - date(2026, 11, 30)).days


def played_on(board):
    """NBA abbreviation -> games on that Slate, read from the recorded JSON."""
    nba = {'WSH': 'WAS', 'SA': 'SAS', 'NO': 'NOP', 'NY': 'NYK', 'GS': 'GSW', 'UTAH': 'UTA'}
    return Counter(nba.get(c['team']['abbreviation'], c['team']['abbreviation'])
                   for e in board['events'] for c in e['competitions'][0]['competitors'])


def test_the_october_rollover_picks_the_new_seasons_games_from_fresh_form():
    """
    2027-28's opening night, 2027-10-27, with its first Slate the night before.
    The 2026-27 team games stay as they were; 2027-28 starts its own file, so a
    team's form holds only its 2027-28 games and Elo starts again at 1500.
    """
    opener = date(2027, 10, 27)
    yesterday = moved(recorded('scoreboard_20261129.json'), shift_to(opener), 2028)
    today = moved(today_before_tip_off(), shift_to(opener), 2028)
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        last_season = (live / TEAM_GAMES_FILE).read_bytes()
        run(live, '2027-10-27T15:00:00', season_feed(opener, today, yesterday))
        assert (live / TEAM_GAMES_FILE).read_bytes() == last_season
        new_season = read_rows(live / NEXT_TEAM_GAMES_FILE)
        picks = read_rows(live / PICKS_FILE)
        form = json.loads((live / FORM_FILE).read_text(encoding='utf-8'))

    assert sorted({r['Game_ID'] for r in new_season}) == YESTERDAY
    assert len(new_season) == 20 and {r['GAME_DATE_REAL'] for r in new_season} == {'2027-10-26'}
    assert [p['GAME_ID'] for p in picks] == TODAY
    assert {p['TIP_OFF_UTC'][:10] for p in picks} == {'2027-10-28'}   # evening ET, 10-27
    assert form['season'] == '2027-28' and form['through'] == '2027-10-26'

    played = played_on(yesterday)
    fresh_both = 0
    for p in picks:
        for side in ('HOME', 'AWAY'):
            games = played[p[f'{side}_TEAM']]
            assert int(p[f'{side}_GAMES_PLAYED']) == games, (p[f'{side}_TEAM'], p)
            assert p[f'{side}_LATEST_GAME'] == ('2027-10-26' if games else '')
        if not played[p['HOME_TEAM']] and not played[p['AWAY_TEAM']]:
            fresh_both += 1
            assert float(p['D_ELO_PRE']) == 0.0, p
    assert fresh_both, 'no Pick between two teams yet to play in 2027-28'


def test_the_season_turns_over_on_1_october_eastern_time():
    """
    The run names its season from today's date in New York, not UTC: 30 Sep is
    still 2026-27 (even at 02:00Z on 1 Oct, which is 22:00 on 30 Sep in New
    York), and 1 Oct is 2027-28.
    """
    for now, season in [('2027-09-30T15:00:00', '2026-27'),
                        ('2027-10-01T02:00:00', '2026-27'),
                        ('2027-10-01T04:00:00', '2027-28'),
                        ('2027-10-01T15:00:00', '2027-28')]:
        with tempfile.TemporaryDirectory() as tmp:
            live = starting_live_folder(tmp)
            run(live, now, FakeFeed())
            form = json.loads((live / FORM_FILE).read_text(encoding='utf-8'))
        assert form['season'] == season, (now, form['season'])


def test_june_playoff_games_count_in_the_season_they_finish():
    """
    Finals week, 2027-06-10, is still 2026-27: its playoff games are picked
    from form that runs on from October, and last night's join the 2026-27 file.
    """
    finals = date(2027, 6, 10)
    yesterday = moved(recorded('scoreboard_20261129.json'), shift_to(finals), 2027, 3)
    today = moved(today_before_tip_off(), shift_to(finals), 2027, 3)
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2027-06-10T15:00:00', season_feed(finals, today, yesterday))
        team_games = read_rows(live / TEAM_GAMES_FILE)
        picks = read_rows(live / PICKS_FILE)
        assert not (live / NEXT_TEAM_GAMES_FILE).exists()

    added = team_games[len(fixture_rows()):]
    assert sorted({r['Game_ID'] for r in added}) == YESTERDAY
    assert {r['GAME_DATE_REAL'] for r in added} == {'2027-06-09'}
    assert [(p['GAME_ID'], p['SEASON_TYPE']) for p in picks] == [(g, 'playoffs') for g in TODAY]
    before = Counter(r['Team_ID'] for r in fixture_rows())
    played = played_on(yesterday)
    for p in picks:
        for side in ('HOME', 'AWAY'):
            assert int(p[f'{side}_GAMES_PLAYED']) == \
                before[p[f'{side}_TEAM_ID']] + played[p[f'{side}_TEAM']], p


def test_a_game_espn_puts_in_another_season_is_never_picked():
    """
    On 2027-28's opening night, a game ESPN still labels 2026-27 (season year
    2027) is not picked, and one finished last night neither enters 2027-28's
    form nor gets a result.
    """
    opener = date(2027, 10, 27)
    yesterday = moved(recorded('scoreboard_20261129.json'), shift_to(opener), 2028)
    today = moved(today_before_tip_off(), shift_to(opener), 2028)
    for board, game_id in ((yesterday, '401910054'), (today, '401910061')):
        next(e for e in board['events'] if e['id'] == game_id)['season']['year'] = 2027
    with tempfile.TemporaryDirectory() as tmp:
        live = starting_live_folder(tmp)
        run(live, '2027-10-27T15:00:00', season_feed(opener, today, yesterday))
        new_season = {r['Game_ID'] for r in read_rows(live / NEXT_TEAM_GAMES_FILE)}
        results = {r['GAME_ID'] for r in read_rows(live / RESULTS_FILE)}
        picks = [p['GAME_ID'] for p in read_rows(live / PICKS_FILE)]

    assert picks == TODAY[1:], picks
    assert new_season == set(YESTERDAY) - {'401910054'}, new_season
    assert '401910054' not in results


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
