"""
The daily run: score last night's games, bring 2026-27 form up to date from
ESPN, publish a Pick for every eligible game on today's Slate that has none yet
and is at least PUBLISH_MARGIN (10 minutes) from Tip-off, then regenerate the
Live Record summary.

    cd backend && python dailyRun.py            # real ESPN feed, current UTC time

One run:
1. Reads the committed Picks, results and 2026-27 team games from the live
   data folder.
2. Fetches every Slate from the day after the latest recorded game (at the
   latest, yesterday) through today. Normally that is yesterday and today; after
   a missed day it catches up, and with no team games yet it starts from the
   beginning of the season. It also refetches the Slate of any Pick past its
   Tip-off that has no result yet, until that game is final or void (at most
   RESULT_CUTOFF, 7 days, after Tip-off).
3. Records each counting game's final score, or why it was never played, in
   the results file (a postponed, canceled or forfeited game's Pick becomes a
   Void Pick, as does a Pick with no result 7 days after Tip-off), then maps
   each finished game's team box scores into the 2024-25 training column
   names and appends them to the team games.
4. Rebuilds team state with the existing preprocessing on 2026-27 games only,
   so Elo starts at 1500.
5. Appends one Pick per eligible game, made by the frozen Model Version.
6. Regenerates the Live Record summary (live_record.json, see liveRecord.py)
   from the Picks and results files alone. Run from the command line, it
   scores only Picks committed by the bot before Tip-off (picksGuard.py),
   so it needs the repository's full git history.

Every response is fetched and checked before anything is written, so a
malformed feed fails the run and leaves every file as it was. A box score that
is well-formed but doesn't add up (shooting that doesn't match the score) is
one game's bad data: the run prints a warning and treats it as missing. Running again on
the same day only adds Picks for games that still have none. Existing rows are
never rewritten: new rows are appended to the files' existing bytes. Only the
summary is rewritten, and it is the same for the same files whatever the
day, so a day with nothing new leaves every file as it was.
"""

import argparse
import csv
import io
import json
import math
import os
import tempfile
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from espnFeed import (EASTERN, UNPLAYED_STATUSES, EspnFeed, InconsistentBoxScore,
                      parse_box_score, parse_scoreboard, parse_tip_off)
from featureEngineering import MODEL_FEATURES, pick_features
from frozenModel import PICKING_MODEL_PATH, load_picking_model, model_version
from liveRecord import every_pick_counts, live_record
from picksGuard import commit_time_rule
from preprocessing import ELO_START, HISTORY_COLS, current_team_state

BACKEND_DIR = Path(__file__).resolve().parent
LIVE_DIR = BACKEND_DIR.parent / 'live'
TEAM_GAMES_FILE = 'team_games_2026_27.csv'
PICKS_FILE = 'picks.csv'
RESULTS_FILE = 'results.csv'
LIVE_RECORD_FILE = 'live_record.json'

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

# One row per Pick, never rewritten. The 12 model inputs are stored exactly as
# fed to the frozen model (docs/adr/0004); outcomes and Void Picks live in a
# separate results file.
PICK_COLUMNS = [
    'GAME_ID', 'SEASON_TYPE', 'TIP_OFF_UTC', 'PUBLISHED_UTC',
    'HOME_TEAM_ID', 'HOME_TEAM', 'AWAY_TEAM_ID', 'AWAY_TEAM',
    'HOME_WIN_PROB', 'PICKED_WINNER', 'MODEL_VERSION',
    # What the Pick's form includes: games counted and the latest one's date.
    'HOME_GAMES_PLAYED', 'HOME_LATEST_GAME', 'AWAY_GAMES_PLAYED', 'AWAY_LATEST_GAME',
] + MODEL_FEATURES

# One row per game outcome. STATUS is final, or what made the Pick a Void Pick:
# postponed, canceled, forfeit, or no_result. HOME_WON is 1 or 0; points and
# HOME_WON are blank for a Void Pick.
RESULT_COLUMNS = ['GAME_ID', 'STATUS', 'HOME_POINTS', 'AWAY_POINTS', 'HOME_WON']

# A Pick with no result this long after its Tip-off (the game was suspended,
# say, or ESPN shows a status we don't know) is recorded as NO_RESULT, a Void
# Pick, and its Slate is no longer refetched.
RESULT_CUTOFF = timedelta(days=7)
NO_RESULT = 'no_result'

REST_CAP = 7  # as in preprocessing.add_pre_game_history

# A Pick is published only for a game at least this far from Tip-off, so the
# commit still lands before Tip-off if the push has to be retried.
PUBLISH_MARGIN = timedelta(minutes=10)


def daily_run(clock, feed, live_dir=LIVE_DIR, model_path=PICKING_MODEL_PATH,
              counted=every_pick_counts):
    """
    One morning cycle. clock() returns the current time (timezone-aware); feed
    has scoreboard(day) and summary(event_id) returning ESPN JSON. counted(pick
    row) decides which Picks the Live Record may score: the seam for the
    commit-time rule. Returns a short report of what changed. Raises FeedError,
    writing nothing, if any response is malformed.
    """
    now = clock().astimezone(timezone.utc)
    today = now.astimezone(EASTERN).date()
    live = Path(live_dir)
    team_games_path, picks_path = live / TEAM_GAMES_FILE, live / PICKS_FILE
    results_path = live / RESULTS_FILE

    team_games_text = _read_text(team_games_path)
    picks_text = _read_text(picks_path)
    results_text = _read_text(results_path)
    team_games = _read_csv(team_games_text, TEAM_GAMES_COLUMNS, team_games_path)
    picks = _read_csv(picks_text, PICK_COLUMNS, picks_path)
    results = _read_csv(results_text, RESULT_COLUMNS, results_path)

    # 1. Fetch and check every response before touching any file.
    slates = _slates_to_fetch(team_games, today, picks, results, now)
    games = [g for day in slates for g in parse_scoreboard(feed.scoreboard(day), day)]

    recorded = set(team_games['Game_ID'])
    finished = sorted({g.event_id: g for g in games if g.counts and g.status == 'final'
                       and g.event_id not in recorded}.values(),
                      key=lambda g: (g.slate, g.tip_off, g.event_id))
    box_scores, missing = {}, []
    for game in finished:
        try:
            box = parse_box_score(feed.summary(game.event_id), game)
        except InconsistentBoxScore as exc:
            # One game's bad numbers: leave its box score out, as if missing.
            print(f'WARNING: box score left out as missing: {exc}')
            box = None
        if box is None:
            missing.append(game.event_id)
        else:
            box_scores[game.event_id] = (game, box)

    # 2. Record last night's outcomes, then append the finished games to the
    #    2026-27 team games.
    new_results = _result_rows(results, games)
    new_results += _no_result_rows(picks, results, new_results, now)
    new_team_rows = _team_game_rows(team_games, list(box_scores.values()), now)
    team_games = pd.concat([team_games, pd.DataFrame(new_team_rows, columns=TEAM_GAMES_COLUMNS)
                            .astype(str)], ignore_index=True)

    # 3. Rebuild team state from 2026-27 games only.
    state, latest = _team_state(team_games)

    # 4. Pick today's eligible games.
    played = _last_played_by_schedule(games, latest, today)
    picked = set(picks['GAME_ID'])
    eligible = sorted({g.event_id: g for g in games if g.slate == today and g.counts
                       and g.status == 'scheduled' and g.tip_off - now >= PUBLISH_MARGIN
                       and g.event_id not in picked}.values(),
                      key=lambda g: (g.tip_off, g.event_id))
    new_picks = []
    if eligible:
        model, version = load_picking_model(model_path), model_version(model_path)
        for game in eligible:
            new_picks.append(_pick_row(game, state, latest, played, model, version, now))

    # 5. Regenerate the Live Record from the files as they will be written.
    picks_after = _appended(picks_text, PICK_COLUMNS, new_picks)
    results_after = _appended(results_text, RESULT_COLUMNS, new_results)
    summary = live_record(
        _read_csv(picks_after, PICK_COLUMNS, picks_path).to_dict('records'),
        _read_csv(results_after, RESULT_COLUMNS, results_path).to_dict('records'),
        _committed_models(model_path), counted)
    summary_text = json.dumps(summary, indent=2, allow_nan=False) + '\n'

    # 6. Write. Existing bytes are kept and new rows appended after them.
    _write_all([(team_games_path, _appended(team_games_text, TEAM_GAMES_COLUMNS, new_team_rows)),
                (picks_path, picks_after),
                (results_path, results_after),
                (live / LIVE_RECORD_FILE, summary_text)])

    return {
        'today': today.isoformat(),
        'slates_fetched': [d.isoformat() for d in slates],
        'team_games_added': len(new_team_rows) // 2,
        'missing_box_scores': missing,
        'results_added': [r['GAME_ID'] for r in new_results],
        'picks_added': [p['GAME_ID'] for p in new_picks],
    }


# ---------------------------------------------------------------- reading

def _read_text(path):
    return path.read_text(encoding='utf-8') if path.exists() else ''


def _read_csv(text, columns, path):
    if not text.strip():
        return pd.DataFrame(columns=columns, dtype=str)
    frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    if list(frame.columns) != columns:
        raise ValueError(f'{path} has columns {list(frame.columns)}, expected {columns}')
    return frame


def _slates_to_fetch(team_games, today, picks, results, now):
    """
    The catch-up window, plus the Slate of every Pick whose game has tipped off
    but has no result yet (it was still being played, say), so no Pick is left
    unscored. Such a Slate is fetched again each run until the game is final
    or void, at the latest RESULT_CUTOFF after Tip-off.
    """
    yesterday = today - timedelta(days=1)
    if len(team_games):
        start = min(yesterday, date.fromisoformat(team_games['GAME_DATE_REAL'].max())
                    + timedelta(days=1))
    else:
        start = min(yesterday, SEASON_FIRST_SLATE)
    days = {start + timedelta(days=i) for i in range((today - start).days + 1)}
    settled = set(results['GAME_ID'])
    for game_id, tip_off_text in zip(picks['GAME_ID'], picks['TIP_OFF_UTC']):
        tip_off = parse_tip_off(tip_off_text, f'{PICKS_FILE} {game_id}')
        if game_id not in settled and tip_off <= now:
            days.add(tip_off.astimezone(EASTERN).date())
    return sorted(days)


# ---------------------------------------------------------------- results

def _result_rows(results, games):
    """A row for each counting game newly seen final, or over without being played."""
    known = set(results['GAME_ID'])
    rows = {}
    for game in sorted(games, key=lambda g: (g.slate, g.tip_off, g.event_id)):
        if not game.counts or game.event_id in known or game.event_id in rows:
            continue
        if game.status == 'final':
            rows[game.event_id] = {
                'GAME_ID': game.event_id, 'STATUS': 'final',
                'HOME_POINTS': game.home_score, 'AWAY_POINTS': game.away_score,
                'HOME_WON': int(game.home_score > game.away_score)}
        elif game.status in UNPLAYED_STATUSES:
            rows[game.event_id] = _void_result(game.event_id, game.status)
    return list(rows.values())


def _no_result_rows(picks, results, new_results, now):
    """A NO_RESULT row for each Pick still without a result RESULT_CUTOFF after Tip-off."""
    settled = set(results['GAME_ID']) | {r['GAME_ID'] for r in new_results}
    rows = []
    for game_id, tip_off_text in zip(picks['GAME_ID'], picks['TIP_OFF_UTC']):
        if game_id in settled:
            continue
        if now - parse_tip_off(tip_off_text, f'{PICKS_FILE} {game_id}') >= RESULT_CUTOFF:
            rows.append(_void_result(game_id, NO_RESULT))
            settled.add(game_id)
    return rows


def _void_result(game_id, status):
    return {'GAME_ID': game_id, 'STATUS': status,
            'HOME_POINTS': '', 'AWAY_POINTS': '', 'HOME_WON': ''}


def _committed_models(model_path):
    """Model Version -> model, for every committed model file beside the picking model."""
    paths = {Path(model_path)} | set(Path(model_path).parent.glob('*.pkl'))
    return {model_version(p): load_picking_model(p) for p in sorted(paths) if p.exists()}


# ---------------------------------------------------------------- team games

def _pct(made, attempted):
    return round(made / attempted, 3) if attempted else 0.0


def _team_game_rows(team_games, finished, now):
    """Two training-format rows per game: the home team's, then the away team's."""
    wins = Counter(team_games.loc[team_games['WL'] == 'W', 'Team_ID'])
    losses = Counter(team_games.loc[team_games['WL'] == 'L', 'Team_ID'])
    rows = []
    for game, box in finished:
        for side, team, opponent in (('home', game.home, game.away),
                                     ('away', game.away, game.home)):
            stats = box[side]
            other = box['away' if side == 'home' else 'home']
            won = stats['PTS'] > other['PTS']
            key = str(team.nba_id)
            wins[key] += won
            losses[key] += not won
            matchup = (f'{team.abbreviation} vs. {opponent.abbreviation}' if side == 'home'
                       else f'{team.abbreviation} @ {opponent.abbreviation}')
            rows.append({
                'Team_ID': team.nba_id,
                'Game_ID': game.event_id,
                'GAME_DATE': _export_date(game.slate),
                'MATCHUP': matchup,
                'WL': 'W' if won else 'L',
                'W': wins[key],
                'L': losses[key],
                'W_PCT': round(wins[key] / (wins[key] + losses[key]), 3),
                'MIN': 240 + 25 * game.overtimes,
                'FGM': stats['FGM'], 'FGA': stats['FGA'],
                'FG_PCT': _pct(stats['FGM'], stats['FGA']),
                'FG3M': stats['FG3M'], 'FG3A': stats['FG3A'],
                'FG3_PCT': _pct(stats['FG3M'], stats['FG3A']),
                'FTM': stats['FTM'], 'FTA': stats['FTA'],
                'FT_PCT': _pct(stats['FTM'], stats['FTA']),
                'OREB': stats['OREB'], 'DREB': stats['DREB'], 'REB': stats['REB'],
                'AST': stats['AST'], 'STL': stats['STL'], 'BLK': stats['BLK'],
                'TOV': stats['TOV'], 'PF': stats['PF'], 'PTS': stats['PTS'],
                'GAME_DATE_REAL': game.slate.isoformat(),
                'DATE_ADDED': now.date().isoformat(),
            })
    return rows


MONTHS = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']


def _export_date(day):
    """The export's GAME_DATE, e.g. 'NOV 03, 2026', whatever the machine's locale."""
    return f'{MONTHS[day.month - 1]} {day.day:02d}, {day.year}'


def _team_state(team_games):
    """
    Each team's form going into its next game, built from 2026-27 games only,
    and the date of each team's latest game in that form.
    """
    if not len(team_games):
        return pd.DataFrame(columns=HISTORY_COLS), {}
    frame = team_games.copy()
    for column in TEAM_GAMES_COLUMNS:
        if column not in ('Game_ID', 'GAME_DATE', 'MATCHUP', 'WL', 'GAME_DATE_REAL', 'DATE_ADDED'):
            frame[column] = pd.to_numeric(frame[column])
    frame['Team_ID'] = frame['Team_ID'].astype(int)
    state = current_team_state(frame, start_date=SEASON_FIRST_SLATE.isoformat())
    latest = frame.groupby('Team_ID')['GAME_DATE_REAL'].max()
    return state, {int(t): date.fromisoformat(d) for t, d in latest.items()}


def _form(state, nba_id):
    """A team's state row; a team with no 2026-27 games has no form and a 1500 Elo."""
    if nba_id in state.index:
        return state.loc[nba_id]
    empty = pd.Series(np.nan, index=HISTORY_COLS, dtype=float)
    empty[['ELO_PRE', 'ELO_SLOW_PRE']] = ELO_START
    empty['GAMES_PLAYED'] = 0
    return empty


def _last_played_by_schedule(games, latest, today):
    """
    The latest day each team played before today, from the recorded team games
    and the fetched Slates. A finished game counts here even when its box score
    is missing: the team still played, so its rest is still known.
    """
    played = dict(latest)
    for game in games:
        if game.counts and game.status == 'final' and game.slate < today:
            for team in (game.home, game.away):
                if team.nba_id not in played or played[team.nba_id] < game.slate:
                    played[team.nba_id] = game.slate
    return played


# ---------------------------------------------------------------- Picks

def _rest(played, nba_id, slate):
    if nba_id not in played:
        return math.nan
    return float(min(REST_CAP, (slate - played[nba_id]).days))


def _utc_text(moment):
    return moment.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _pick_row(game, state, latest, played, model, version, now):
    home_form, away_form = _form(state, game.home.nba_id), _form(state, game.away.nba_id)
    features = pick_features(home_form, away_form,
                             _rest(played, game.home.nba_id, game.slate),
                             _rest(played, game.away.nba_id, game.slate))
    x = np.array([[features[f] for f in MODEL_FEATURES]], dtype=float)
    home_win = float(model.predict_proba(x)[0, 1])
    row = {
        'GAME_ID': game.event_id,
        'SEASON_TYPE': game.season_type,
        'TIP_OFF_UTC': _utc_text(game.tip_off),
        'PUBLISHED_UTC': _utc_text(now),
        'HOME_TEAM_ID': game.home.nba_id,
        'HOME_TEAM': game.home.abbreviation,
        'AWAY_TEAM_ID': game.away.nba_id,
        'AWAY_TEAM': game.away.abbreviation,
        'HOME_WIN_PROB': home_win,
        'PICKED_WINNER': game.home.abbreviation if home_win >= 0.5 else game.away.abbreviation,
        'MODEL_VERSION': version,
        'HOME_GAMES_PLAYED': int(home_form['GAMES_PLAYED']),
        'HOME_LATEST_GAME': _date_text(latest.get(game.home.nba_id)),
        'AWAY_GAMES_PLAYED': int(away_form['GAMES_PLAYED']),
        'AWAY_LATEST_GAME': _date_text(latest.get(game.away.nba_id)),
    }
    for name, value in zip(MODEL_FEATURES, x[0]):
        row[name] = float(value)
    return row


def _date_text(day):
    return day.isoformat() if day else ''


# ---------------------------------------------------------------- writing

def _cell(value):
    """Floats are written with repr, which reads back to the identical float."""
    if isinstance(value, float):
        return '' if math.isnan(value) else repr(value)
    return str(value)


def _appended(existing, columns, rows):
    """The file's existing text with the new rows after it; no row is ever rewritten."""
    if not rows:
        return existing
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    if not existing.strip():
        existing = ''
        writer.writerow(columns)
    elif not existing.endswith('\n'):
        existing += '\n'
    for row in rows:
        writer.writerow([_cell(row[c]) for c in columns])
    return existing + out.getvalue()


def _write_all(files):
    """
    Stage every changed file next to its target, then swap them all in, so a
    failure while writing leaves the folder as it was. A file whose text is
    unchanged is left alone.
    """
    staged = []
    try:
        for path, text in files:
            if _read_text(path) == text:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.')
            staged.append((tmp, path))
            with os.fdopen(fd, 'w', encoding='utf-8', newline='') as f:
                f.write(text)
        for tmp, path in staged:
            os.replace(tmp, path)
    finally:
        for tmp, _ in staged:
            if os.path.exists(tmp):
                os.remove(tmp)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Run one daily run against the real ESPN feed.')
    ap.add_argument('--live-dir', default=str(LIVE_DIR),
                    help='live data folder (default: live/ at the repo root)')
    args = ap.parse_args(argv)
    # Only Picks committed before their Tip-off count toward the Live Record.
    counted = commit_time_rule(Path(args.live_dir) / PICKS_FILE)
    report = daily_run(lambda: datetime.now(timezone.utc), EspnFeed(), args.live_dir,
                       counted=counted)
    for key, value in report.items():
        print(f'{key}: {value}')
    return report


if __name__ == '__main__':
    main()
