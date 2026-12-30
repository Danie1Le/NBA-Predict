"""
The daily run: score last night's games, bring this season's form up to date
from ESPN, publish a Pick for every eligible game on today's Slate that has
none yet and is at least PUBLISH_MARGIN (10 minutes) from Tip-off, then
regenerate the Live Record summary.

    cd backend && python dailyRun.py            # real ESPN feed, current UTC time

One run:
1. Reads the committed Picks, results and this season's team games from the
   live data folder. The season is today's (a new one from 1 October, see
   liveFiles.season_of), and each has its own team-games file, so a new season
   starts from no form and Elo 1500, as 2026-27 did. Its counting games are
   the ones ESPN puts in that season; any other season's are never picked.
2. Fetches every Slate of the last week through today. After a longer gap it
   starts from the latest recorded game's, and with no team games yet from the
   beginning of the season. It also refetches the Slate of any Pick past its
   Tip-off that has no result yet, until that game is final or void (at most
   RESULT_CUTOFF, 7 days, after Tip-off).
3. Records each counting game's final score, or why it was never played, in
   the results file (a postponed, canceled or forfeited game's Pick becomes a
   Void Pick, as does a Pick with no result 7 days after Tip-off), notes any past
   game it had to skip in the skipped games file (see below), then maps
   each finished game's team box scores into the 2024-25 training column
   names and appends them to the team games.
4. Rebuilds team state with the existing preprocessing on this season's games
   only, so Elo starts at 1500.
5. Appends one Pick per eligible game, made by the frozen Model Version.
6. Regenerates the Live Record summary (live_record.json, see liveRecord.py)
   from the Picks and results files and today's check, and rebuilds what the static
   site's predictor reads (model.json and form.json, see browserFiles.py):
   the frozen Model Version and each team's form. Run from the command line,
   the summary scores only Picks committed by the bot before Tip-off
   (picksGuard.py), so it needs the repository's full git history. Then all
   the changed files are written together.

Every response is fetched and checked before anything is written, so a
malformed feed fails the run and leaves every file as it was. One game's bad
data doesn't (#71): the run prints a warning and goes on without it. But several
games of which none can be read are a changed feed, and fail the run.
- A box score that is malformed, or doesn't add up (shooting that doesn't match
  the score), is treated as missing: the result counts, the form leaves it out.
- A scoreboard event that can't be read is skipped: no Pick, result or team-game
  row. A past one goes in the skipped games file, so it counts as a game without
  a Pick unless ESPN fixes it within the week that every run fetches.
- A Pick waits while either team's last game isn't known, because it is garbled
  or still being played: its rest days would be wrong for good.
Running again on
the same day only adds Picks for games that still have none. Existing rows are
never rewritten: new rows are appended to the files' existing bytes. Only the
summary, model.json and form.json are rewritten whole. The summary records the
US-Eastern date checked and its number of games (see _checked), so a day with
nothing new changes only that, once; in the offseason it changes no file.
"""

import argparse
import csv
import io
import math
import os
import tempfile
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from browserFiles import form_file, model_file
from espnFeed import (EASTERN, ESPN_TEAMS, STATUSES, UNPLAYED_STATUSES, EspnFeed, FeedError,
                      InconsistentBoxScore, parse_box_score, parse_scoreboard, parse_tip_off)
from featureEngineering import MODEL_FEATURES, pick_features
from frozenModel import PICKING_MODEL_PATH, load_picking_model, model_version
from liveFiles import (FORM_FILE, LIVE_DIR, LIVE_RECORD_FILE, MODEL_FILE, PICKS_FILE,
                       RESULTS_FILE, SKIPPED_FILE, json_text, season_of)
from liveForm import TEAM_GAMES_COLUMNS, read_csv, read_text, team_form, team_state
from liveRecord import every_pick_counts, live_record
from picksGuard import commit_time_rule
from preprocessing import REST_CAP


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

# One row per past game skipped because its scoreboard event couldn't be read (#71).
# A row stays when the game is read later; its result then stands instead.
SKIPPED_COLUMNS = ['GAME_ID', 'SLATE']

# A Pick with no result this long after its Tip-off (the game was suspended,
# say, or ESPN shows a status we don't know) is recorded as NO_RESULT, a Void
# Pick, and its Slate is no longer refetched.
RESULT_CUTOFF = timedelta(days=7)
NO_RESULT = 'no_result'

# A Pick is published only for a game at least this far from Tip-off, so the
# commit still lands before Tip-off if the push has to be retried.
PUBLISH_MARGIN = timedelta(minutes=10)

# With no game for longer than this the season is over (its longest break is
# about 10 days), so the run stops recording its checks. Tonight.js uses the
# same cutoff.
OFFSEASON_AFTER = timedelta(days=14)


def daily_run(clock, feed, live_dir=LIVE_DIR, counted=every_pick_counts):
    """
    One daily run. clock() returns the current time (timezone-aware); feed
    has scoreboard(day) and summary(event_id) returning ESPN JSON. counted(pick
    row) decides which Picks the Live Record may score: the seam for the
    commit-time rule. Returns a short report of what changed. Raises FeedError,
    writing nothing, if a response is malformed as a whole (see the module's notes).
    """
    now = clock().astimezone(timezone.utc)
    today = now.astimezone(EASTERN).date()
    season = season_of(today)
    live = Path(live_dir)
    team_games_path, picks_path = live / season.team_games_file, live / PICKS_FILE
    results_path, skipped_path = live / RESULTS_FILE, live / SKIPPED_FILE

    team_games_text = read_text(team_games_path)
    picks_text = read_text(picks_path)
    results_text = read_text(results_path)
    skipped_text = read_text(skipped_path)
    team_games = read_csv(team_games_text, TEAM_GAMES_COLUMNS, team_games_path)
    picks = read_csv(picks_text, PICK_COLUMNS, picks_path)
    results = read_csv(results_text, RESULT_COLUMNS, results_path)
    skipped = read_csv(skipped_text, SKIPPED_COLUMNS, skipped_path)

    # 1. Fetch and check every response before touching any file.
    slates = _slates_to_fetch(team_games, season, today, picks, results, now)
    games, unreadable = [], []
    for day in slates:
        on_slate, not_read = parse_scoreboard(feed.scoreboard(day), day, season)
        games += on_slate
        unreadable += not_read
    for event in unreadable:
        print(f'WARNING: skipped an event that cannot be read: {event.reason}')
    # Unknown names pass through, but a renamed one would quietly stop Picks or
    # results, so the run log and the bot's commit message say so.
    for game in {g.event_id: g for g in games}.values():
        if game.status not in STATUSES.values():
            print(f'WARNING: unknown ESPN status {game.status} for event {game.event_id}')
        if game.season_type.startswith('unknown-'):
            print(f'WARNING: unknown ESPN season type {game.season_type} '
                  f'for event {game.event_id}')

    recorded = set(team_games['Game_ID'])
    finished = sorted({g.event_id: g for g in games if g.counts and g.status == 'final'
                       and g.event_id not in recorded}.values(),
                      key=lambda g: (g.slate, g.tip_off, g.event_id))
    box_scores, missing, malformed = {}, [], []
    for game in finished:
        summary = feed.summary(game.event_id)   # a request that fails still fails the run
        try:
            box = parse_box_score(summary, game)
        except (FeedError, InconsistentBoxScore) as exc:
            # One game's bad data: leave its box score out, as if missing.
            print(f'WARNING: box score left out as missing: {exc}')
            box = None
            if isinstance(exc, FeedError):
                malformed.append((game, exc))
        if box is None:
            missing.append(game.event_id)
        else:
            box_scores[game.event_id] = (game, box)
    # Judged by Slate, over earlier runs too: once a Slate's other box scores are
    # recorded, a later run fetches only its malformed ones again.
    read_slates = {g.slate for g in games if g.event_id in recorded or g.event_id in box_scores}
    changed = [exc for game, exc in malformed if game.slate not in read_slates]
    if len(changed) > 1:
        raise FeedError(f'none of {len(changed)} box scores can be read; the first: {changed[0]}')

    # 2. Record last night's outcomes, then append the finished games to this
    #    season's team games.
    new_results = _result_rows(results, games)
    new_results += _no_result_rows(picks, results, new_results, now)
    new_skipped = _skipped_rows(skipped, unreadable, results, new_results, today)
    new_team_rows = _team_game_rows(team_games, list(box_scores.values()), now)
    team_games = pd.concat([team_games, pd.DataFrame(new_team_rows, columns=TEAM_GAMES_COLUMNS)
                            .astype(str)], ignore_index=True)

    # 3. Rebuild team state from this season's games only.
    state, latest = team_state(team_games, season)

    # 4. Pick today's eligible games.
    played, unsure = _last_played_by_schedule(games, unreadable, latest, today)
    picked = set(picks['GAME_ID'])
    eligible = sorted({g.event_id: g for g in games if g.slate == today and g.counts
                       and g.status == 'scheduled' and g.tip_off - now >= PUBLISH_MARGIN
                       and g.event_id not in picked}.values(),
                      key=lambda g: (g.tip_off, g.event_id))
    for game in [g for g in eligible if unsure & {g.home.nba_id, g.away.nba_id}]:
        print(f'WARNING: no Pick yet for event {game.event_id}: a team\'s last game is not known')
        eligible.remove(game)
    model, version = load_picking_model(), model_version()
    new_picks = [_pick_row(game, state, latest, played, model, version, now)
                 for game in eligible]

    # 5. Regenerate the Live Record from the files as they will be written.
    picks_after = _appended(picks_text, PICK_COLUMNS, new_picks)
    results_after = _appended(results_text, RESULT_COLUMNS, new_results)
    skipped_after = _appended(skipped_text, SKIPPED_COLUMNS, new_skipped)
    summary = live_record(
        read_csv(picks_after, PICK_COLUMNS, picks_path).to_dict('records'),
        read_csv(results_after, RESULT_COLUMNS, results_path).to_dict('records'),
        read_csv(skipped_after, SKIPPED_COLUMNS, skipped_path).to_dict('records'),
        _committed_models(), _checked(games, unreadable, team_games, today), counted)
    summary_text = json_text(summary)

    # 6. Write. Existing bytes are kept and new rows appended after them.
    _write_all([(team_games_path, _appended(team_games_text, TEAM_GAMES_COLUMNS, new_team_rows)),
                (picks_path, picks_after),
                (results_path, results_after),
                (skipped_path, skipped_after),
                (live / LIVE_RECORD_FILE, summary_text),
                (live / MODEL_FILE, json_text(model_file(model, version))),
                (live / FORM_FILE, json_text(form_file(team_games, season)))])

    return {
        'today': today.isoformat(),
        'slates_fetched': [d.isoformat() for d in slates],
        'team_games_added': len(new_team_rows) // 2,
        'skipped_events': list(dict.fromkeys(e.event_id for e in unreadable)),
        'missing_box_scores': missing,
        'results_added': [r['GAME_ID'] for r in new_results],
        'picks_added': [p['GAME_ID'] for p in new_picks],
    }


# ---------------------------------------------------------------- reading

def _slates_to_fetch(team_games, season, today, picks, results, now):
    """
    The last REST_CAP days, or from the latest recorded Slate after a longer
    gap. A week tells how long each team has rested, even after a game with no
    box score, and picks up what was missed, garbled or still being played (#71).
    Also the Slate of any older Pick with no result, so no Pick is left unscored.
    """
    if len(team_games):
        start = date.fromisoformat(team_games['GAME_DATE_REAL'].max())
    else:
        start = season.first_slate
    start = min(start, today - timedelta(days=REST_CAP))
    days = {start + timedelta(days=i) for i in range((today - start).days + 1)}
    settled = set(results['GAME_ID'])
    for game_id, tip_off_text in zip(picks['GAME_ID'], picks['TIP_OFF_UTC']):
        tip_off = parse_tip_off(tip_off_text, f'{PICKS_FILE} {game_id}')
        if game_id not in settled and tip_off <= now:
            days.add(tip_off.astimezone(EASTERN).date())
    return sorted(days)


def _checked(games, unreadable, team_games, today):
    """
    What Tonight needs to tell a day with no games from one not checked yet:
    today's date and how many counting games its Slate has, leaving out any
    postponed, canceled or forfeited. A skipped event that may be one is counted,
    so its day isn't taken for one with no games (#71). A date with no time, so later
    runs that day change nothing. None in the offseason, so it brings no daily commit (#63).
    """
    count = len({g.event_id for g in games if g.slate == today and g.counts
                 and g.status not in UNPLAYED_STATUSES}
                | {e.event_id for e in unreadable if e.slate == today and e.may_count})
    if not count:
        latest = team_games['GAME_DATE_REAL'].max() if len(team_games) else None
        if latest is None or today - date.fromisoformat(latest) > OFFSEASON_AFTER:
            return None
    return {'date': today.isoformat(), 'games': count}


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


def _skipped_rows(skipped, unreadable, results, new_results, today):
    """
    A row for each past game newly skipped. One on today's Slate waits until
    tomorrow: ESPN may fix it in time for its Pick.
    """
    known = set(skipped['GAME_ID']) | set(results['GAME_ID']) | {r['GAME_ID'] for r in new_results}
    rows = {e.event_id: {'GAME_ID': e.event_id, 'SLATE': e.slate.isoformat()}
            for e in unreadable if e.may_count and e.slate < today and e.event_id not in known}
    return list(rows.values())


def _void_result(game_id, status):
    return {'GAME_ID': game_id, 'STATUS': status,
            'HOME_POINTS': '', 'AWAY_POINTS': '', 'HOME_WON': ''}


def _committed_models():
    """Model Version -> model, for every committed model file beside the picking model."""
    paths = sorted(PICKING_MODEL_PATH.parent.glob('*.pkl'))
    return {model_version(p): load_picking_model(p) for p in paths}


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


def _last_played_by_schedule(games, unreadable, latest, today):
    """
    (played, unsure): the latest day each team played before today, from the
    recorded team games and the fetched Slates, and the teams for which that may
    be wrong. A finished game counts even when its box score is missing, or its
    event can't be read but still says it is final and who played. Any other
    past game that may have been played (still on, or garbled) leaves its teams
    unsure; if it doesn't say who they are, every team not seen elsewhere on
    that Slate is. A later game settles it. A Pick is permanent, so theirs wait.
    """
    past = [(g.slate, g.status, {g.home.nba_id, g.away.nba_id})
            for g in games if g.counts and g.slate < today]
    seen = {(slate, team) for slate, _, teams in past for team in teams}
    past += [(e.slate, e.status, e.nba_ids) for e in unreadable if e.may_count and e.slate < today]
    played, open_games = dict(latest), []
    for slate, status, teams in past:
        if status == 'final' and len(teams) == 2:
            for team in teams:
                played[team] = max(slate, played.get(team, slate))
        elif status not in UNPLAYED_STATUSES:
            open_games.append((slate, teams if len(teams) == 2 else
                               {t for t, _ in ESPN_TEAMS.values() if (slate, t) not in seen}))
    return played, {team for slate, teams in open_games for team in teams
                    if team not in played or played[team] < slate}


# ---------------------------------------------------------------- Picks

def _rest(played, nba_id, slate):
    if nba_id not in played:
        return math.nan
    return float(min(REST_CAP, (slate - played[nba_id]).days))


def _utc_text(moment):
    return moment.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _pick_row(game, state, latest, played, model, version, now):
    home_form = team_form(state, game.home.nba_id)
    away_form = team_form(state, game.away.nba_id)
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
            if read_text(path) == text:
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
    """Command line: one daily run against the real ESPN feed, printing its report."""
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
