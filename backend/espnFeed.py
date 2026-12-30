"""
ESPN's free public NBA JSON, read and checked (docs/adr/0001).

Two endpoints, no key: the scoreboard for one US-Eastern day, and the summary
for one game. The feed is undocumented, so every field the daily run relies on
is checked here, and a response that does not have it raises FeedError rather
than being guessed at. One event that can't be read is that event's bad data, not
a changed feed, so it comes back as an UnreadableEvent and the run goes on (#71).

Box scores come out in the column names of the 2024-25 training export
(Data/NBA_GAMES.csv), so the existing preprocessing runs on them unchanged.
"""

import gzip
import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

from liveFiles import parse_utc

EASTERN = ZoneInfo('America/New_York')

SCOREBOARD_URL = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={day}'
SUMMARY_URL = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}'

# ESPN team id -> (NBA team id, NBA abbreviation), as in Data/NBA_TEAMS.csv.
# Six abbreviations differ (GS, NY, NO, SA, UTAH, WSH), so map by id.
ESPN_TEAMS = {
    '1': (1610612737, 'ATL'), '2': (1610612738, 'BOS'), '3': (1610612740, 'NOP'),
    '4': (1610612741, 'CHI'), '5': (1610612739, 'CLE'), '6': (1610612742, 'DAL'),
    '7': (1610612743, 'DEN'), '8': (1610612765, 'DET'), '9': (1610612744, 'GSW'),
    '10': (1610612745, 'HOU'), '11': (1610612754, 'IND'), '12': (1610612746, 'LAC'),
    '13': (1610612747, 'LAL'), '14': (1610612748, 'MIA'), '15': (1610612749, 'MIL'),
    '16': (1610612750, 'MIN'), '17': (1610612751, 'BKN'), '18': (1610612752, 'NYK'),
    '19': (1610612753, 'ORL'), '20': (1610612755, 'PHI'), '21': (1610612756, 'PHX'),
    '22': (1610612757, 'POR'), '23': (1610612758, 'SAC'), '24': (1610612759, 'SAS'),
    '25': (1610612760, 'OKC'), '26': (1610612762, 'UTA'), '27': (1610612764, 'WAS'),
    '28': (1610612761, 'TOR'), '29': (1610612763, 'MEM'), '30': (1610612766, 'CHA'),
}

STATUSES = {
    'STATUS_SCHEDULED': 'scheduled',
    'STATUS_IN_PROGRESS': 'in_progress',
    'STATUS_HALFTIME': 'in_progress',
    'STATUS_END_PERIOD': 'in_progress',   # between periods; not yet seen on the feed
    'STATUS_FINAL': 'final',
    'STATUS_POSTPONED': 'postponed',
    # Not yet seen on the feed (explore notes), but ESPN's names for a game
    # that is over without being played. Both spellings of canceled are used.
    'STATUS_CANCELED': 'canceled',
    'STATUS_CANCELLED': 'canceled',
    'STATUS_FORFEIT': 'forfeit',
}

# Statuses of a game that is over without being played: its Pick is a Void Pick.
UNPLAYED_STATUSES = {'postponed', 'canceled', 'forfeit'}

# Season types whose games count. Preseason (1) and All-Star do not.
COUNTING_SEASON_TYPES = {'regular-season', 'nba-cup', 'play-in', 'playoffs'}


class FeedError(Exception):
    """An ESPN response did not have the shape the daily run relies on."""


class InconsistentBoxScore(Exception):
    """
    A well-formed box score whose numbers contradict each other, such as
    shooting that doesn't add up to the score. That is one game's bad data, not
    a changed feed, so the daily run treats the box score as missing.
    """


@dataclass(frozen=True)
class Team:
    """An NBA team: ESPN's team id with the NBA id and abbreviation the model uses."""
    espn_id: str
    nba_id: int
    abbreviation: str


@dataclass(frozen=True)
class Game:
    """One event on a scoreboard."""
    event_id: str
    tip_off: datetime          # scheduled start, UTC
    slate: date                # the US-Eastern day the game belongs to
    status: str                # a STATUSES value, or ESPN's raw name for any other
    season_type: str           # regular-season, nba-cup, play-in, playoffs, preseason, all-star
    home: Team                 # None for games that don't count (their teams may not be NBA teams)
    away: Team
    home_score: int
    away_score: int
    overtimes: int

    @property
    def counts(self):
        return self.season_type in COUNTING_SEASON_TYPES


@dataclass(frozen=True)
class UnreadableEvent:
    """An event on a scoreboard that can't be read as a Game, and what can still be told of it."""
    event_id: str
    slate: date
    reason: str                # names the scoreboard and the event
    status: str                # as Game's; None if it can't be read
    may_count: bool            # False if it is readably preseason, All-Star, postponed or the like
    nba_ids: frozenset         # its NBA teams that can be read


class EspnFeed:
    """The real feed. Retries a failed request a few times, then raises."""
    attempts, pause, timeout = 4, 5.0, 30

    def scoreboard(self, day):
        """ESPN's scoreboard JSON for one US-Eastern day."""
        return self._get(SCOREBOARD_URL.format(day=day.strftime('%Y%m%d')))

    def summary(self, event_id):
        """ESPN's summary JSON for one event, which holds its box score."""
        return self._get(SUMMARY_URL.format(event_id=event_id))

    def _get(self, url):
        request = urllib.request.Request(url, headers={
            'User-Agent': 'nba-predict-daily-run', 'Accept-Encoding': 'gzip'})
        for attempt in range(1, self.attempts + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = response.read()
                    if response.headers.get('Content-Encoding') == 'gzip':
                        body = gzip.decompress(body)
                return json.loads(body.decode('utf-8'))
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == self.attempts:
                    raise FeedError(f'{url} failed after {attempt} attempts: {exc}') from exc
                time.sleep(self.pause * attempt)
            except ValueError as exc:
                raise FeedError(f'{url} did not return JSON: {exc}') from exc


# ---------------------------------------------------------------- validation

def _get(obj, *path, kind=None, where=''):
    """obj[path[0]][path[1]]..., or FeedError naming the missing field."""
    for key in path:
        try:
            obj = obj[key]
        except (KeyError, IndexError, TypeError):
            raise FeedError(f'{where}: missing {".".join(map(str, path))}') from None
    if kind is not None and not isinstance(obj, kind):
        raise FeedError(f'{where}: {".".join(map(str, path))} is {type(obj).__name__}, '
                        f'expected {kind}')
    return obj


def _int(text, where):
    try:
        return int(text)
    except (TypeError, ValueError, OverflowError):
        raise FeedError(f'{where}: {text!r} is not a whole number') from None


def parse_tip_off(text, where):
    """ESPN writes '2026-11-25T22:00Z' (no seconds). FeedError naming where if it's off."""
    try:
        return parse_utc(text)
    except ValueError as exc:
        raise FeedError(f'{where}: bad date: {exc}') from None


def _status(event, where):
    name = _get(event, 'status', 'type', 'name', kind=str, where=where)
    return STATUSES.get(name, name)


def _competition(event, where):
    return _get(event, 'competitions', 0, kind=dict, where=where)


def _competitors(event, where):
    return _get(_competition(event, where), 'competitors', kind=list, where=where)


def _season_type(event, season, where):
    """The event's season type; 'season-<year>' for a counting game ESPN puts in another season."""
    kind = _espn_season_type(event, _competition(event, where), where)
    year = _get(event, 'season', 'year', kind=int, where=where)
    return f'season-{year}' if year != season.end_year and kind in COUNTING_SEASON_TYPES else kind


def _espn_season_type(event, competition, where):
    type_id = _get(event, 'season', 'type', kind=int, where=where)
    kind = (competition.get('type') or {}).get('abbreviation', '')
    headlines = [n.get('headline') or '' for n in competition.get('notes') or []
                 if isinstance(n, dict)]
    if type_id == 1:
        return 'preseason'
    if type_id == 3:
        return 'playoffs'
    if type_id == 5:
        return 'play-in'
    if type_id == 2:
        if kind == 'ALLSTAR':
            return 'all-star'
        if kind == 'CC' or any(h.startswith('NBA Cup') for h in headlines):
            return 'nba-cup'
        return 'regular-season'
    return f'unknown-{type_id}'


def _espn_id(competitor, where):
    return str(_get(competitor, 'team', 'id', where=where))


def _team(competitor, counts, where):
    espn_id = _espn_id(competitor, where)
    _get(competitor, 'team', 'abbreviation', kind=str, where=where)
    if espn_id in ESPN_TEAMS:
        nba_id, abbreviation = ESPN_TEAMS[espn_id]
        return Team(espn_id, nba_id, abbreviation)
    if counts:
        raise FeedError(f'{where}: ESPN team id {espn_id} is not an NBA team')
    return None


# What reading a malformed event raises: a missing or wrong field that was
# checked for, or an optional one of an unexpected type.
UNREADABLE = (FeedError, AttributeError, TypeError)


def parse_scoreboard(payload, slate, season):
    """
    One day's scoreboard as (games, unreadable): the games, and an
    UnreadableEvent for each event that can't be read. A game ESPN puts in a
    season other than season (a liveFiles.Season) doesn't count. Raises
    FeedError if the response as a whole is off: it has no events list, an event
    has no id to log and retry it by, or it looks like a changed feed rather than
    one bad event, with several games unreadable and none read, or none of the
    same status (ESPN could change scheduled events and not finished ones).
    """
    where = f'scoreboard {slate:%Y%m%d}'
    games, unreadable = [], []
    for event in _get(payload, 'events', kind=list, where=where):
        event_id = str(_get(event, 'id', kind=(str, int), where=where))
        here = f'{where} event {event_id}'
        try:
            games.append(_game(event, event_id, slate, season, here))
        except UNREADABLE as exc:
            reason = str(exc) if isinstance(exc, FeedError) else f'{here}: {exc}'
            unreadable.append(_unreadable_event(event, event_id, slate, season, here, reason))
    lost = Counter(e.status for e in unreadable if e.may_count)
    read = {g.status for g in games if g.counts}
    for status, count in lost.items():
        if count > 1 and status not in read:
            raise FeedError(f'{where}: none of {count} {status} events can be read; '
                            f'the first: {next(e.reason for e in unreadable if e.status == status)}')
    if lost.total() > 1 and not read:
        raise FeedError(f'{where}: no event can be read; the first: {unreadable[0].reason}')
    return games, unreadable


def _game(event, event_id, slate, season, where):
    competitors = _competitors(event, where)
    sides = {_get(c, 'homeAway', kind=str, where=where): c for c in competitors}
    if set(sides) != {'home', 'away'} or len(competitors) != 2:
        raise FeedError(f'{where}: expected one home and one away competitor')

    season_type = _season_type(event, season, where)
    counts = season_type in COUNTING_SEASON_TYPES
    return Game(
        event_id=event_id,
        tip_off=parse_tip_off(_get(event, 'date', kind=str, where=where), where),
        slate=slate,
        status=_status(event, where),
        season_type=season_type,
        home=_team(sides['home'], counts, where),
        away=_team(sides['away'], counts, where),
        home_score=_int(_get(sides['home'], 'score', where=where), where),
        away_score=_int(_get(sides['away'], 'score', where=where), where),
        overtimes=_overtimes(_get(event, 'status', 'type').get('detail') or ''),
    )


def _unreadable_event(event, event_id, slate, season, where, reason):
    """Whatever of the event still reads on its own; nothing is filled in for the rest."""
    def read(part, *args):
        try:
            return part(*args, where)
        except UNREADABLE:
            return None

    status, season_type = read(_status, event), read(_season_type, event, season)
    espn_ids = [read(_espn_id, competitor) for competitor in read(_competitors, event) or []]
    return UnreadableEvent(
        event_id=event_id, slate=slate, reason=reason, status=status,
        may_count=(season_type is None or season_type in COUNTING_SEASON_TYPES)
        and status not in UNPLAYED_STATUSES,
        nba_ids=frozenset(ESPN_TEAMS[i][0] for i in espn_ids if i in ESPN_TEAMS))


def _overtimes(detail):
    """'Final/OT' is one overtime, 'Final/2OT' two. ESPN's period count is not reliable."""
    match = re.search(r'/(\d*)OT\b', detail)
    if not match:
        return 0
    return int(match.group(1) or 1)


# ---------------------------------------------------------------- box scores

# Training column -> ESPN statistic name. Shooting splits come as "made-attempted".
SPLITS = {
    ('FGM', 'FGA'): 'fieldGoalsMade-fieldGoalsAttempted',
    ('FG3M', 'FG3A'): 'threePointFieldGoalsMade-threePointFieldGoalsAttempted',
    ('FTM', 'FTA'): 'freeThrowsMade-freeThrowsAttempted',
}
COUNTS = {
    'OREB': 'offensiveRebounds', 'DREB': 'defensiveRebounds', 'REB': 'totalRebounds',
    'AST': 'assists', 'STL': 'steals', 'BLK': 'blocks',
    # The export's TOV is the players' turnovers; ESPN's totalTurnovers adds
    # team turnovers and matched the export in only 12 of 40 checked games.
    'TOV': 'turnovers',
    'PF': 'fouls',
}


def parse_box_score(payload, game):
    """
    Each team's box score for a final game, keyed by 'home' and 'away', in
    training column names (shooting, rebounds, assists, steals, blocks,
    turnovers, fouls, points). Returns None when ESPN has no box score for the
    game; raises FeedError when it claims one that is malformed, and
    InconsistentBoxScore when it is well-formed but its numbers disagree.
    """
    where = f'summary {game.event_id}'
    header = _get(payload, 'header', 'competitions', 0, kind=dict, where=where)
    header_id = str(_get(payload, 'header', 'id', where=where))
    if header_id != game.event_id:
        raise FeedError(f'{where}: header is for event {header_id}')
    if header.get('boxscoreAvailable') is False or header.get('boxscoreSource', 'full') != 'full':
        return None

    teams = _get(payload, 'boxscore', 'teams', kind=list, where=where)
    by_id = {}
    for team in teams:
        by_id[str(_get(team, 'team', 'id', where=where))] = team
    expected = {'home': game.home, 'away': game.away}
    scores = {'home': game.home_score, 'away': game.away_score}
    out = {}
    for side, team in expected.items():
        if team.espn_id not in by_id or len(teams) != 2:
            raise FeedError(f'{where}: box score does not list teams '
                            f'{game.home.espn_id} and {game.away.espn_id}')
        stats = {}
        for stat in _get(by_id[team.espn_id], 'statistics', kind=list, where=where):
            if isinstance(stat, dict) and 'name' in stat:
                stats[stat['name']] = stat.get('displayValue')
        here = f'{where} team {team.abbreviation}'
        row = {}
        for (made, attempted), name in SPLITS.items():
            if name not in stats:
                raise FeedError(f'{here}: missing statistic {name}')
            parts = str(stats[name]).split('-')
            if len(parts) != 2:
                raise FeedError(f'{here}: {name} is {stats[name]!r}, expected made-attempted')
            row[made], row[attempted] = _int(parts[0], here), _int(parts[1], here)
        for column, name in COUNTS.items():
            if name not in stats:
                raise FeedError(f'{here}: missing statistic {name}')
            row[column] = _int(stats[name], here)
        row['PTS'] = scores[side]
        if 2 * row['FGM'] + row['FG3M'] + row['FTM'] != row['PTS']:
            raise InconsistentBoxScore(f'{here}: shooting adds up to '
                            f'{2 * row["FGM"] + row["FG3M"] + row["FTM"]}, score is {row["PTS"]}')
        out[side] = row
    return out
