"""
The append-only guard for the Picks file, and the commit-time rule
(docs/adr/0002).

Picks are only ever appended. The guard compares two versions of the Picks
file and reports every existing row that was changed, reordered or removed.

A Pick counts toward the Live Record only if the commit that added its line is
timestamped before the game's Tip-off. The commit timestamp is git's committer
date, read from `git blame` of the Picks file at HEAD. GitHub keeps its own
push log for only 90 days, so the commit timestamp decides; the GitHub Actions
run log is backup evidence.
"""

import csv
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple


def append_only_problems(old_text, new_text):
    """
    What breaks the append-only rule going from old_text to new_text, one
    message per problem; an empty list means the new version only appends.
    Rows are compared as exact lines. A game gets one Pick, so an appended row
    for a game that already has one is a problem too.
    """
    old, new = old_text.splitlines(), new_text.splitlines()
    new_by_id = {}
    for line in new:
        new_by_id.setdefault(_game_id(line), line)

    # Existing rows that are gone: edited if their game still has a row, else removed.
    problems = []
    for number, line in enumerate(old, 1):
        if line in new:
            continue
        label = _label(number, line)
        after = new_by_id.get(_game_id(line))
        if after is not None:
            problems.append(f'{label} was edited.\n  before: {line}\n  after:  {after}')
        else:
            problems.append(f'{label} was removed.\n  was: {line}')
    if problems:
        return problems

    # Every existing row is still there, so any difference in them is a reorder.
    for number, (before, after) in enumerate(zip(old, new), 1):
        if before != after:
            return [f'Existing rows were reordered: {_label(number, before)} now holds '
                    f'the Pick for GAME_ID {_game_id(after)}.']

    first_line = {}
    for number, line in enumerate(new, 1):
        first_line.setdefault(_game_id(line), number)
    return [f'{_label(number, line)} is a second Pick for that game '
            f'(its first is on line {first_line[_game_id(line)]}).\n  added: {line}'
            for number, line in enumerate(new[len(old):], len(old) + 1)
            if first_line[_game_id(line)] != number]


class PickCommit(NamedTuple):
    """One committed Pick and the commit that added its line."""
    row: dict            # the Pick row as read from the file, every value a string
    commit: str          # full commit hash
    committed_utc: datetime

    @property
    def tip_off_utc(self):
        return _utc(self.row['TIP_OFF_UTC'])

    @property
    def counts(self):
        """Committed strictly before Tip-off."""
        return self.committed_utc < self.tip_off_utc


class GitHistoryError(RuntimeError):
    """The git history can't show when Picks were committed."""


def pick_commits(picks_path):
    """
    Every Pick in the Picks file as committed at HEAD, in file order, each with
    the commit that added its line. Picks not yet committed are not listed; a
    Picks file not in HEAD gives an empty list. Raises GitHistoryError outside
    a git repository or in a shallow clone, where every line would be blamed
    on the shallow boundary commit.
    """
    path = Path(picks_path)
    folder, name = path.parent, path.name
    try:
        shallow = _git(folder, 'rev-parse', '--is-shallow-repository').strip()
    except subprocess.CalledProcessError as exc:
        raise GitHistoryError(f'{folder} is not in a git repository: {exc.stderr.strip()}')
    if shallow == 'true':
        raise GitHistoryError('This is a shallow clone, so commit times would be wrong. '
                              'Fetch the full history (actions/checkout with fetch-depth: 0).')
    try:
        _git(folder, 'cat-file', '-e', f'HEAD:./{name}')
    except subprocess.CalledProcessError:
        return []

    blamed = _git(folder, 'blame', '--line-porcelain', 'HEAD', '--', name)
    # Each line of the file comes as '<commit> <line numbers>', then 'key value'
    # headers, then the line itself after a tab.
    header, picks, info = None, [], {}
    for line in blamed.splitlines():
        if not line.startswith('\t'):
            key, _, value = line.partition(' ')
            if info:
                info[key] = value
            else:
                info['commit'] = key
            continue
        values = next(csv.reader([line[1:]]), [])
        if header is None:
            header = values
        elif values:
            committed = datetime.fromtimestamp(int(info['committer-time']), timezone.utc)
            picks.append(PickCommit(dict(zip(header, values)), info['commit'], committed))
        info = {}
    return picks


def commit_time_rule(picks_path):
    """
    The predicate for daily_run(counted=...): a Pick row counts only if a
    commit at or before HEAD added that exact row before the game's Tip-off.
    Rows not yet committed don't count. Should one row appear twice, its
    latest commit decides.
    """
    latest = {}
    for pick in pick_commits(picks_path):
        key = _row_key(pick.row)
        if key not in latest or pick.committed_utc > latest[key].committed_utc:
            latest[key] = pick

    def counted(row):
        pick = latest.get(_row_key(row))
        return pick is not None and pick.counts
    return counted


def _row_key(row):
    return tuple(sorted((str(k), str(v)) for k, v in row.items()))


def _utc(text):
    return datetime.fromisoformat(text.replace('Z', '+00:00')).astimezone(timezone.utc)


def _git(folder, *args):
    return subprocess.run(['git', *args], cwd=folder, check=True, capture_output=True,
                          text=True, encoding='utf-8').stdout


def _game_id(line):
    fields = next(csv.reader([line]), [''])
    return fields[0] if fields else ''


def _label(number, line):
    if number == 1:
        return 'Line 1 (the header)'
    return f'Line {number} (the Pick for GAME_ID {_game_id(line)})'
