"""
The append-only guard for the Picks file, and the commit-time rule
(docs/adr/0002).

Picks are only ever appended. The guard compares two versions of the Picks
file and reports every existing row that was changed, reordered or removed.

A Pick counts toward the Live Record only if the commit that added its line
- was authored and committed by the scheduled job's bot, github-actions[bot]
  (anyone can set a commit's dates, so a person's commit is never trusted);
- is timestamped before the game's Tip-off; and
- is timestamped at or after the Pick's own published time (a commit can't
  hold a Pick made after it, so an earlier date was set back by hand).
The commit timestamp is git's committer date, read from `git blame` of the
Picks file at HEAD. GitHub keeps its own push log for only 90 days, so the
commit timestamp decides; the GitHub Actions run log is backup evidence.
"""

import argparse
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


# The identity the scheduled job commits as (.github/scripts/publish-picks.sh).
BOT = ('github-actions[bot]', '41898282+github-actions[bot]@users.noreply.github.com')


class PickCommit(NamedTuple):
    """One committed Pick and the commit that added its line."""
    row: dict            # the Pick row as read from the file, every value a string
    commit: str          # full commit hash
    committed_utc: datetime
    author: tuple = BOT      # (name, email) of the commit's author
    committer: tuple = BOT   # (name, email) of the commit's committer

    @property
    def tip_off_utc(self):
        return _utc(self.row['TIP_OFF_UTC'])

    @property
    def why_not_counted(self):
        """Why this Pick may not be scored, or '' if it counts."""
        if self.author != BOT or self.committer != BOT:
            return f'not committed by {BOT[0]}'
        if self.committed_utc >= self.tip_off_utc:
            return 'committed at or after Tip-off'
        published = self.row.get('PUBLISHED_UTC') or ''
        if not published:
            return 'no published time'
        if self.committed_utc < _utc(published):
            return 'committed before it was published'
        return ''

    @property
    def counts(self):
        """A bot commit, before Tip-off and at or after the Pick was published."""
        return not self.why_not_counted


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
    folder, name = _locate(picks_path)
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
            picks.append(PickCommit(dict(zip(header, values)), info['commit'], committed,
                                    _identity(info, 'author'), _identity(info, 'committer')))
        info = {}
    return picks


def commit_time_rule(picks_path):
    """
    The predicate for daily_run(counted=...): a Pick row counts only if a
    commit at or before HEAD added that exact row, and that commit counts
    (PickCommit.counts: the bot's, before Tip-off, not before publishing).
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


def _identity(info, role):
    """(name, email) from blame's '<role>' and '<role>-mail <email>' headers."""
    return info.get(role, ''), info.get(f'{role}-mail', '').strip('<>')


def _row_key(row):
    return tuple(sorted((str(k), str(v)) for k, v in row.items()))


def _utc(text):
    return datetime.fromisoformat(text.replace('Z', '+00:00')).astimezone(timezone.utc)


def _locate(picks_path):
    """
    The nearest existing folder above the Picks file, to run git in, and the
    file's path from there, so a deleted folder is still found in a commit.
    """
    path = Path(picks_path).resolve()
    folder = path.parent
    while not folder.is_dir():
        folder = folder.parent
    return folder, path.relative_to(folder).as_posix()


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


# ---------------------------------------------------------------- command line

DEFAULT_PICKS = Path(__file__).resolve().parent.parent / 'live' / 'picks.csv'


def committed_text(picks_path, rev):
    """
    The Picks file's text at commit rev, or '' if it isn't in that commit.
    Raises GitHistoryError if rev isn't a commit in this repository.
    """
    folder, name = _locate(picks_path)
    try:
        _git(folder, 'rev-parse', '--verify', '--quiet', f'{rev}^{{commit}}')
    except subprocess.CalledProcessError:
        raise GitHistoryError(f'{rev!r} is not a commit in this repository '
                              '(is the history fetched? actions/checkout needs fetch-depth: 0)')
    try:
        return _git(folder, 'show', f'{rev}:./{name}')
    except subprocess.CalledProcessError:
        return ''


def main(argv=None):
    """
    python picksGuard.py check --base <commit>   the Picks file vs its version at <commit>
    python picksGuard.py times                   each committed Pick's commit time

    Exit code 0 when the check passes, 1 when it fails, 2 when git can't answer.
    """
    ap = argparse.ArgumentParser(description='Append-only guard and commit times for Picks.')
    commands = ap.add_subparsers(dest='command', required=True)
    check = commands.add_parser('check', help='fail if the Picks file changed, reordered or '
                                'removed a row since --base, or added a second Pick for a game')
    check.add_argument('--base', required=True,
                       help='commit to compare against, e.g. the PR base or HEAD~1')
    times = commands.add_parser('times', help="list each committed Pick's commit and whether "
                                'it counts (a bot commit before Tip-off)')
    for command in (check, times):
        command.add_argument('--picks', default=str(DEFAULT_PICKS),
                             help='the Picks file (default: live/picks.csv)')
    args = ap.parse_args(argv)
    picks = Path(args.picks).resolve()

    try:
        if args.command == 'check':
            return _check(picks, args.base)
        return _times(picks)
    except GitHistoryError as exc:
        print(f'ERROR: {exc}')
        return 2


def _check(picks, base):
    old = committed_text(picks, base)
    new = picks.read_text(encoding='utf-8') if picks.exists() else ''
    problems = append_only_problems(old, new)
    for problem in problems:
        print(f'APPEND-ONLY VIOLATION: {problem}')
    if problems:
        return 1
    print(f'Append-only check passed: {picks.name} only appends to its version at {base} '
          f'({len(old.splitlines())} -> {len(new.splitlines())} lines).')
    return 0


def _times(picks):
    reported = pick_commits(picks)
    print(f"{'GAME_ID':<11} {'TIP_OFF_UTC':<21} {'COMMITTED_UTC':<21} {'COMMIT':<9} COUNTS")
    for pick in reported:
        print(f"{pick.row['GAME_ID']:<11} {pick.row['TIP_OFF_UTC']:<21} "
              f"{pick.committed_utc.strftime('%Y-%m-%dT%H:%M:%SZ'):<21} "
              f"{pick.commit[:8]:<9} {'yes' if pick.counts else 'no: ' + pick.why_not_counted}")
    counted = sum(p.counts for p in reported)
    print(f'{counted} of {len(reported)} committed Picks count: committed by {BOT[0]} '
          'before Tip-off, not before they were published.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
