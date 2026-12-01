"""
The append-only guard and the commit-time rule for Picks. Run:
python test_picks_guard.py (also works under pytest)

The guard is driven with pairs of Picks file versions. The commit-time rule is
driven in a temporary git repository whose commit dates the test sets, through
the daily run's seam for which Picks the Live Record may score.
"""

import os
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from dailyRun import PICKS_FILE, RESULTS_FILE, daily_run
from picksGuard import GitHistoryError, append_only_problems, commit_time_rule
from test_daily_run import (YESTERDAY, FakeFeed, morning_feed, read_live_record, read_rows,
                            slate_before_tip_off, starting_live_folder, utc)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')


HEADER = 'GAME_ID,TIP_OFF_UTC,HOME_TEAM,AWAY_TEAM,HOME_WIN_PROB,PICKED_WINNER'
CLE = '401910054,2026-11-29T20:30:00Z,CLE,MIA,0.7,CLE'
MEM = '401910051,2026-11-29T21:00:00Z,MEM,LAL,0.4,LAL'
SAS = '401910052,2026-11-29T21:00:00Z,SAS,BOS,0.65,SAS'
NYK = '401910056,2026-11-29T23:00:00Z,NYK,ATL,0.3,ATL'


def picks_file(*rows):
    return '\n'.join((HEADER,) + rows) + '\n'


# ---------------------------------------------------------------- the guard

def test_appending_picks_passes():
    assert append_only_problems(picks_file(CLE, MEM), picks_file(CLE, MEM, SAS, NYK)) == []


def test_editing_an_existing_pick_fails_and_names_it():
    flipped = '401910054,2026-11-29T20:30:00Z,CLE,MIA,0.3,MIA'
    problems = append_only_problems(picks_file(CLE, MEM), picks_file(flipped, MEM, SAS))
    assert len(problems) == 1, problems
    assert 'edited' in problems[0] and '401910054' in problems[0], problems


def test_deleting_an_existing_pick_fails_and_names_it():
    problems = append_only_problems(picks_file(CLE, MEM, SAS), picks_file(CLE, SAS, NYK))
    assert len(problems) == 1, problems
    assert 'removed' in problems[0] and '401910051' in problems[0], problems


def test_emptying_the_picks_file_fails():
    problems = append_only_problems(picks_file(CLE, MEM), '')
    assert len(problems) == 3, problems
    assert all('removed' in p for p in problems), problems


def test_reordering_existing_picks_fails_and_names_them():
    problems = append_only_problems(picks_file(CLE, MEM, SAS), picks_file(CLE, SAS, MEM, NYK))
    assert len(problems) == 1, problems
    assert 'reordered' in problems[0], problems
    assert '401910051' in problems[0] and '401910052' in problems[0], problems


def test_appending_a_second_pick_for_a_picked_game_fails():
    # A game gets one Pick. A second row for it, even an exact copy, would
    # let a later call stand beside (or double) the first.
    flipped = '401910054,2026-11-29T20:30:00Z,CLE,MIA,0.3,MIA'
    for second in (CLE, flipped):
        problems = append_only_problems(picks_file(CLE, MEM), picks_file(CLE, MEM, second))
        assert len(problems) == 1, problems
        assert 'second Pick' in problems[0] and '401910054' in problems[0], problems


# ---------------------------------------------------------------- the commit-time rule

def git(repo, *args, when=None):
    """git in a throwaway repository, ignoring the machine's own git config."""
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1',
               GIT_AUTHOR_NAME='Picks bot', GIT_AUTHOR_EMAIL='bot@example.invalid',
               GIT_COMMITTER_NAME='Picks bot', GIT_COMMITTER_EMAIL='bot@example.invalid')
    if when:
        env.update(GIT_AUTHOR_DATE=when, GIT_COMMITTER_DATE=when)
    return subprocess.run(['git', *args], cwd=repo, env=env, check=True,
                          capture_output=True, text=True).stdout


def commit_all(repo, message, when):
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', message, when=when)


def new_repo(tmp):
    git(tmp, 'init', '-q')
    git(tmp, 'config', 'core.autocrlf', 'false')
    return Path(tmp)


def iso(moment):
    return moment.strftime('%Y-%m-%dT%H:%M:%SZ')


def picks_committed_on_time_but_one(tmp):
    """
    A repository where the morning of 2026-11-29 picks that night's ten games.
    Every Pick but the last is committed at 15:01 UTC, hours before its
    Tip-off; the last is committed a minute after its own Tip-off.
    Returns the live folder and the late Pick's row.
    """
    repo = new_repo(tmp)
    live = starting_live_folder(tmp)
    commit_all(repo, '2026-27 team games through 2026-11-28', '2026-11-28T15:00:00Z')

    daily_run(lambda: utc('2026-11-29T15:00:00'),
              FakeFeed(scoreboards={'20261129': slate_before_tip_off('20261129')}), live)
    picks_path = live / PICKS_FILE
    full = picks_path.read_bytes()
    lines = full.splitlines(keepends=True)
    late = read_rows(picks_path)[-1]
    assert len(lines) == 11, 'expected a header and ten Picks'

    picks_path.write_bytes(b''.join(lines[:-1]))
    commit_all(repo, 'Picks for 2026-11-29', '2026-11-29T15:01:00Z')
    picks_path.write_bytes(full)
    tip_off = datetime.fromisoformat(late['TIP_OFF_UTC'].replace('Z', '+00:00'))
    commit_all(repo, 'A late Pick', iso(tip_off + timedelta(minutes=1)))
    return live, late


def test_a_pick_committed_after_tip_off_is_left_out_of_the_live_record():
    with tempfile.TemporaryDirectory() as tmp:
        live, late = picks_committed_on_time_but_one(tmp)
        daily_run(lambda: utc('2026-11-30T15:00:00'), morning_feed(), live,
                  counted=commit_time_rule(live / PICKS_FILE))
        record = read_live_record(live)
        results = {r['GAME_ID']: r for r in read_rows(live / RESULTS_FILE)}

    on_time = sorted(set(YESTERDAY) - {late['GAME_ID']})
    [version] = record['model_versions']
    assert version['scored_games'] == 9
    assert sorted(p['game_id'] for p in record['recent']) == on_time
    # The late game still has its final score; only its Pick goes unscored.
    assert results[late['GAME_ID']]['STATUS'] == 'final'


def test_a_pick_never_committed_is_not_counted():
    with tempfile.TemporaryDirectory() as tmp:
        repo = new_repo(tmp)
        live = starting_live_folder(tmp)
        commit_all(repo, '2026-27 team games through 2026-11-28', '2026-11-28T15:00:00Z')
        daily_run(lambda: utc('2026-11-29T15:00:00'),
                  FakeFeed(scoreboards={'20261129': slate_before_tip_off('20261129')}), live)
        daily_run(lambda: utc('2026-11-30T15:00:00'), morning_feed(), live,
                  counted=commit_time_rule(live / PICKS_FILE))
        record = read_live_record(live)
    [version] = record['model_versions']
    assert version['scored_games'] == 0
    assert record['recent'] == []


def test_commit_times_refuse_a_shallow_clone():
    """A shallow clone blames every line on its newest commit, so it must not be trusted."""
    with tempfile.TemporaryDirectory() as tmp:
        origin = Path(tmp) / 'origin'
        origin.mkdir()
        new_repo(origin)
        (origin / 'picks.csv').write_text(picks_file(CLE), encoding='utf-8')
        commit_all(origin, 'First Pick', '2026-11-29T15:00:00Z')
        (origin / 'picks.csv').write_text(picks_file(CLE, MEM), encoding='utf-8')
        commit_all(origin, 'Second Pick', '2026-11-29T15:30:00Z')
        git(tmp, 'clone', '-q', '--depth', '1', origin.as_uri(), 'shallow')
        try:
            commit_time_rule(Path(tmp) / 'shallow' / 'picks.csv')
        except GitHistoryError as exc:
            assert 'shallow' in str(exc), exc
        else:
            raise AssertionError('a shallow clone was trusted for commit times')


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
