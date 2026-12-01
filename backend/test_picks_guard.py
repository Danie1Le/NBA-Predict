"""
The append-only guard and the commit-time rule for Picks. Run:
python test_picks_guard.py (also works under pytest)

The guard is driven with pairs of Picks file versions. The commit-time rule is
driven in a temporary git repository whose commit dates the test sets, through
the daily run's seam for which Picks the Live Record may score.
"""

import io
import os
import re
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

from dailyRun import PICKS_FILE, RESULTS_FILE, daily_run
from picksGuard import (GitHistoryError, PickCommit, append_only_problems, commit_time_rule,
                        main, pick_commits)
from test_daily_run import (YESTERDAY, FakeFeed, morning_feed, read_live_record, read_rows,
                            slate_before_tip_off, starting_live_folder, utc)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')


HEADER = 'GAME_ID,TIP_OFF_UTC,PUBLISHED_UTC,HOME_TEAM,AWAY_TEAM,HOME_WIN_PROB,PICKED_WINNER'
CLE = '401910054,2026-11-29T20:30:00Z,2026-11-29T15:00:00Z,CLE,MIA,0.7,CLE'
MEM = '401910051,2026-11-29T21:00:00Z,2026-11-29T15:00:00Z,MEM,LAL,0.4,LAL'
SAS = '401910052,2026-11-29T21:00:00Z,2026-11-29T15:00:00Z,SAS,BOS,0.65,SAS'
NYK = '401910056,2026-11-29T23:00:00Z,2026-11-29T15:00:00Z,NYK,ATL,0.3,ATL'
FLIPPED_CLE = '401910054,2026-11-29T20:30:00Z,2026-11-29T15:00:00Z,CLE,MIA,0.3,MIA'


def picks_file(*rows):
    return '\n'.join((HEADER,) + rows) + '\n'


# ---------------------------------------------------------------- the guard

def test_appending_picks_passes():
    assert append_only_problems(picks_file(CLE, MEM), picks_file(CLE, MEM, SAS, NYK)) == []


def test_editing_an_existing_pick_fails_and_names_it():
    flipped = FLIPPED_CLE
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
    flipped = FLIPPED_CLE
    for second in (CLE, flipped):
        problems = append_only_problems(picks_file(CLE, MEM), picks_file(CLE, MEM, second))
        assert len(problems) == 1, problems
        assert 'second Pick' in problems[0] and '401910054' in problems[0], problems


# ---------------------------------------------------------------- the commit-time rule

# The daily job commits as GitHub's Actions bot; anyone else is a person.
BOT = ('github-actions[bot]', '41898282+github-actions[bot]@users.noreply.github.com')
OWNER = ('Owner', 'owner@example.com')


def git(repo, *args, when=None, author=BOT, committer=BOT):
    """git in a throwaway repository, ignoring the machine's own git config."""
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1',
               GIT_AUTHOR_NAME=author[0], GIT_AUTHOR_EMAIL=author[1],
               GIT_COMMITTER_NAME=committer[0], GIT_COMMITTER_EMAIL=committer[1])
    if when:
        env.update(GIT_AUTHOR_DATE=when, GIT_COMMITTER_DATE=when)
    return subprocess.run(['git', *args], cwd=repo, env=env, check=True,
                          capture_output=True, text=True).stdout


def commit_all(repo, message, when, author=BOT, committer=BOT):
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', message, when=when, author=author, committer=committer)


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


def test_a_listed_final_pick_says_whether_the_live_record_counts_it():
    """
    A day off on 2026-11-30 leaves 2026-11-29 as the summary's Slate, so the
    late Pick is listed with its final score but flagged as not scored, and
    the site gives it no right or wrong mark.
    """
    with tempfile.TemporaryDirectory() as tmp:
        live, late = picks_committed_on_time_but_one(tmp)
        daily_run(lambda: utc('2026-11-30T15:00:00'),
                  FakeFeed(scoreboards={'20261130': {'events': []}}), live,
                  counted=commit_time_rule(live / PICKS_FILE))
        record = read_live_record(live)

    assert record['as_of'] == '2026-11-29'
    listed = {p['game_id']: p for p in record['today']}
    assert sorted(listed) == sorted(YESTERDAY)
    assert listed[late['GAME_ID']]['result'] is not None
    assert {g: p['scored'] for g, p in listed.items()} == \
        {g: g != late['GAME_ID'] for g in YESTERDAY}
    assert all(p['scored'] for p in record['recent'])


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


def two_pick_repo(folder):
    """CLE-MIA committed at 15:00 UTC, then MEM-LAL appended at 21:30, after its Tip-off."""
    folder.mkdir(exist_ok=True)
    new_repo(folder)
    (folder / 'picks.csv').write_text(picks_file(CLE), encoding='utf-8')
    commit_all(folder, 'First Pick', '2026-11-29T15:00:00Z')
    (folder / 'picks.csv').write_text(picks_file(CLE, MEM), encoding='utf-8')
    commit_all(folder, 'Second Pick', '2026-11-29T21:30:00Z')
    return folder / 'picks.csv'


def test_each_picks_commit_time_is_reported_from_git_history():
    with tempfile.TemporaryDirectory() as tmp:
        picks = two_pick_repo(Path(tmp))
        first, second = git(tmp, 'log', '--reverse', '--format=%H').split()
        reported = pick_commits(picks)
    assert [(p.row['GAME_ID'], p.commit, iso(p.committed_utc), p.counts) for p in reported] == [
        ('401910054', first, '2026-11-29T15:00:00Z', True),
        ('401910051', second, '2026-11-29T21:30:00Z', False),
    ]


def counted_in_repo(tmp, row, when, author=BOT, committer=BOT):
    """Commits a Picks file holding row at time when; does the commit-time rule count it?"""
    repo = new_repo(tmp)
    (repo / 'picks.csv').write_text(picks_file(row), encoding='utf-8')
    commit_all(repo, 'A Pick', when, author=author, committer=committer)
    header, values = HEADER.split(','), row.split(',')
    return commit_time_rule(repo / 'picks.csv')(dict(zip(header, values)))


def test_a_bot_commit_before_tip_off_counts():
    # CLE-MIA: published 15:00, Tip-off 20:30.
    with tempfile.TemporaryDirectory() as tmp:
        assert counted_in_repo(tmp, CLE, '2026-11-29T15:01:00Z')


def test_a_backdated_human_commit_does_not_count():
    """Anyone can set a commit's dates; only the scheduled job's bot commits are trusted."""
    for author, committer in ((OWNER, OWNER), (BOT, OWNER), (OWNER, BOT)):
        with tempfile.TemporaryDirectory() as tmp:
            assert not counted_in_repo(tmp, CLE, '2026-11-29T15:01:00Z',
                                       author=author, committer=committer), (author, committer)


def test_a_pick_commit_must_name_who_made_it():
    """No identity defaults to the bot, so a forgotten one can't pass the bot-only check."""
    row = dict(zip(HEADER.split(','), CLE.split(',')))
    try:
        PickCommit(row, 'a' * 40, utc('2026-11-29T15:01:00'))
    except TypeError:
        return
    raise AssertionError('PickCommit accepted a Pick with no author or committer')


def test_a_commit_dated_before_its_pick_was_published_does_not_count():
    """A commit can't hold a Pick made after it, so its date was set back."""
    with tempfile.TemporaryDirectory() as tmp:
        assert not counted_in_repo(tmp, CLE, '2026-11-29T14:59:00Z')


def test_a_commit_at_the_published_time_counts():
    with tempfile.TemporaryDirectory() as tmp:
        assert counted_in_repo(tmp, CLE, '2026-11-29T15:00:00Z')


def test_commit_times_refuse_a_shallow_clone():
    """A shallow clone blames every line on its newest commit, so it must not be trusted."""
    with tempfile.TemporaryDirectory() as tmp:
        origin = two_pick_repo(Path(tmp) / 'origin').parent
        git(tmp, 'clone', '-q', '--depth', '1', origin.as_uri(), 'shallow')
        try:
            commit_time_rule(Path(tmp) / 'shallow' / 'picks.csv')
        except GitHistoryError as exc:
            assert 'shallow' in str(exc), exc
        else:
            raise AssertionError('a shallow clone was trusted for commit times')


# ---------------------------------------------------------------- the command CI runs

def guard(*args):
    """Run the guard's command line in-process; returns (exit code, printed text)."""
    out = io.StringIO()
    with redirect_stdout(out):
        code = main(list(args))
    return code, out.getvalue()


def test_the_check_passes_a_commit_that_only_appends_picks():
    with tempfile.TemporaryDirectory() as tmp:
        picks = two_pick_repo(Path(tmp))
        code, text = guard('check', '--base', 'HEAD~1', '--picks', str(picks))
    assert code == 0, text


def test_the_check_fails_a_commit_that_edits_an_existing_pick():
    with tempfile.TemporaryDirectory() as tmp:
        picks = two_pick_repo(Path(tmp))
        picks.write_text(picks_file(FLIPPED_CLE, MEM),
                         encoding='utf-8')
        commit_all(tmp, 'Flip CLE-MIA after the game', '2026-11-30T15:00:00Z')
        code, text = guard('check', '--base', 'HEAD~1', '--picks', str(picks))
    assert code == 1, text
    assert 'edited' in text and '401910054' in text, text


def test_the_check_passes_the_first_picks_file():
    with tempfile.TemporaryDirectory() as tmp:
        repo = new_repo(tmp)
        (repo / 'README.md').write_text('No Picks yet.\n', encoding='utf-8')
        commit_all(repo, 'Before Picks began', '2026-11-28T15:00:00Z')
        (repo / 'picks.csv').write_text(picks_file(CLE), encoding='utf-8')
        code, text = guard('check', '--base', 'HEAD', '--picks', str(repo / 'picks.csv'))
    assert code == 0, text


def test_the_check_fails_when_the_picks_file_is_deleted():
    with tempfile.TemporaryDirectory() as tmp:
        picks = two_pick_repo(Path(tmp))
        picks.unlink()
        code, text = guard('check', '--base', 'HEAD', '--picks', str(picks))
    assert code == 1 and 'removed' in text, text


def test_the_check_fails_when_the_picks_folder_is_deleted():
    with tempfile.TemporaryDirectory() as tmp:
        repo = new_repo(tmp)
        picks = repo / 'live' / 'picks.csv'
        picks.parent.mkdir()
        picks.write_text(picks_file(CLE, MEM), encoding='utf-8')
        commit_all(repo, 'Picks', '2026-11-29T15:00:00Z')
        picks.unlink()
        picks.parent.rmdir()
        code, text = guard('check', '--base', 'HEAD', '--picks', str(picks))
    assert code == 1 and 'removed' in text, text


def test_the_check_fails_loudly_on_an_unknown_base():
    with tempfile.TemporaryDirectory() as tmp:
        picks = two_pick_repo(Path(tmp))
        code, text = guard('check', '--base', 'no-such-ref', '--picks', str(picks))
    assert code == 2, text


def test_every_push_to_master_gets_its_own_ci_run():
    """
    GitHub drops a pending run when a newer one joins its concurrency group,
    so pushes to master sharing a group could skip a push's append-only check.
    """
    ci = Path(__file__).resolve().parents[1] / '.github' / 'workflows' / 'ci.yml'
    group = re.search(r'^  group: (.+)$', ci.read_text(encoding='utf-8'), re.M)
    assert group and 'github.run_id' in group.group(1), group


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
