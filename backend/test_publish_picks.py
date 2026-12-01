"""
The scheduled job's publish step, .github/scripts/publish-picks.sh. Run:
python test_publish_picks.py (also works under pytest)

Each test builds a temporary repository with a bare `origin`, the real publish
script and append-only guard, and a stand-in daily run that leaves the Picks
file the way the test needs. It runs the script as the workflow does and checks
what reached `origin`: the commits, their author and the Picks file.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')

BACKEND = Path(__file__).resolve().parent
REPO = BACKEND.parent
SCRIPT = REPO / '.github' / 'scripts' / 'publish-picks.sh'
BOT = 'github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>'

HEADER = 'GAME_ID,TIP_OFF_UTC,HOME_TEAM,AWAY_TEAM,HOME_WIN_PROB,PICKED_WINNER'
CLE = '401910054,2026-11-29T20:30:00Z,CLE,MIA,0.7,CLE'
MEM = '401910051,2026-11-29T21:00:00Z,MEM,LAL,0.4,LAL'
SAS = '401910061,2026-11-30T21:00:00Z,SAS,BOS,0.65,SAS'


def picks_file(*rows):
    return '\n'.join((HEADER,) + rows) + '\n'


def bash():
    """Git's bash on Windows (not WSL's, which comes first on PATH); bash elsewhere."""
    if os.name == 'nt':
        git_root = Path(shutil.which('git')).resolve().parent.parent
        for candidate in (git_root / 'bin' / 'bash.exe', git_root / 'usr' / 'bin' / 'bash.exe'):
            if candidate.exists():
                return str(candidate)
    return shutil.which('bash')


# Whatever machine runs these tests, git and the script see the same setup: a
# default branch other than master (newer git and many machines use main), and
# GitHub's GITHUB_REF_NAME pointing at another ref, as on a pull request's CI
# run. The script must still push to the branch it has checked out.
CI_LIKE_ENV = dict(os.environ, GIT_CONFIG_COUNT='1', GIT_CONFIG_KEY_0='init.defaultBranch',
                   GIT_CONFIG_VALUE_0='main', GITHUB_REF_NAME='13/merge')


def git(folder, *args):
    return subprocess.run(['git', *args], cwd=folder, check=True, capture_output=True,
                          text=True, encoding='utf-8', env=CI_LIKE_ENV).stdout.strip()


def commit_all(folder, message):
    git(folder, 'add', '-A')
    git(folder, '-c', 'user.name=Owner', '-c', 'user.email=owner@example.com',
        'commit', '-q', '-m', message)


def stand_in_daily_run(clone, picks_after):
    """A daily run that leaves live/picks.csv as picks_after and prints its report."""
    (clone / 'backend' / 'dailyRun.py').write_text(
        'from pathlib import Path\n'
        "picks = Path(__file__).resolve().parent.parent / 'live' / 'picks.csv'\n"
        f"picks.write_bytes({picks_after.encode('utf-8')!r})\n"
        "print('today: 2026-11-30')\n"
        "print('picks_added: [stand-in]')\n",
        encoding='utf-8')


def set_up(tmp, picks_before):
    """A bare origin holding the starting Picks, and a full clone of it on master."""
    tmp = Path(tmp)
    origin, seed, clone = tmp / 'origin.git', tmp / 'seed', tmp / 'clone'
    git(tmp, 'init', '-q', '--bare', '-b', 'master', str(origin))
    git(tmp, 'init', '-q', '-b', 'master', str(seed))
    (seed / 'backend').mkdir()
    (seed / 'live').mkdir()
    (seed / '.github' / 'scripts').mkdir(parents=True)
    for module in ('picksGuard.py', 'liveFiles.py'):   # the guard and its imports
        shutil.copy(BACKEND / module, seed / 'backend' / module)
    shutil.copy(SCRIPT, seed / '.github' / 'scripts' / 'publish-picks.sh')
    (seed / 'live' / 'picks.csv').write_bytes(picks_before.encode('utf-8'))
    stand_in_daily_run(seed, picks_before)
    commit_all(seed, 'Starting Picks')
    git(seed, 'push', '-q', str(origin), 'master')
    git(tmp, 'clone', '-q', str(origin), str(clone))
    return origin, clone


def publish(clone, picks_after, **extra_env):
    """Runs the publish script as the workflow does, from the repository root."""
    stand_in_daily_run(clone, picks_after)
    env = dict(CI_LIKE_ENV, PUBLISH_RETRY_DELAY='0', **extra_env)
    return subprocess.run([bash(), '.github/scripts/publish-picks.sh'], cwd=clone, env=env,
                          capture_output=True, text=True, encoding='utf-8')


def origin_picks(origin):
    return git(origin, 'show', 'master:live/picks.csv') + '\n'


def test_new_picks_are_committed_by_the_bot_and_pushed():
    with tempfile.TemporaryDirectory() as tmp:
        origin, clone = set_up(tmp, picks_file(CLE, MEM))
        before = git(origin, 'rev-parse', 'master')

        ran = publish(clone, picks_file(CLE, MEM, SAS))

        assert ran.returncode == 0, ran.stdout + ran.stderr
        assert origin_picks(origin) == picks_file(CLE, MEM, SAS)
        assert git(origin, 'rev-parse', 'master~1') == before
        assert git(origin, 'log', '-1', '--format=%an <%ae>', 'master') == BOT
        assert git(origin, 'log', '-1', '--format=%cn <%ce>', 'master') == BOT
        message = git(origin, 'log', '-1', '--format=%B', 'master')
        assert '2026-11-30' in message.splitlines()[0], message


def test_a_run_with_nothing_new_makes_no_commit():
    with tempfile.TemporaryDirectory() as tmp:
        origin, clone = set_up(tmp, picks_file(CLE, MEM))
        before = git(origin, 'rev-parse', 'master')

        ran = publish(clone, picks_file(CLE, MEM))

        assert ran.returncode == 0, ran.stdout + ran.stderr
        assert git(origin, 'rev-parse', 'master') == before
        assert git(clone, 'rev-parse', 'HEAD') == before


def test_a_run_that_edits_a_pick_fails_without_pushing():
    flipped = '401910054,2026-11-29T20:30:00Z,CLE,MIA,0.3,MIA'
    with tempfile.TemporaryDirectory() as tmp:
        origin, clone = set_up(tmp, picks_file(CLE, MEM))
        before = git(origin, 'rev-parse', 'master')

        ran = publish(clone, picks_file(flipped, MEM, SAS))

        assert ran.returncode != 0, ran.stdout + ran.stderr
        assert 'APPEND-ONLY VIOLATION' in ran.stdout, ran.stdout
        assert git(origin, 'rev-parse', 'master') == before
        assert git(clone, 'rev-parse', 'HEAD') == before


def test_a_run_on_another_branch_commits_nothing():
    """Picks are published to master only; a manual run on a branch must not count."""
    with tempfile.TemporaryDirectory() as tmp:
        origin, clone = set_up(tmp, picks_file(CLE, MEM))
        git(clone, 'checkout', '-q', '-b', 'feature')
        before = git(clone, 'rev-parse', 'HEAD')

        ran = publish(clone, picks_file(CLE, MEM, SAS))

        assert ran.returncode != 0, ran.stdout + ran.stderr
        assert 'master' in ran.stderr, ran.stderr
        assert git(clone, 'rev-parse', 'HEAD') == before
        assert 'feature' not in git(origin, 'branch', '--list')


def test_the_test_only_switch_lets_another_branch_publish():
    with tempfile.TemporaryDirectory() as tmp:
        origin, clone = set_up(tmp, picks_file(CLE, MEM))
        git(clone, 'checkout', '-q', '-b', 'feature')

        ran = publish(clone, picks_file(CLE, MEM, SAS), PUBLISH_PICKS_ANY_BRANCH_FOR_TESTS='1')

        assert ran.returncode == 0, ran.stdout + ran.stderr
        assert git(origin, 'show', 'feature:live/picks.csv') + '\n' == picks_file(CLE, MEM, SAS)


def owner_pushes_meanwhile(tmp, origin):
    """Someone pushes an unrelated commit to master after the job checked out."""
    other = Path(tmp) / 'other'
    git(tmp, 'clone', '-q', str(origin), str(other))
    (other / 'README.md').write_text('Moved on.\n', encoding='utf-8')
    commit_all(other, 'README while the job runs')
    git(other, 'push', '-q', 'origin', 'master')
    return git(other, 'rev-parse', 'HEAD')


def test_when_master_moved_the_pick_commit_is_merged_not_rebased():
    """
    A rebase would recreate the Pick commit with a new committer time, which
    the commit-time rule reads. A merge keeps the Pick commit as it was made.
    """
    with tempfile.TemporaryDirectory() as tmp:
        origin, clone = set_up(tmp, picks_file(CLE, MEM))
        started_at = git(clone, 'rev-parse', 'HEAD')
        theirs = owner_pushes_meanwhile(tmp, origin)

        ran = publish(clone, picks_file(CLE, MEM, SAS))

        assert ran.returncode == 0, ran.stdout + ran.stderr
        assert origin_picks(origin) == picks_file(CLE, MEM, SAS)
        assert git(origin, 'show', 'master:README.md') == 'Moved on.'
        # master is a merge of the Pick commit (first parent) and their commit.
        parents = git(origin, 'log', '-1', '--format=%P', 'master').split()
        assert len(parents) == 2 and parents[1] == theirs, parents
        # The Pick commit still sits on the commit the job started from, so it
        # was not rebased, and it is the bot's.
        pick_commit = parents[0]
        assert git(origin, 'rev-parse', f'{pick_commit}~1') == started_at
        assert git(origin, 'log', '-1', '--format=%an <%ae>', pick_commit) == BOT
        assert git(origin, 'log', '-1', '--format=%an <%ae>', 'master') == BOT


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
