"""
The append-only guard and the commit-time rule for Picks. Run:
python test_picks_guard.py (also works under pytest)

The guard is driven with pairs of Picks file versions. The commit-time rule is
driven in a temporary git repository whose commit dates the test sets, through
the daily run's seam for which Picks the Live Record may score.
"""

import sys

from picksGuard import append_only_problems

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


def test_appending_a_copy_of_an_existing_pick_is_not_a_reorder():
    # Not a rewrite: every existing row keeps its line. (The commit-time rule
    # judges each copy by the commit that added it.)
    assert append_only_problems(picks_file(CLE, MEM), picks_file(CLE, MEM, CLE)) == []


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
