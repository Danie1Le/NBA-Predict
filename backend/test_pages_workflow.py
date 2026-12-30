"""
The GitHub Pages deploy workflow (.github/workflows/pages.yml, docs/adr/0005)
and the Daily Picks workflow it follows: when they run and what they may do.
Run: python test_pages_workflow.py (also works under pytest)
"""

import sys
from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parent.parent / '.github' / 'workflows'


def load(name):
    """A workflow file's text and its parsed YAML."""
    text = (WORKFLOWS / name).read_text(encoding='utf-8')
    workflow = yaml.safe_load(text)
    # YAML 1.1 reads the key `on` as true.
    workflow['on'] = workflow.pop(True)
    return text, workflow


def test_it_deploys_on_a_push_to_master_after_daily_picks_and_by_hand():
    _, pages = load('pages.yml')
    _, daily = load('daily-picks.yml')

    assert pages['on']['push'] == {'branches': ['master']}
    assert pages['on']['workflow_run'] == {
        'workflows': [daily['name']], 'types': ['completed'], 'branches': ['master']}
    assert set(pages['on']) == {'push', 'workflow_run', 'workflow_dispatch'}


def test_daily_picks_runs_hourly_through_the_game_day_one_run_at_a_time():
    """
    #61: tried at minute 7 of every hour from 11:00 to 03:59 UTC (6am ET to
    the last late Tip-off), so the next try catches a run GitHub delays or
    skips. One run at a time, and a run in progress is never cancelled. A run
    that waited its turn starts from master's tip, not the commit it was queued on.
    """
    _, daily = load('daily-picks.yml')

    assert daily['on']['schedule'] == [{'cron': '7 0-3,11-23 * * *'}]
    assert 'workflow_dispatch' in daily['on']
    assert daily['concurrency'] == {'group': 'daily-picks', 'cancel-in-progress': False}
    [checkout] = [step for step in daily['jobs']['publish']['steps']
                  if step.get('uses', '').startswith('actions/checkout@')]
    assert checkout['with']['ref'] == '${{ github.ref }}'


def test_it_has_least_privilege_and_no_secrets():
    text, pages = load('pages.yml')

    assert pages['permissions'] == {}
    jobs = pages['jobs']
    assert jobs['build']['permissions'] == {'contents': 'read'}
    assert jobs['deploy']['permissions'] == {'pages': 'write', 'id-token': 'write'}
    uses = [step['uses'] for job in jobs.values() for step in job['steps'] if 'uses' in step]
    assert all(u.startswith('actions/') for u in uses), uses
    assert any(u.startswith('actions/deploy-pages@') for u in uses)
    assert 'secrets.' not in text


def test_it_builds_for_the_project_sites_subpath():
    _, pages = load('pages.yml')

    build = next(s for s in pages['jobs']['build']['steps'] if s.get('run') == 'npm run build')
    assert build['env'] == {'PUBLIC_URL': '/NBA-Predict'}
    upload = next(s for s in pages['jobs']['build']['steps']
                  if s.get('uses', '').startswith('actions/upload-pages-artifact@'))
    assert upload['with'] == {'path': 'frontend/build'}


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
