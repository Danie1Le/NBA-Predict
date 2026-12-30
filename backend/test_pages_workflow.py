"""
The GitHub Pages deploy workflow (.github/workflows/pages.yml, docs/adr/0005):
when it runs and what it may do. Run: python test_pages_workflow.py (also works
under pytest)
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from test_publish_picks import bash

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


def says_the_site_is_current(curl):
    """Runs the check step as Actions does (bash -e), with curl replaced by the given command."""
    _, pages = load('pages.yml')
    [step] = [s for s in pages['jobs']['check']['steps'] if s.get('id') == 'live']
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / 'output'
        output.touch()
        subprocess.run([bash(), '-e', '-c', f'curl() {{ {curl}; }}\n{step["run"]}'],
                       env={**os.environ, 'GITHUB_SHA': 'tip-sha', 'GITHUB_OUTPUT': output.as_posix()},
                       capture_output=True)
        return 'current=true' in output.read_text().splitlines()


def test_after_daily_picks_it_deploys_unless_the_live_site_is_masters_tip():
    """
    #62: most hourly runs push nothing. The live site is compared with master's
    tip, not with the commit the run started from, so a run that pushed nothing
    still repairs a deploy that failed or was dropped. Any doubt deploys.
    """
    assert says_the_site_is_current('echo tip-sha')

    assert not says_the_site_is_current('echo older-sha')
    assert not says_the_site_is_current('return 22')  # not found, or no network
    assert not says_the_site_is_current('echo tip-sha; return 28')  # cut off
    assert not says_the_site_is_current('true')  # empty answer


def test_only_a_daily_picks_run_can_skip_the_deploy():
    _, pages = load('pages.yml')
    jobs = pages['jobs']

    assert jobs['check']['permissions'] == {}
    assert jobs['check']['outputs'] == {'current': '${{ steps.live.outputs.current }}'}
    [step] = jobs['check']['steps']
    assert step['if'] == "github.event_name == 'workflow_run'"
    assert step['continue-on-error'] is True
    assert '${{' not in step['run']
    assert jobs['build']['needs'] == 'check'
    assert jobs['build']['if'] == "needs.check.outputs.current != 'true'"
    assert jobs['deploy']['needs'] == 'build'


def test_the_site_says_which_commit_it_was_built_from():
    _, pages = load('pages.yml')

    steps = [s.get('run') or s['uses'] for s in pages['jobs']['build']['steps']]
    written = steps.index('echo "$GITHUB_SHA" > frontend/build/commit.txt')
    assert steps.index('npm run build') < written < steps.index('actions/upload-pages-artifact@v3')
    assert '/NBA-Predict/commit.txt' in pages['jobs']['check']['steps'][0]['run']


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
