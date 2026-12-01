"""
The GitHub Pages deploy workflow (.github/workflows/pages.yml, docs/adr/0005):
when it runs and what it may do. Run: python test_pages_workflow.py (also works
under pytest)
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
    assert 'workflow_dispatch' in pages['on']
    assert set(pages['on']) == {'push', 'workflow_run', 'workflow_dispatch'}


def test_it_has_least_privilege_and_no_secrets():
    text, pages = load('pages.yml')

    assert pages['permissions'] == {}
    jobs = pages['jobs']
    assert jobs['build']['permissions'] == {'contents': 'read'}
    assert jobs['deploy']['permissions'] == {'pages': 'write', 'id-token': 'write'}
    uses = [step['uses'] for job in jobs.values() for step in job['steps'] if 'uses' in step]
    assert all(u.startswith('actions/') for u in uses), uses
    assert any(u.startswith('actions/upload-pages-artifact@') for u in uses)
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
