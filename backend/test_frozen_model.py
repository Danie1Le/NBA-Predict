"""
Checks that the committed picking model is the frozen Model Version it claims
to be. Run: python test_frozen_model.py (also works under pytest)

The Live Record only means something if the model that makes Picks cannot
change under it. These tests retrain from scratch and hash the file from its
raw bytes rather than trusting the code that wrote it.
"""

import hashlib
import sys
import warnings

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from featureEngineering import MODEL_FEATURES, create_features
from frozenModel import (PICKING_MODEL_PATH, load_picking_model, model_version,
                         train_picking_model)
from preprocessing import load_and_clean_data

warnings.filterwarnings('ignore')
CSV = 'Data/NBA_GAMES.csv'

# The API logs with emoji; a Windows console's default codepage cannot print them.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')


def _season_features():
    games = create_features(load_and_clean_data(CSV))
    return games[MODEL_FEATURES].values.astype(float)


def test_committed_model_matches_a_fresh_train_on_2024_25():
    X = _season_features()
    committed = load_picking_model().predict_proba(X)[:, 1]
    fresh = train_picking_model(CSV).predict_proba(X)[:, 1]
    assert np.allclose(committed, fresh, rtol=0, atol=1e-9), \
        f'committed model differs from a fresh train by {np.abs(committed - fresh).max():.2e}'
    # A model that ignored its features would also agree with itself.
    assert committed.std() > 0.05, 'committed model gives near-constant probabilities'
    print(f'  {len(X)} probabilities match a fresh train on 2024-25')


def test_model_version_is_the_committed_files_sha256():
    with open(PICKING_MODEL_PATH, 'rb') as f:
        expected = hashlib.sha256(f.read()).hexdigest()
    assert model_version() == expected, f'{model_version()} != sha256 {expected}'
    assert len(expected) == 64
    print(f'  Model Version {expected[:12]}... is the file hash')


def test_committed_model_file_is_tracked_not_ignored():
    """The *.pkl gitignore must not swallow the one file that is meant to be committed."""
    import subprocess
    rel = PICKING_MODEL_PATH.relative_to(PICKING_MODEL_PATH.parents[1]).as_posix()
    ignored = subprocess.run(['git', 'check-ignore', '-q', rel],
                             cwd=PICKING_MODEL_PATH.parents[1]).returncode == 0
    assert not ignored, f'{rel} is gitignored, so the frozen model would not be committed'


class api_for:
    """
    Drive the real ASGI app: run its startup, then send it HTTP requests.

    Speaks ASGI directly so the tests need nothing beyond the API's own
    dependencies (FastAPI's TestClient needs a matching httpx).
    """

    def __init__(self, picking_model_path=None, live_dir=None, clock=None):
        from main import create_app
        from frozenModel import PICKING_MODEL_PATH
        # By default the live folder has no 2026-27 team games, so form is the
        # 2024-25 state these tests compare against, whatever live/ holds.
        if live_dir is None:
            live_dir = Path(__file__).resolve().parent / 'test_data' / 'no_live_games'
        self.app = create_app(picking_model_path or PICKING_MODEL_PATH, live_dir=live_dir,
                              clock=clock or (lambda: datetime(2026, 12, 1, 15, tzinfo=timezone.utc)))

    def __enter__(self):
        import asyncio
        self.loop = asyncio.new_event_loop()
        self.lifespan_in = asyncio.Queue()
        self.lifespan_out = asyncio.Queue()

        async def receive():
            return await self.lifespan_in.get()

        async def send(message):
            await self.lifespan_out.put(message)

        self.lifespan = self.loop.create_task(
            self.app({'type': 'lifespan', 'asgi': {'version': '3.0'}}, receive, send))
        self.lifespan_in.put_nowait({'type': 'lifespan.startup'})
        message = self.loop.run_until_complete(self.lifespan_out.get())
        assert message['type'] == 'lifespan.startup.complete', message
        return self

    def __exit__(self, *exc):
        self.lifespan_in.put_nowait({'type': 'lifespan.shutdown'})
        self.loop.run_until_complete(self.lifespan_out.get())
        self.loop.run_until_complete(self.lifespan)
        self.loop.close()

    def _request(self, method, path, payload=None):
        import json
        body = b'' if payload is None else json.dumps(payload).encode()
        scope = {'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1',
                 'method': method, 'path': path, 'raw_path': path.encode(),
                 'query_string': b'', 'root_path': '', 'scheme': 'http',
                 'server': ('test', 80), 'client': ('test', 1),
                 'headers': [(b'host', b'test'), (b'content-type', b'application/json'),
                             (b'content-length', str(len(body)).encode())]}
        sent, chunks = [False], []

        async def receive():
            if not sent[0]:
                sent[0] = True
                return {'type': 'http.request', 'body': body, 'more_body': False}
            return {'type': 'http.disconnect'}

        async def send(message):
            if message['type'] == 'http.response.start':
                chunks.append(message['status'])
            elif message['type'] == 'http.response.body':
                chunks.append(message.get('body', b''))

        self.loop.run_until_complete(self.app(scope, receive, send))
        status, data = chunks[0], b''.join(chunks[1:])
        assert status == 200, f'{method} {path} returned {status}: {data[:300]!r}'
        return json.loads(data)

    def get(self, path):
        return self._request('GET', path)

    def post(self, path, json):
        return self._request('POST', path, json)


def test_api_serves_logreg_from_the_committed_file_without_training_at_startup():
    from preprocessing import current_team_state
    from featureEngineering import matchup_features
    state = current_team_state(CSV)
    home, away = int(state.index[0]), int(state.index[1])
    row = matchup_features(state.loc[home], state.loc[away])
    X = np.array([[row[f] for f in MODEL_FEATURES]], dtype=float)
    expected = load_picking_model().predict_proba(X)[0, 1]

    with api_for() as client:
        models = client.get('/models')
        assert models['available_models'] == ['logreg'], \
            f'startup should load only the frozen model, found {models["available_models"]}'
        assert models['model_version'] == model_version()

        body = client.post('/predict', json={'home_team_id': home, 'away_team_id': away,
                                             'model_type': 'logreg'})
    assert body['model_used'] == 'logreg'
    assert body['model_version'] == model_version()
    assert abs(body['home_win_probability'] - expected) < 1e-12, \
        f'{body["home_win_probability"]} != committed model {expected}'


def test_api_reads_whichever_file_it_is_given():
    """A model that differs from a fresh train proves the API loads the file, not a retrain."""
    import pickle
    import tempfile
    from pathlib import Path
    from trainModel import build_model
    games = create_features(load_and_clean_data(CSV))
    X = games[MODEL_FEATURES].values.astype(float)
    other = build_model('logreg').fit(X[:200], games['HOME_WON'].values[:200])

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'other.pkl'
        with open(path, 'wb') as f:
            pickle.dump(other, f)
        other_version = hashlib.sha256(path.read_bytes()).hexdigest()

        from preprocessing import current_team_state
        from featureEngineering import matchup_features
        state = current_team_state(CSV)
        home, away = int(state.index[2]), int(state.index[3])
        row = matchup_features(state.loc[home], state.loc[away])
        x = np.array([[row[f] for f in MODEL_FEATURES]], dtype=float)

        with api_for(path) as client:
            body = client.post('/predict', json={'home_team_id': home, 'away_team_id': away,
                                                 'model_type': 'logreg'})
    assert body['model_version'] == other_version
    assert abs(body['home_win_probability'] - other.predict_proba(x)[0, 1]) < 1e-12
    assert abs(body['home_win_probability'] - load_picking_model().predict_proba(x)[0, 1]) > 1e-6


def test_other_models_stay_selectable():
    state = None
    from preprocessing import current_team_state
    state = current_team_state(CSV)
    home, away = int(state.index[0]), int(state.index[1])
    with api_for() as client:
        body = client.post('/predict', json={'home_team_id': home, 'away_team_id': away,
                                             'model_type': 'rf'})
        assert body['model_used'] == 'rf', body
        assert body.get('model_version') is None, 'only the frozen logreg has a Model Version'
        # Training the others on demand must not replace the frozen model.
        again = client.post('/predict', json={'home_team_id': home, 'away_team_id': away,
                                              'model_type': 'logreg'})
    assert again['model_version'] == model_version()


def test_top_contributions_break_a_magnitude_tie_by_feature_name():
    """Equal-size Contributions (either sign) sort by name; matchup.test.js checks the same rule in JS."""
    from types import SimpleNamespace
    from frozenModel import top_contributions
    identity = SimpleNamespace(transform=lambda rows: np.asarray(rows, dtype=float))
    n = len(MODEL_FEATURES)
    coef = np.array([1.0 if i % 2 else -1.0 for i in range(n)])
    model = SimpleNamespace(steps=[('imputer', identity), ('scaler', identity),
                                   ('logreg', SimpleNamespace(coef_=[coef]))])
    top = top_contributions(model, [1.0] * n)
    assert [name for name, _ in top] == sorted(MODEL_FEATURES)[:5]
    assert all(abs(c) == 1.0 for _, c in top)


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
