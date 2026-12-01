"""
The frozen picking model: the shipped logistic regression, trained once on
2024-25 and committed to the repo (see docs/adr/0002).

Its Model Version is the SHA-256 of the committed file, so anyone can check it
with `sha256sum backend/frozen/logreg-2024-25.pkl`. Nothing retrains this model
at boot; the API and the daily run load the file.

Regenerate with: cd backend && python frozenModel.py
Doing that produces a new file and so a new Model Version, with its own Live
Record. Never regenerate it to replace the Model Version Picks are already
being made with.
"""

import argparse
import hashlib
import pickle
from pathlib import Path

from featureEngineering import MODEL_FEATURES, create_features
from liveFiles import BACKEND_DIR
from preprocessing import load_and_clean_data
from trainModel import build_model

PICKING_MODEL_PATH = BACKEND_DIR / 'frozen' / 'logreg-2024-25.pkl'
TRAINING_CSV = BACKEND_DIR / 'Data' / 'NBA_GAMES.csv'
TOP_CONTRIBUTIONS = 5


def model_version(path=PICKING_MODEL_PATH):
    """The Model Version: the SHA-256 hex digest of the committed model file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_picking_model(path=PICKING_MODEL_PATH):
    """The committed logistic regression pipeline, ready for predict_proba."""
    with open(path, 'rb') as f:
        return pickle.load(f)


def top_contributions(model, row):
    """
    The largest Contributions for one matchup row (MODEL_FEATURES order, NaN
    where missing), as (feature, contribution) pairs, biggest first. A
    Contribution is the coefficient times the input standardized by the
    pipeline's own imputer and scaler, in logit units: + toward home, - toward
    away. With the intercept, all of them add up to the logit of the home-win
    probability.
    """
    imputer, scaler, logreg = (step for _, step in model.steps)
    standardized = scaler.transform(imputer.transform([row]))[0]
    pairs = [(name, float(coef * z))
             for name, z, coef in zip(MODEL_FEATURES, standardized, logreg.coef_[0])]
    return sorted(pairs, key=lambda pair: (-abs(pair[1]), pair[0]))[:TOP_CONTRIBUTIONS]


def train_picking_model(csv_path=TRAINING_CSV):
    """
    Fit the shipped logistic regression on every 2024-25 game.

    Uses the shipped features and settings (MODEL_FEATURES, build_model's
    'logreg'). The model is fitted on a plain float array in MODEL_FEATURES
    order, which is how the API and evaluate.py feed it.
    """
    games = create_features(load_and_clean_data(str(csv_path)))
    X = games[MODEL_FEATURES].values.astype(float)
    y = games['HOME_WON'].values
    return build_model('logreg').fit(X, y)


def write_picking_model(path=PICKING_MODEL_PATH, csv_path=TRAINING_CSV):
    """Train and write the picking model. Returns the new Model Version."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = train_picking_model(csv_path)
    with open(path, 'wb') as f:
        pickle.dump(model, f, protocol=4)
    return model_version(path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(PICKING_MODEL_PATH))
    ap.add_argument('--csv', default=str(TRAINING_CSV))
    args = ap.parse_args()
    version = write_picking_model(args.out, args.csv)
    print(f'Wrote {args.out}')
    print(f'Model Version {version}')
