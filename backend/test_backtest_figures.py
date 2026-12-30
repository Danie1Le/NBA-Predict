"""
Checks that the Backtest figures the site prints by confidence are the ones
the walk-forward gives. Run by pytest.
"""

import json
from pathlib import Path

from confidence import CONFIDENCE_LABELS, confidence_label
from evaluate import walk_forward
from featureEngineering import MODEL_FEATURES, create_features
from preprocessing import load_and_clean_data

FIGURES = Path(__file__).resolve().parent.parent / 'frontend' / 'src' / 'backtestConfidence.json'


def test_the_sites_backtest_accuracy_by_confidence_is_the_walk_forwards():
    games = create_features(load_and_clean_data('Data/NBA_GAMES.csv'))
    y = games['HOME_WON'].values
    probs, index, _ = walk_forward(games[MODEL_FEATURES].values.astype(float), y, 'logreg')
    right = {label: [] for label in CONFIDENCE_LABELS}
    for p, won in zip(probs, y[index]):
        right[confidence_label(p)].append((p >= 0.5) == won)
    assert json.loads(FIGURES.read_text(encoding='utf-8')) == [
        {'confidence': label, 'scored_games': len(right[label]), 'correct': int(sum(right[label]))}
        for label in CONFIDENCE_LABELS]
