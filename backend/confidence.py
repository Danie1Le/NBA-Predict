"""
How sure the model is, from the gap between the two teams' chances: more than
30 points is High, more than 15 is Medium, the rest is Low.

The one definition of these edges. The Backtest (evaluate.py) and the Live
Record (liveRecord.py) both split their games with it, so their accuracy by
confidence can be set side by side (#65), and the local API labels its
Predictions with it. The site calls them clear favorites, favors and a close
game (PredictionResult.js).
"""

CONFIDENCE_LABELS = ['High', 'Medium', 'Low']


def confidence_label(home_win_prob):
    """'High', 'Medium' or 'Low' for a home-win probability."""
    gap = abs(home_win_prob - (1 - home_win_prob))
    return 'High' if gap > 0.30 else 'Medium' if gap > 0.15 else 'Low'
