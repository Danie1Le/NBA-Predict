"""
The Live Record summary, derived only from the committed Picks, results and
skipped games files (and the committed model files, for Contributions), plus the Slate the
daily run last checked. The daily run regenerates it as live/live_record.json.

Shape (dates are US-Eastern Slate dates, times are UTC):

    {
      "as_of": "2026-11-30",                 # latest Slate with a published Pick or a
                                             # Scored Game; null before the first Pick
      "checked": {"date": "2026-11-30",      # the last Slate the daily run checked and
                  "games": 7},               # its counting games; null in the offseason
      "home_baseline_probability": 0.541,    # fixed before Picks began (ADR-0002)
      "coverage": {                          # the games played since Picks began (#64);
        "games": 11,                         # null until one is final; a past game the
                                             # feed garbled counts as one with no Pick (#71)
        "with_pick": 8,                      # had a Pick, whether or not it counts
        "not_counted": 0                     # of those, left out by the commit-time rule
      },
      "model_versions": [                    # one Live Record per Model Version,
        {                                    # oldest start first
          "model_version": "<sha256 of the model file>",
          "start_date": "2026-11-29",        # Slate date the first Pick was published on
          "as_of": "2026-11-30",
          "scored_games": 10, "correct": 7,
          "accuracy": 0.7,                   # null until a game is scored
          "accuracy_ci95": [0.397, 0.892],   # Wilson score interval; null until scored
          "brier": 0.21,
          "home_baseline": {"accuracy": 0.5, "brier": 0.249},
          "by_confidence": [                 # always High, Medium, Low (confidence.py)
            {"confidence": "High", "scored_games": 6, "correct": 5}
          ],
          "running_accuracy": [              # one point per Slate with a Scored Game
            {"date": "2026-11-29", "scored_games": 10,
             "accuracy": 0.7, "home_baseline_accuracy": 0.5}
          ]
        }
      ],
      "today": [<pick>, ...],                # the as_of Slate's Picks, in Tip-off order
      "recent_waiting": 0,                   # Picks on the latest scored Slate with no result
                                             # yet: above 0, that Slate isn't complete (#66)
      "recent": [<pick>, ...]                # latest Scored Games' Picks, newest first
    }

    <pick> = {
      "game_id", "slate", "tip_off_utc", "published_utc", "season_type",
      "model_version", "home_team", "away_team",
      "home_win_prob", "picked_winner",
      "void": false,                         # true for a Void Pick
      "void_reason": null | "postponed" | "canceled" | "forfeit" | "no_result",
      "result": null | {"home_points", "away_points", "winner", "correct"},
      "scored": false,                       # true only for a Scored Game the Live Record
                                             #   counts: final, and counted by the
                                             #   commit-time rule; a final Pick it
                                             #   leaves out still has its result
      "contributions": null | [              # top 5 by size; null if no committed
        {"feature", "feature_value",         #   model file has this Model Version
         "contribution",                     # logit units, + toward home, - toward away
         "toward": "home" | "away", "team"}
      ]
    }

A Contribution is the logistic regression coefficient times the input's
standardized value (the committed pipeline's imputer, then scaler), computed
from the values the Pick stored, never from rebuilt team state (ADR-0004).
"""

import math

from confidence import CONFIDENCE_LABELS, confidence_label
from espnFeed import EASTERN
from featureEngineering import MODEL_FEATURES
from frozenModel import top_contributions
from liveFiles import parse_utc

HOME_BASELINE_PROBABILITY = 0.541
# At least a full Slate, 15 games: the site counts the latest Slate's results from these (#66).
RECENT_PICKS = 20
Z_95 = 1.959963984540054


def every_pick_counts(pick):
    """
    The default for which Picks may be scored, for folders outside git. The
    real daily run passes the commit-time rule instead (a Pick counts only if
    the bot's commit adding it is timestamped before Tip-off; see picksGuard.py).
    """
    return True


def live_record(picks, results, skipped, models, checked, counted=every_pick_counts):
    """
    The summary as a JSON-ready dict. picks, results and skipped are lists of
    row dicts as read from the files; models maps Model Version -> fitted pipeline;
    checked is the daily run's {"date", "games"} for today's Slate, passed
    through as it is; counted(pick_row) says whether a Pick may be scored.

    It depends on nothing but its inputs, not even the date it is made: as_of
    is its latest data's date, so a day that adds nothing changes only checked.
    """
    outcome = {r['GAME_ID']: r for r in results}
    entries = [_entry(p, outcome.get(p['GAME_ID']), models, counted) for p in picks]
    as_of = _as_of(entries)

    versions = []
    for version in dict.fromkeys(p['MODEL_VERSION'] for p in picks):
        mine = [e for e in entries if e['model_version'] == version]
        versions.append(_version_record(version, mine, as_of))
    versions.sort(key=lambda v: (v['start_date'], v['model_version']))

    todays = sorted((e for e in entries if e['slate'] == as_of),
                    key=lambda e: (e['tip_off_utc'], e['game_id']))
    scored = sorted((e for e in entries if e['scored']),
                    key=lambda e: (e['tip_off_utc'], e['game_id']), reverse=True)
    return {
        'as_of': as_of,
        'checked': checked,
        'home_baseline_probability': HOME_BASELINE_PROBABILITY,
        'coverage': _coverage(results, skipped, entries),
        'model_versions': versions,
        'today': [_public(e) for e in todays],
        'recent_waiting': sum(e['slate'] == scored[0]['slate'] and not e['void'] and e['result'] is None
                              for e in entries) if scored else 0,
        'recent': [_public(e) for e in scored[:RECENT_PICKS]],
    }


def _as_of(entries):
    """The latest Slate a Pick was published on or a Scored Game was played on; None before any."""
    dates = [e['published_slate'] for e in entries] + [e['slate'] for e in entries if e['scored']]
    return max(dates, default=None)


def _coverage(results, skipped, entries):
    """
    How many games played since Picks began had a Pick (#64). The results file
    is the one that has every counting game, picked or not, even one whose box
    score is missing from the team games. It has no dates, but the daily run
    appends to it in Slate order, so the count starts at the first game with a
    Pick. A game postponed, canceled or not final yet is not in it as final, so
    it is neither covered nor missed. A past game skipped because the feed garbled
    it (#71) has no result either, but with no Pick it is known to be missed.
    """
    picked = {e['game_id']: e for e in entries}
    start = next((i for i, r in enumerate(results) if r['GAME_ID'] in picked), len(results))
    final = [r['GAME_ID'] for r in results[start:] if r['STATUS'] == 'final']
    if not final:
        return None
    with_pick = [picked[game_id] for game_id in final if game_id in picked]
    first_slate = min(e['slate'] for e in entries)
    known = picked.keys() | {r['GAME_ID'] for r in results}
    missed = [s for s in skipped if s['GAME_ID'] not in known and s['SLATE'] >= first_slate]
    return {'games': len(final) + len(missed), 'with_pick': len(with_pick),
            'not_counted': sum(not e['scored'] for e in with_pick)}


# ---------------------------------------------------------------- one Pick

def _slate_of(utc_text):
    return parse_utc(utc_text).astimezone(EASTERN).date()


def _entry(pick, result, models, counted):
    home_win_prob = float(pick['HOME_WIN_PROB'])
    # Any result but a final score (postponed, canceled, no result...) is void.
    void = result is not None and result['STATUS'] != 'final'
    final = result is not None and result['STATUS'] == 'final'
    entry = {
        'game_id': pick['GAME_ID'],
        'slate': _slate_of(pick['TIP_OFF_UTC']).isoformat(),
        'tip_off_utc': pick['TIP_OFF_UTC'],
        'published_utc': pick['PUBLISHED_UTC'],
        'season_type': pick['SEASON_TYPE'],
        'model_version': pick['MODEL_VERSION'],
        'home_team': pick['HOME_TEAM'],
        'away_team': pick['AWAY_TEAM'],
        'home_win_prob': home_win_prob,
        'picked_winner': pick['PICKED_WINNER'],
        'void': void,
        'void_reason': result['STATUS'] if void else None,
        'result': None,
        'contributions': _contributions(pick, models.get(pick['MODEL_VERSION'])),
        'scored': final and counted(pick),
        # Internal, dropped from the file.
        'published_slate': _slate_of(pick['PUBLISHED_UTC']).isoformat(),
    }
    if final:
        home_won = result['HOME_WON'] == '1'
        picked_home = pick['PICKED_WINNER'] == pick['HOME_TEAM']
        entry['result'] = {
            'home_points': int(result['HOME_POINTS']),
            'away_points': int(result['AWAY_POINTS']),
            'winner': pick['HOME_TEAM'] if home_won else pick['AWAY_TEAM'],
            'correct': picked_home == home_won,
        }
        entry['home_won'] = home_won
    return entry


def _public(entry):
    return {k: v for k, v in entry.items() if k not in ('published_slate', 'home_won')}


def _contributions(pick, model):
    if model is None:
        return None
    raw = {f: _number(pick[f]) for f in MODEL_FEATURES}
    row = [math.nan if v is None else v for v in raw.values()]
    return [{
        'feature': name,
        'feature_value': raw[name],
        'contribution': c,
        'toward': 'home' if c >= 0 else 'away',
        'team': pick['HOME_TEAM'] if c >= 0 else pick['AWAY_TEAM'],
    } for name, c in top_contributions(model, row)]


def _number(text):
    return float(text) if text not in ('', None) else None


# ---------------------------------------------------------------- one Model Version

def _version_record(version, entries, as_of):
    scored = sorted((e for e in entries if e['scored']),
                    key=lambda e: (e['tip_off_utc'], e['game_id']))
    n = len(scored)
    correct = sum(e['result']['correct'] for e in scored)
    home_wins = sum(e['home_won'] for e in scored)

    running, so_far, right, home_right = [], 0, 0, 0
    for slate in sorted({e['slate'] for e in scored}):
        day = [e for e in scored if e['slate'] == slate]
        so_far += len(day)
        right += sum(e['result']['correct'] for e in day)
        home_right += sum(e['home_won'] for e in day)
        running.append({'date': slate, 'scored_games': so_far,
                        'accuracy': right / so_far,
                        'home_baseline_accuracy': home_right / so_far})

    return {
        'model_version': version,
        'start_date': min(e['published_slate'] for e in entries),
        'as_of': as_of,
        'scored_games': n,
        'correct': correct,
        'accuracy': correct / n if n else None,
        'accuracy_ci95': _wilson(correct, n),
        'brier': _mean([(e['home_win_prob'] - e['home_won']) ** 2 for e in scored]),
        'home_baseline': {
            'accuracy': home_wins / n if n else None,
            'brier': _mean([(HOME_BASELINE_PROBABILITY - e['home_won']) ** 2 for e in scored]),
        },
        'by_confidence': [_confidence_record(label, scored) for label in CONFIDENCE_LABELS],
        'running_accuracy': running,
    }


def _confidence_record(label, scored):
    """How many of the scored entries have this confidence label, and how many were right."""
    correct = [e['result']['correct'] for e in scored
               if confidence_label(e['home_win_prob']) == label]
    return {'confidence': label, 'scored_games': len(correct), 'correct': sum(correct)}


def _mean(values):
    return sum(values) / len(values) if values else None


def _wilson(successes, n):
    """The Wilson score interval: it stays inside [0, 1] at small samples."""
    if not n:
        return None
    p, z = successes / n, Z_95
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [centre - half, centre + half]
