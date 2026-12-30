# Halfcourt: NBA game outcome predictor

[![CI](https://github.com/Danie1Le/NBA-Predict/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/Danie1Le/NBA-Predict/actions/workflows/ci.yml?query=branch%3Amaster)

Live demo: https://danie1le.github.io/NBA-Predict/

Live Record: https://danie1le.github.io/NBA-Predict/#live-record (accuracy and Brier score of the daily 2026-27 Picks, next to the Home Baseline)

https://github.com/user-attachments/assets/7615c711-5fcc-4f56-ab8f-921efd2773db

The 20-second video shows the bot's commit of the Dec 1 Picks, the half-court for one game, Tonight's Picks, Why this pick, and the 2024-25 Backtest against the Home Baseline. If the player does not load, [open the video file](docs/media/brag.mp4).

[Watch the full film](https://danie1le.github.io/NBA-Predict/media/halfcourt.mp4) (84 s): the Dec 1 Picks on an hour grid, why one Pick was made, and the 2024-25 Backtest.

Halfcourt predicts NBA games from team-level form. The model is trained on the
2024-25 season, and during the season it publishes timestamped Picks before
Tip-off.

In a 2024-25 Backtest (walk-forward) it is right 66.6% of the time, against
54.1% for the Home Baseline. [Model performance](#model-performance) explains
what that means and how to reproduce it.

## Overview

The project trains a classification model on in-season NBA team data to predict
whether a team wins or loses a game. The dataset has stats such as field goal
percentage, assists, rebounds and the result for each team and game of the
season.

It doesn't try to predict future seasons, since rosters change. It models how a
team is playing over time and estimates a game's likely result from stats
available up to that point.

## Features

- An end-to-end ML pipeline: data cleaning, feature engineering, model training
  and evaluation.
- Time-aware validation. Every feature uses only games played before the one
  being predicted, and every train/test split is ordered by date. Tests enforce
  this, and CI runs them on every pull request and every push to `master`.
- Accuracy is quoted against the Home Baseline (always pick the home team),
  with calibration and a stated ceiling.
- Halfcourt, a static React site on GitHub Pages, opens with the Live Record and
  the latest Slate's results in one line each. It has four sections: Tonight
  (today's Picks), Record (the Live Record against the Home Baseline), Matchup
  (any two teams, predicted in your browser by the frozen model from the
  current form the daily run publishes, so there's no server to wake) and How
  it's tested (the 2024-25 Backtest and how to check a Pick).

## Dataset

- Source: `backend/Data/NBA_GAMES.csv`
- Stats per game include:
  - `FG_PCT`, `FG3_PCT`, `FT_PCT` (shooting efficiency)
  - `AST`, `REB`, `MIN` (team activity)
  - `WL`, `W`, `L`, `W_PCT`, `MATCHUP`, `GAME_DATE`, etc.

## Technologies

- Python 3.13
- pandas and NumPy for data handling
- scikit-learn and XGBoost for modeling
- React for the site, on GitHub Pages (FastAPI for local use)

## Project structure
```
NBA-Predict/
│
├── backend/
│ ├── Data/
│ │ ├── NBA_GAMES.csv
│ │ └── NBA_TEAMS.csv
│ ├── preprocessing.py        # raw box scores -> one pre-game row per matchup
│ ├── featureEngineering.py   # difference features + the shipped feature list
│ ├── trainModel.py           # model definitions and the date-ordered split
│ ├── frozen/logreg-2024-25.pkl  # the committed picking model (its hash is the Model Version)
│ ├── frozenModel.py          # loads, hashes and regenerates the picking model
│ ├── modelCache.py           # serves the frozen model, trains the others for switching
│ ├── dataLoader.py           # loads data, models and current team state
│ ├── predictionService.py    # builds a prediction from two teams' current form
│ ├── routes.py / main.py     # FastAPI app (local use only; the site doesn't call it)
│ ├── dailyRun.py             # the daily run: results, this season's form, Picks, Live Record
│ ├── espnFeed.py             # reads and checks ESPN's public JSON
│ ├── liveForm.py             # each team's form this season, shared by Picks and Predictions
│ ├── liveRecord.py           # the Live Record summary, from the Picks and results files
│ ├── browserFiles.py         # the model and form files the static site predicts from
│ ├── confidence.py           # High, Medium, Low: the bands accuracy is split by
│ ├── evaluate.py             # walk-forward validation, reproduces the numbers
│ ├── test_leakage.py         # guards against the model seeing the future
│ ├── test_frozen_model.py    # the committed model matches a fresh train and its hash
│ ├── picksGuard.py           # append-only guard and commit times for Picks
│ ├── test_picks_guard.py     # edits, deletes and reorders fail; late Picks don't count
│ ├── test_publish_picks.py   # the bot commits, skips empty runs, merges (never rebases)
│ └── test_*.py               # the rest of the suite (pytest collects every one)
│
├── frontend/                 # React app; src/matchup.js runs the frozen model in the browser
│ └── src/components/
│
├── live/                     # the daily run's committed files: Picks, results, team games, summary
├── .github/workflows/ci.yml  # tests, append-only Picks check + frontend build on every PR and push to master
├── .github/workflows/daily-picks.yml  # tried hourly, 11:07 to 03:07 UTC: daily run, guard, bot commit of live/
├── .github/workflows/pages.yml  # builds the static site and deploys it to GitHub Pages
├── .github/scripts/publish-picks.sh  # the job's run, check, commit and push step
├── docs/adr/                 # architecture decision records
├── docs/media/               # the launch video and its poster
├── GLOSSARY.md               # domain terms: Pick, Backtest, Live Record, Home Baseline...
├── README.md
├── docker-compose.yml
└── .gitignore
```

## Quick start

1. Install the dependencies:
   ```bash
   pip install -r backend/requirements.txt
   ```

2. Launch the site. It bundles whatever is in `live/` and needs no backend:
   ```bash
   cd frontend
   npm install
   npm start
   ```

3. Optionally, run the FastAPI backend locally. The site doesn't use it; it
   serves the other models for experiments:
   ```
   cd backend
   python main.py
   ```

4. Run the tests CI runs. pytest collects every `backend/test_*.py`, including
   `test_leakage.py`, and `CI=true` makes `npm test` run once instead of
   watching:
   ```bash
   cd backend
   python -m pytest
   cd ../frontend
   CI=true npm test
   ```

## Deployment

The site is a static build on GitHub Pages (`docs/adr/0005`) with no server
behind it. `.github/workflows/pages.yml` builds `frontend/` with the base path
`/NBA-Predict` and deploys it on every push to `master`, by hand, and after a
Daily Picks run if the live site is behind `master`. The build bundles these
files that the daily run commits to `live/`:

- `live_record.json`: the Live Record summary;
- `model.json`: the frozen Model Version's parameters (the Model Version, feature order, the
  imputer's medians, the scaler's mean and scale, coefficients, intercept);
- `form.json`: each team's current-season form, as the matchup row's inputs.

`backend/browserFiles.py` writes the last two from the same code the Python
predictor uses. The browser builds the matchup row and runs the logistic
regression itself (`frontend/src/matchup.js`), and a test checks it matches the
Python frozen model to 1e-9. The site makes no runtime requests to any server,
ESPN or the GitHub API, and has no analytics, secrets or keys. When one of these
files is missing, as it was before the first Daily Picks run, the build bundles
it as `null` and the page shows an empty state in its place.

## Model performance

These numbers are a 2024-25 Backtest: the 2024-25 season replayed in date order
by walk-forward validation. The season is split into six blocks, and every
Prediction comes from a model trained only on games played earlier. Every game
had already been played when the Backtest ran, so it is not a live result. It
shows how the method would have done had it been run through that season. A
single random train/test split would let the model learn from games played
after the ones it is scored on, which makes its numbers meaningless.

Reproduce with `cd backend && python evaluate.py`:

| 2024-25 Backtest | accuracy | AUC | log loss |
|---|---|---|---|
| **Shipped model** (logistic regression, 12 features) | **66.6%** | **0.721** | **0.613** |
| Random forest (same 12 features) | 63.3% | 0.698 | 0.629 |
| XGBoost (same 12 features) | 62.5% | 0.681 | 0.649 |
| Elo rating alone | 66.1% | 0.717 | 0.615 |
| Home Baseline (always pick the home team) | 54.1% | – | – |

Logistic regression makes the Picks because, with about 1,000 training games,
the tree models overfit. The site uses it alone for Picks and Predictions; there
the random forest and XGBoost appear only in this table.

Accuracy rises with the model's confidence. Where the two teams' chances differ
by more than 30 points (55% of games, which the site calls "clear favorites"),
it was right 74% of the time. Between 15 and 30 points ("favors") it was right
61% of the time, and at 15 points or less ("a close game") 53%. The predicted
probabilities are calibrated: games it calls at 65% are won about 65% of the
time.

The Record shows the Live Record's accuracy for the same three bands beside
these Backtest figures, each with its number of games. `backend/confidence.py`
holds the 30- and 15-point edges for both.

That is close to the ceiling for this kind of model. If the predicted
probabilities were exactly right, the best achievable accuracy would be 68.2%.
Betting markets, which price in injuries and lineups, land near 70%. A version
of this project reporting much more than that is leaking.

The features are all strictly pre-game, one row per matchup:
- Two Elo ratings: a fast one that reacts to margin of victory, and a slow one
  that tracks season-long strength
- Rolling form over the last 10 games: point margin, net rating, shooting
  efficiency (own and allowed), turnover rate, offensive rebound share
- Season-to-date win rate
- Rest days and back-to-back flags

## Frozen picking model (Model Version)

The shipped logistic regression is trained once on every 2024-25 game, with the
12 shipped features and settings, and committed as
`backend/frozen/logreg-2024-25.pkl`. It is the one model file the `*.pkl`
gitignore lets through (see `docs/adr/0002`). scikit-learn is pinned to an
exact version in `backend/requirements.txt` so the file loads the same way
everywhere. The local API loads this file at startup instead of training it.
The random forest and XGBoost are trained only for `evaluate.py` and the local
API.

Its Model Version is the SHA-256 of the file, which anyone can check:

```bash
sha256sum backend/frozen/logreg-2024-25.pkl
```

`cd backend && python test_frozen_model.py` checks that the committed model
gives the same probabilities as a fresh train and that its hash is the
reported Model Version.

To regenerate the file:

```bash
cd backend
python frozenModel.py
```

A regenerated file is a new Model Version with its own Live Record, so never
overwrite the file a Live Record is using.

## Verifying Picks

Every Pick is a row in `live/picks.csv`, committed to this repo's git history
before its game's Tip-off. Picks are only ever appended: no row is edited,
reordered or removed, and a game never gets a second Pick (see
`docs/adr/0002`). Each row also stores its `MODEL_VERSION`, which should match
the `sha256sum` of the committed model file above. A Pick counts toward the
Live Record only if the commit that added its row:

- was authored and committed by the scheduled job, `github-actions[bot]`
  (anyone can set a commit's dates by hand, so a person's commit never counts);
- is timestamped before Tip-off; and
- is timestamped at or after the Pick's own `PUBLISHED_UTC` (a commit dated
  before the Pick was made was backdated).

GitHub keeps its own push log for only 90 days, so the commit timestamp
decides, and the GitHub Actions run logs are backup evidence.

The daily run only publishes a Pick for a game at least 10 minutes from
Tip-off (`PUBLISH_MARGIN` in `backend/dailyRun.py`). That leaves the job time
to retry a rejected push and still land the commit before Tip-off.

Anyone can check this from a full clone. A shallow clone can't show when rows
were added, and the guard refuses one:

```bash
git clone https://github.com/Danie1Le/NBA-Predict.git && cd NBA-Predict

# Each Pick's commit, commit time (UTC) and whether it counts (and if not, why).
python backend/picksGuard.py times

# The same by hand: the commit that added each row...
git blame -s live/picks.csv
# ...and that commit's author, committer and committer time.
git show -s --format='%H %an <%ae> | %cn <%ce> | %cI' <commit>

# Every change ever made to the Picks file; each should only add lines.
git log -p --format='%H %cI' -- live/picks.csv

# The append-only check, between any earlier commit and now.
python backend/picksGuard.py check --base <commit>
```

`picksGuard.py` needs only Python's standard library and git. The CI workflow
runs the same check on every pull request (against the PR's base) and every
push to `master` (against the commit before it), and fails on any edited,
reordered or removed Pick. It then prints each Pick's commit time into the run
log, so the
[Actions run logs](https://github.com/Danie1Le/NBA-Predict/actions/workflows/ci.yml)
hold a second, independently timestamped copy of the evidence. To cross-check a
Pick there, open a run from after the Pick's commit and find its `GAME_ID` in
the "List each Pick's commit time" step.

## How Picks get published

`.github/workflows/daily-picks.yml` tries the daily run at minute 7 of every
hour from 11:07 to 03:07 UTC (about 6am to 10pm ET, or 7am to 11pm in summer).
GitHub can start a scheduled run hours late or skip it, so Picks have no fixed
publish time, and a game that tips off before a run gets to it has no Pick.
A later run that day only picks games that still have none, and a game missed
for good is counted in the Record ("N of M games had a Pick"). You can also start
it by hand from the Actions tab (Run workflow). Each run, in
`.github/scripts/publish-picks.sh`:

1. runs `cd backend && python dailyRun.py` against ESPN's free public feed (no
   API key) into `live/`: last night's results, this season's team games, today's
   Picks and the Live Record summary, which records the Eastern date it checked
   and how many games that Slate has, so the site can say when there are none,
   and how many games since Picks began had a Pick;
2. runs the append-only guard (`python backend/picksGuard.py check --base HEAD`)
   and fails without pushing if any existing Pick was changed. Pushes made with
   the workflow's own token don't trigger CI, so this is the check on the bot's
   commits;
3. commits `live/` as `github-actions[bot]`, only if something changed;
4. pushes. If `master` moved meanwhile, it merges (`git pull --no-rebase`),
   re-runs the guard against the new tip and pushes again, up to three tries.
   It never rebases, because a rebase would give the Pick commit a new
   committer time, and that time decides whether a Pick counts.

Only one run goes at a time, and a run in progress is never cancelled. The job
has `contents: write` and nothing else, and checks out the full history,
because the commit-time rule reads `git blame`. Its log ends with every Pick's
commit time, the same backup evidence CI prints.

### `master` ruleset

A repository ruleset protects `master` so the Picks history can't be
rewritten. The bot pushes straight to `master`, so the ruleset doesn't require
pull requests. Its settings (Settings → Rules → Rulesets):

| Setting | Value |
|---|---|
| Name | `protect-master` |
| Enforcement status | Active |
| Target branches | `master` (the default branch) |
| Bypass list | empty (nobody, not even admins, can bypass it) |
| Restrict deletions | on |
| Block force pushes | on |
| Require a pull request before merging | off, so `github-actions[bot]` can push |
| Every other rule | off |

To check it from the command line:

```bash
gh api repos/Danie1Le/NBA-Predict/rulesets
gh api repos/Danie1Le/NBA-Predict/rules/branches/master   # expect "deletion" and "non_fast_forward"
```
