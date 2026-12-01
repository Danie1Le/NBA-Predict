# 🏀 NBA Game Outcome Predictor

[![CI](https://github.com/Danie1Le/NBA-Predict/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/Danie1Le/NBA-Predict/actions/workflows/ci.yml?query=branch%3Amaster)

**Live demo:** https://nba-predict.vercel.app

A machine learning project that predicts the outcome of NBA games based on team-level performance statistics during the 2024–2025 season.

**Headline number:** 66.6% accuracy in a **2024-25 Backtest** (walk-forward), against 54.1% for the Home
Baseline. See [Model Performance](#-model-performance) for what that means and how to reproduce it.

---

## 📌 Overview

This project uses in-season NBA team data to train a classification model that predicts whether a team will win or lose a game. The dataset contains stats such as field goal percentage, assists, rebounds, and game results for each team and game throughout the season.

The goal is **not** to predict future seasons (since rosters change), but to model how a team is performing over time and estimate the likely result of a game using stats **available up to that point**.

---

## 🧠 Key Features

- **End-to-end ML pipeline**: Data cleaning, feature engineering, model training and evaluation.
- **Time-aware validation**: Every feature uses only games played before the one being predicted, and every
  train/test split is ordered by date. Enforced by tests that CI runs on every pull request and every push
  to `master`, not by convention.
- **Honest reporting**: Accuracy is quoted against the Home Baseline (always pick the home team), with
  calibration and a stated ceiling.
- **Interactive demo**: React front end over a FastAPI backend to predict outcomes between two teams.

---

## 📊 Dataset

- Source: `Data/NBA_GAMES.csv`  
- Stats per game include:
  - `FG_PCT`, `FG3_PCT`, `FT_PCT` (shooting efficiency)
  - `AST`, `REB`, `MIN` (team activity)
  - `WL`, `W`, `L`, `W_PCT`, `MATCHUP`, `GAME_DATE`, etc.

---

## ⚙️ Technologies Used

- **Python 3.11**
- **Pandas**, **NumPy** for data manipulation
- **Scikit-learn**, **XGBoost** for modeling
- **React** + **FastAPI** for the web interface

---

## 📁 Project Structure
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
│ ├── routes.py / main.py     # FastAPI app
│ ├── evaluate.py             # walk-forward validation, reproduces the numbers
│ ├── test_leakage.py         # guards against the model seeing the future
│ ├── test_frozen_model.py    # the committed model matches a fresh train and its hash
│ ├── picksGuard.py           # append-only guard and commit times for Picks
│ └── test_picks_guard.py     # edits, deletes and reorders fail; late Picks don't count
│
├── frontend/                 # React app
│ └── src/components/
│
├── .github/workflows/ci.yml  # tests, append-only Picks check + frontend build on every PR and push to master
├── docs/adr/                 # architecture decision records
├── GLOSSARY.md               # domain terms: Pick, Backtest, Live Record, Home Baseline...
├── README.md
├── docker-compose.yml
└── .gitignore
```

---

## 🚀 Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r backend/requirements.txt
   ```

2. **Run the backend:**
   ```
   cd backend
   python main.py
   ```

3. **Launch the frontend:**
   ```bash
   cd frontend
   npm install
   npm start
   ```

4. **Run the tests** (the same ones CI runs):
   ```bash
   cd backend
   python test_leakage.py
   ```

---

## 📈 Model Performance

These numbers are a **2024-25 Backtest**: the 2024-25 season replayed in date
order by walk-forward validation. The season is split into six blocks, and every
Prediction comes from a model trained only on games played earlier. It is not
a live result: every game had already been played when the Backtest ran, so it
shows how the method would have done had it been run through that season. A single random train/test split would let the model learn from
games that happen after the ones it is scored on, so the numbers it produces
are not meaningful.

Reproduce with `cd backend && python evaluate.py`:

| 2024-25 Backtest | accuracy | AUC | log loss |
|---|---|---|---|
| Home Baseline (always pick the home team) | 54.1% | – | – |
| Elo rating alone | 66.1% | 0.717 | 0.615 |
| **Shipped model** (logistic regression, 12 features) | **66.6%** | **0.721** | **0.613** |

Accuracy by the confidence label the app shows: 74% on high-confidence calls
(55% of games), 61% on medium, 53% on low. Predicted probabilities are
calibrated — games it calls at 65% are won about 65% of the time.

For context, that is close to the ceiling for this kind of model. If the
predicted probabilities were exactly right, the best achievable accuracy would
be 68.2%. Betting markets, which price in injuries and lineups, land near 70%.
Any version of this project reporting much more than that is leaking.

**Models**: Logistic Regression (shipped), Random Forest, XGBoost. The linear
model wins here — with ~1,000 training games the tree ensembles overfit.

**Features** — all strictly pre-game, one row per matchup:
- Two Elo ratings: a fast one that reacts to margin of victory, a slow one that
  tracks season-long strength
- Rolling form over 5 and 10 games: point margin, net rating, shooting
  efficiency (own and allowed), turnover rate, offensive rebound share
- Season-to-date record, split by home and away
- Rest days and back-to-back flags

---

## 🧊 Frozen picking model (Model Version)

The shipped logistic regression is trained once on every 2024-25 game, with the
12 shipped features and settings, and committed as
`backend/frozen/logreg-2024-25.pkl`. It is the one model file the `*.pkl`
gitignore lets through (see `docs/adr/0002`). scikit-learn is pinned to an
exact version in `backend/requirements.txt` so the file loads the same way
everywhere. The API loads this file at startup instead of training it; the
random forest and XGBoost are still trained on first use and stay selectable.

Its **Model Version** is the SHA-256 of the file, which anyone can check:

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

Regenerating it is not a refresh. Any new file is a new Model Version with
its own Live Record, so never overwrite the file a live record is using.

---

## 🔎 Verifying Picks

Every **Pick** is a row in `live/picks.csv`, committed to this repo's git
history before its game's **Tip-off**. Picks are only ever appended: no row is
edited, reordered or removed, and a game never gets a second Pick (see
`docs/adr/0002`). A Pick counts toward the **Live Record** only if the commit
that added its row is timestamped before Tip-off. GitHub keeps its own push
log for just 90 days, so the commit timestamp decides, and the GitHub Actions
run logs are backup evidence.

Anyone can check this from a full clone (a shallow clone can't show when rows
were added, and the guard refuses one):

```bash
git clone https://github.com/Danie1Le/NBA-Predict.git && cd NBA-Predict

# Each Pick's commit, commit time (UTC) and whether it beat Tip-off.
python backend/picksGuard.py times

# The same by hand: the commit that added each row...
git blame -s live/picks.csv
# ...and that commit's committer time.
git show -s --format='%H %cI' <commit>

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
