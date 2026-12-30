# The site is static on GitHub Pages, and the matchup model runs in the browser

Supersedes ADR-0003.

The site moves to GitHub Pages as a static build with no server behind it: no FastAPI host, no Vercel and no Render. It is free, needs no card and has nothing to wake up, so the link opens a working page at once. Besides the Picks and the Live Record, the daily run publishes two files to `live/`: the frozen Model Version's parameters (`model.json`: the Model Version, feature order, the imputer's medians, the scaler's mean and scale, coefficients, intercept) and each team's current-season form (`form.json`: the matchup row's inputs). The same Python code the predictor uses writes both, and the build bundles them. The browser builds the matchup row and runs the logistic regression itself, and a test checks it against the Python frozen model to 1e-9. A Pages workflow rebuilds the site on every push to `master`, by hand, and after a Daily Picks run if the live site is behind `master`. FastAPI stays in the repo for local use only.

## Consequences

- The logistic regression is the only model the site offers. XGBoost and the random forest can't run without a server, and they never make Picks.
- The site makes no runtime requests to any server, ESPN or the GitHub API. Everything it shows is as of its last deploy.
- Before the first Daily Picks run there is no `live/`, so the site shows empty states until the first deploy after that run.
