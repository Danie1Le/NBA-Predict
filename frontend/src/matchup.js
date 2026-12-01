// A Prediction made in the browser (docs/adr/0005): the matchup row built from
// two teams' published form, then the frozen logistic regression worked from
// its published parameters (both written by backend/browserFiles.py).
//
// The row mirrors featureEngineering.matchup_features, with rest left equal.
// matchup.test.js checks it against the Python frozen model to 1e-9.

// Elo's win probability for the home team, as in featureEngineering.elo_expectation.
const eloExpectation = (home, away, homeAdvantage) => 1 / (1 + 10 ** ((away - home - homeAdvantage) / 400));

// The Elo features: the rating each reads and its home advantage (preprocessing.ELO_FAST / ELO_SLOW).
const ELO_FEATURES = {
  ELO_EXP_HOME: ['ELO_PRE', 40],
  ELO_EXP_SLOW: ['ELO_SLOW_PRE', 100],
};

// Rest can't be known for a matchup with no date, so it's left equal (zero difference).
const UNKNOWN_BEFORE_SCHEDULING = ['D_REST', 'D_B2B'];

// One model input; null when a team has no value yet, which the model imputes.
const feature = (name, home, away) => {
  if (ELO_FEATURES[name]) {
    const [rating, homeAdvantage] = ELO_FEATURES[name];
    return eloExpectation(home[rating], away[rating], homeAdvantage);
  }
  if (UNKNOWN_BEFORE_SCHEDULING.includes(name)) return 0;
  const column = name.slice('D_'.length);
  return home[column] == null || away[column] == null ? null : home[column] - away[column];
};

/**
 * Each model input's Contribution, in model.features order: the coefficient
 * times the input as the published imputer and scaler standardize it, in logit
 * units (+ toward home, - toward away). With the intercept they add up to the
 * logit of the home team's chance.
 */
export const contributions = (model, home, away) =>
  model.features.map((name, i) => {
    const value = feature(name, home, away) ?? model.medians[i];
    return { feature: name, contribution: (model.coefficients[i] * (value - model.means[i])) / model.scales[i] };
  });

/** The home team's chance to win, from the published model and each team's form inputs. */
export const homeWinProbability = (model, home, away) => {
  const logit = contributions(model, home, away).reduce((sum, c) => sum + c.contribution, model.intercept);
  return 1 / (1 + Math.exp(-logit));
};

// How many Contributions Why this pick lists, as backend/frozenModel.TOP_CONTRIBUTIONS.
const TOP_CONTRIBUTIONS = 5;

/** The largest Contributions by size, biggest first, chosen and ordered as backend/frozenModel.top_contributions does. */
export const topContributions = (items) =>
  [...items]
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution) || (a.feature < b.feature ? -1 : 1))
    .slice(0, TOP_CONTRIBUTIONS);
