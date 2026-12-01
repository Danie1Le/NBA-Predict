import fixture from './matchupParity.json';
import { contributions, homeWinProbability, topContributions } from './matchup';

// matchupParity.json is written by `cd backend && python browserFiles.py`: the
// published model and form files built from test data, with the Python frozen
// model's probability and top Contributions for each matchup.
// backend/test_browser_files.py fails if the committed copy is stale.

const inputsOf = (form, home, away) => {
  const { teams } = fixture.forms[form];
  return [teams[home].inputs, teams[away].inputs];
};

// Opening-week form leaves most inputs missing, so those cases check imputation too.
test('the browser matches the Python frozen model to 1e-9 on every fixture matchup', () => {
  const opening = fixture.cases.filter((c) => c.form === '2026-10-21');
  expect(opening.length).toBeGreaterThan(0);
  expect(fixture.cases.length).toBeGreaterThan(opening.length);

  fixture.cases.forEach(({ form, home, away, home_win_prob: expected }) => {
    const got = homeWinProbability(fixture.model, ...inputsOf(form, home, away));
    expect(Math.abs(got - expected)).toBeLessThan(1e-9);
  });
});

test("the Contributions plus the intercept equal the logit of Python's probability to 1e-9", () => {
  const logit = (p) => Math.log(p / (1 - p));
  fixture.cases.forEach(({ form, home, away, home_win_prob: expected }) => {
    const all = contributions(fixture.model, ...inputsOf(form, home, away));
    expect(all.map((c) => c.feature)).toEqual(fixture.model.features);
    const sum = all.reduce((total, c) => total + c.contribution, fixture.model.intercept);
    expect(Math.abs(sum - logit(expected))).toBeLessThan(1e-9);
  });
});

test('the top five Contributions match those computed in Python, biggest first', () => {
  fixture.cases.forEach(({ form, home, away, top_contributions: expected }) => {
    const top = topContributions(contributions(fixture.model, ...inputsOf(form, home, away)));
    expect(top.map((c) => c.feature)).toEqual(expected.map((c) => c.feature));
    top.forEach((c, i) => expect(Math.abs(c.contribution - expected[i].contribution)).toBeLessThan(1e-9));
  });
});
