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

// Python's top_contributions breaks ties the same way (test_frozen_model.py checks its tie rule).
describe('topContributions', () => {
  const item = (feature, contribution) => ({ feature, contribution });

  test('an exact tie in size resolves by feature name, whatever the sign or input order', () => {
    const items = [item('d', 1), item('b', -1), item('a', 1), item('c', -1), item('f', 1), item('e', -1), item('z', 2)];
    expect(topContributions(items).map((c) => c.feature)).toEqual(['z', 'a', 'b', 'c', 'd']);
  });

  test('fewer than five Contributions returns what exists', () => {
    expect(topContributions([item('a', 0.5), item('b', -2)]).map((c) => c.feature)).toEqual(['b', 'a']);
    expect(topContributions([])).toEqual([]);
  });

  test('the input is left as it was', () => {
    const items = [item('b', 1), item('a', 3)];
    const copy = JSON.parse(JSON.stringify(items));
    topContributions(items);
    expect(items).toEqual(copy);
  });
});
