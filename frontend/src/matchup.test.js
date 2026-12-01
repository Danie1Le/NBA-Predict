import fixture from './matchupParity.json';
import { homeWinProbability } from './matchup';

// matchupParity.json is written by `cd backend && python browserFiles.py`: the
// published model and form files built from test data, with the Python frozen
// model's probability for each matchup. backend/test_browser_files.py fails if
// the committed copy is stale.

// Opening-week form leaves most inputs missing, so those cases check imputation too.
test('the browser matches the Python frozen model to 1e-9 on every fixture matchup', () => {
  const opening = fixture.cases.filter((c) => c.form === '2026-10-21');
  expect(opening.length).toBeGreaterThan(0);
  expect(fixture.cases.length).toBeGreaterThan(opening.length);

  fixture.cases.forEach(({ form, home, away, home_win_prob: expected }) => {
    const { teams } = fixture.forms[form];
    const got = homeWinProbability(fixture.model, teams[home].inputs, teams[away].inputs);
    expect(Math.abs(got - expected)).toBeLessThan(1e-9);
  });
});
