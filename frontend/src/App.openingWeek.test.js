import { render, screen, within } from '@testing-library/react';
import fixture from './matchupParity.json';
import App from './App';
import { TEAMS } from './teams';

// Opening-week form (the parity fixture's 2026-10-21), where most inputs are
// missing and imputed, so some of the top five Contributions are tiny.
jest.mock('./generated/model.json', () => require('./matchupParity.json').model, { virtual: true });
jest.mock('./generated/form.json', () => require('./matchupParity.json').forms['2026-10-21'], { virtual: true });
jest.mock('./generated/liveRecord.json', () => null, { virtual: true });

const abbreviation = (id) => TEAMS.find((team) => team.id === Number(id)).abbreviation;

test('Why this pick leaves out Contributions too small to show, such as the equal-rest inputs', () => {
  // A case whose Python top five include back-to-back, held equal for every hypothetical matchup.
  const c = fixture.cases.find(
    (k) => k.form === '2026-10-21' && k.top_contributions.some((t) => t.feature === 'D_B2B'),
  );
  window.history.replaceState(null, '', `/?away=${abbreviation(c.away)}&home=${abbreviation(c.home)}`);
  render(<App />);

  const why = screen.getByRole('region', { name: 'Why this pick' });
  const shown = c.top_contributions.filter(({ contribution }) => Math.abs(contribution) >= 0.005);
  expect(shown.length).toBeLessThan(5);
  expect(within(why).getAllByRole('listitem')).toHaveLength(shown.length);
  expect(why).not.toHaveTextContent('Back-to-back');
  expect(why).not.toHaveTextContent('0.00 toward');
});
