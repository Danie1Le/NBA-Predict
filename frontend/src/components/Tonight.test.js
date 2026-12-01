import { render, screen, within } from '@testing-library/react';
import summary from '../liveRecordFixture.json';
import Tonight from './Tonight';

// Dec 4's three finished games, with MIA's Pick one the commit-time rule left out.
const slate = (picks) => ({ ...summary, as_of: '2026-12-04', today: picks });
const finals = [...summary.recent].reverse();

test('a final Pick the Live Record does not count shows its score, says so, and gets no mark', () => {
  render(<Tonight summary={slate(finals.map((p) => (p.home_team === 'MIA' ? { ...p, scored: false } : p)))} />);

  const [miami, boston] = within(screen.getByRole('list', { name: 'Picks for Dec 4, 2026' })).getAllByRole('listitem');
  expect(miami).toHaveTextContent('Final · MIA 104–99 · not counted (published after Tip-off)');
  expect(miami).not.toHaveTextContent(/right|wrong/);
  expect(miami.querySelector('svg')).toBeNull(); // no check or cross icon
  expect(boston).toHaveTextContent('Final · BOS 121–109 right');
  expect(boston.querySelector('svg')).not.toBeNull();
});
