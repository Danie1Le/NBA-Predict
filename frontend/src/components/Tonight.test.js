import { render, screen, within } from '@testing-library/react';
import summary from '../liveRecordFixture.json';
import tonightPicks from '../tonightFixture.json';
import Tonight from './Tonight';

// Dec 4's three finished games, with MIA's Pick one the commit-time rule left out.
const slate = (picks) => ({ ...summary, as_of: '2026-12-04', today: picks });
const [postponed, open] = tonightPicks; // CHI at MIA (Void) and NYK at BOS
const finals = [...summary.recent].reverse();

test('a final Pick the Live Record does not count shows its score, says so, and gets no mark', () => {
  render(<Tonight summary={slate(finals.map((p) => (p.home_team === 'MIA' ? { ...p, scored: false } : p)))} />);

  const [miami, boston] = within(screen.getByRole('list', { name: 'Picks for Dec 4, 2026' })).getAllByRole('listitem');
  expect(miami).toHaveTextContent(/Final · MIA 104–99 · not counted$/);
  expect(miami).not.toHaveTextContent(/right|wrong/);
  expect(miami.querySelector('svg')).toBeNull(); // no check or cross icon
  expect(boston).toHaveTextContent('Final · BOS 121–109 right');
  expect(boston.querySelector('svg')).not.toBeNull();
});

// Data published before `scored` existed (#49): unknown, not "not counted".
test('a final Pick with no scored flag waits for the next daily run, with no mark', () => {
  const { scored, ...unknown } = finals.find((p) => p.home_team === 'MIA');
  render(<Tonight summary={slate([unknown])} />);

  const [miami] = within(screen.getByRole('list', { name: 'Picks for Dec 4, 2026' })).getAllByRole('listitem');
  expect(miami).toHaveTextContent(/Result after the next daily run$/);
  expect(miami).not.toHaveTextContent(/not counted|right|wrong/);
  expect(miami.querySelector('svg')).toBeNull();
});

test('the first game that is not Void is chosen by default, and the first Pick if every one is Void', () => {
  const { unmount } = render(<Tonight summary={slate([postponed, open])} />);
  expect(screen.getByRole('button', { name: /^NYK at BOS/ })).toHaveAttribute('aria-pressed', 'true');
  expect(screen.getByRole('button', { name: /^CHI at MIA/ })).toHaveAttribute('aria-pressed', 'false');
  unmount();

  render(<Tonight summary={slate([postponed, { ...open, void: true }])} />);
  expect(screen.getByRole('button', { name: /^CHI at MIA/ })).toHaveAttribute('aria-pressed', 'true');
});

test('a row button holds only phrasing content, so no div sits inside it', () => {
  render(<Tonight summary={slate([postponed, open])} />);

  screen.getAllByRole('button').forEach((button) => expect(button.querySelector('div')).toBeNull());
});
