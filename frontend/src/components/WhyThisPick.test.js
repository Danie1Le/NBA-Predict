import { render, screen } from '@testing-library/react';
import { matchupColors, TEAMS } from '../teams';
import WhyThisPick from './WhyThisPick';

const [away, home] = TEAMS;
const panel = (caption) => (
  <WhyThisPick contributions={null} awayTeam={away} homeTeam={home} colors={matchupColors(away, home)} caption={caption} />
);

test('two panels on one page are each labelled by their own heading', () => {
  render(<>{panel('First')}{panel('Second')}</>);

  const panels = screen.getAllByRole('region', { name: 'Why this pick' });
  expect(panels).toHaveLength(2);
  const headings = panels.map((p) => document.getElementById(p.getAttribute('aria-labelledby')));
  expect(headings[0]).not.toBe(headings[1]);
  expect(panels[0]).toContainElement(headings[0]);
  expect(panels[1]).toContainElement(headings[1]);
});
