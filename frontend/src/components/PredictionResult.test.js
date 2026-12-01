import { render } from '@testing-library/react';
import { findByAbbreviation, matchupColors } from '../teams';
import { Court } from './PredictionResult';

const colors = { home: '#552583', away: '#0e2240', dark: { home: '#552583', away: '#0e2240' } };
const split = (homeWinProbability) =>
  render(<Court colors={colors} homeWinProbability={homeWinProbability} />).container.firstChild.style.getPropertyValue('--split');

test("the court splits at the home team's chance, and evenly before there is one", () => {
  expect(split(0.384)).toBe('61.60%');
  expect(split(null)).toBe('50%');
  expect(split(undefined)).toBe('50%');
});

test('on the dark card the Bulls court is not drawn in near-black', () => {
  const bulls = matchupColors(findByAbbreviation('CHI'), findByAbbreviation('MIA'));
  const away = render(<Court colors={bulls} homeWinProbability={0.5} />).container.querySelector('.court-away');
  expect(away.style.getPropertyValue('--fill')).toBe('#000000');
  expect(away.style.getPropertyValue('--fill-dark')).not.toBe('#000000');
});
