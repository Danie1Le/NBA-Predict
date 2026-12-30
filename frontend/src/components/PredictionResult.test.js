import { render } from '@testing-library/react';
import { findByAbbreviation, matchupColors } from '../teams';
import PredictionResult, { Court } from './PredictionResult';

const colors = { home: '#552583', away: '#0e2240', dark: { home: '#552583', away: '#0e2240' } };
const split = (homeWinProbability) =>
  render(<Court colors={colors} homeWinProbability={homeWinProbability} />).container.firstChild.style.getPropertyValue('--split');

test("the court splits at the home team's chance, and evenly before there is one", () => {
  expect(split(0.384)).toBe('61.60%');
  expect(split(null)).toBe('50%');
  expect(split(undefined)).toBe('50%');
});

// The same edges as backend/test_daily_run.py's, so the Record's bands hold the
// games this sentence calls clear favorites, favors and a close game (#65).
test.each([
  [0.651, 'clear favorites'], [0.349, 'clear favorites'],
  [0.649, 'The model favors'], [0.351, 'The model favors'], [0.576, 'The model favors'], [0.424, 'The model favors'],
  [0.574, 'a close game'], [0.426, 'a close game'],
  [0.65, 'clear favorites'], [0.35, 'clear favorites'], [0.575, 'a close game'], [0.425, 'a close game'],
])('a home chance of %s reads as "%s"', (homeWinProbability, words) => {
  const [awayTeam, homeTeam] = ['CHI', 'MIA'].map(findByAbbreviation);
  const { container } = render(
    <PredictionResult
      awayTeam={awayTeam}
      homeTeam={homeTeam}
      colors={matchupColors(awayTeam, homeTeam)}
      homeWinProbability={homeWinProbability}
    />,
  );
  expect(container).toHaveTextContent(words);
});

test('on the dark card the Bulls court is not drawn in near-black', () => {
  const bulls = matchupColors(findByAbbreviation('CHI'), findByAbbreviation('MIA'));
  const away = render(<Court colors={bulls} homeWinProbability={0.5} />).container.querySelector('.court-away');
  expect(away.style.getPropertyValue('--fill')).toBe('#000000');
  expect(away.style.getPropertyValue('--fill-dark')).not.toBe('#000000');
});

test('the court lines take their colour from the fill shown, light or dark', () => {
  // Denver's navy needs white lines on the light page; its yellow dark fill needs black ones.
  const nuggets = matchupColors(findByAbbreviation('NYK'), findByAbbreviation('DEN'));
  const home = render(<Court colors={nuggets} homeWinProbability={0.5} />).container.querySelector('.court-layer');
  expect(home.style.getPropertyValue('--fill')).toBe('#0E2240');
  expect(home.style.getPropertyValue('--line')).toBe('#FFFFFF');
  expect(home.style.getPropertyValue('--fill-dark')).toBe('#FEC524');
  expect(home.style.getPropertyValue('--line-dark')).toBe('#000000');
});
