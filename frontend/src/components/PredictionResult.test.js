import { render } from '@testing-library/react';
import { Court } from './PredictionResult';

const colors = { home: '#552583', away: '#0e2240' };
const split = (homeWinProbability) =>
  render(<Court colors={colors} homeWinProbability={homeWinProbability} />).container.firstChild.style.getPropertyValue('--split');

test("the court splits at the home team's chance, and evenly before there is one", () => {
  expect(split(0.384)).toBe('61.60%');
  expect(split(null)).toBe('50%');
  expect(split(undefined)).toBe('50%');
});
