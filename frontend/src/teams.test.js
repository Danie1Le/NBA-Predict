import { findByAbbreviation } from './teams';

test('a team is found by its abbreviation in any case', () => {
  expect(findByAbbreviation('OKC').name).toBe('Oklahoma City Thunder');
  expect(findByAbbreviation('okc').name).toBe('Oklahoma City Thunder');
});

test('an unknown or missing abbreviation finds no team', () => {
  expect(findByAbbreviation('XYZ')).toBeUndefined();
  expect(findByAbbreviation(null)).toBeUndefined();
});
