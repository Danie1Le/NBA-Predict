import { findByAbbreviation, legibleOnDark, matchupColors } from './teams';

test('a team is found by its abbreviation in any case', () => {
  expect(findByAbbreviation('OKC').name).toBe('Oklahoma City Thunder');
  expect(findByAbbreviation('okc').name).toBe('Oklahoma City Thunder');
});

test('an unknown or missing abbreviation finds no team', () => {
  expect(findByAbbreviation('XYZ')).toBeUndefined();
  expect(findByAbbreviation(null)).toBeUndefined();
});

const colorsOf = (abbreviation) => findByAbbreviation(abbreviation).colors;

test('a near-black or navy primary gives way to a legible alternate on the dark card', () => {
  expect(legibleOnDark(colorsOf('BKN'))[0]).toBe('#777D84');
  expect(legibleOnDark(colorsOf('DEN'))[0]).toBe('#FEC524');
});

test('a bright team keeps its colours on the dark card', () => {
  expect(legibleOnDark(colorsOf('OKC'))[0]).toBe('#007AC1');
  expect(legibleOnDark(colorsOf('CHI'))[0]).toBe('#CE1141');
});

test('a team with no legible colour gets a lightened primary', () => {
  const [fill] = legibleOnDark(['#000000', '#0C2340']);
  expect(fill).toMatch(/^#[0-9a-f]{6}$/);
  expect(fill).not.toBe('#000000');
  expect(legibleOnDark([fill])).toEqual([fill]);
});

test('the dark fills keep the clash handling: two teams never share a fill', () => {
  const { dark } = matchupColors(findByAbbreviation('CHI'), findByAbbreviation('HOU'));
  expect(dark.away).not.toBe(dark.home);
  expect(dark.away).not.toBe('#000000');
  expect(legibleOnDark(['#000000'])[0]).toBe(dark.away);
});
