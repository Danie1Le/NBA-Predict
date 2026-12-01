import { clashes, contrast, findByAbbreviation, legibleOnDark, matchupColors, TEAMS } from './teams';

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

const allPairs = () => TEAMS.flatMap((away) => TEAMS.filter((home) => home !== away).map((home) => [away, home]));
const name = ([away, home]) => `${away.abbreviation}@${home.abbreviation}`;

test('the light fills are exactly what they were before the dark ones', () => {
  // A hash of every ordered pair's away and home fill, taken at bd265fb.
  const text = allPairs()
    .map((pair) => {
      const { away, home } = matchupColors(...pair);
      return `${name(pair)}:${away}/${home}`;
    })
    .join();
  expect([...text].reduce((hash, ch) => (Math.imul(hash, 31) + ch.charCodeAt(0)) | 0, 7)).toBe(1445523930);
});

test('the dark fills clash in no matchup but these', () => {
  // Greys, mid blues and greens are the only colours with 3:1 on the dark card
  // for these teams, and every pairing of them sits inside the clash distance.
  const stuck = allPairs().filter((pair) => {
    const { dark } = matchupColors(...pair);
    return clashes(dark.away, dark.home);
  });
  expect(stuck.map(name)).toEqual([
    'MIL@BKN', 'MIL@SAC', 'BKN@MIL', 'BKN@SAC', 'BKN@CHA', 'SAC@MIL', 'SAC@BKN', 'CHA@BKN',
  ]);
});

test('every dark fill has 3:1 on the dark card', () => {
  allPairs().forEach((pair) => {
    const { dark } = matchupColors(...pair);
    [dark.away, dark.home].forEach((fill) => expect(contrast(fill, '#111111')).toBeGreaterThanOrEqual(3));
  });
});
