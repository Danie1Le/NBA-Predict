import { render, screen, within } from '@testing-library/react';
import App from './App';
import summary from './generated/liveRecord.json';

// The whole page on Dec 5, 2026, after the daily run scored the Dec 4 Slate
// and published nothing. The latest Slate is Dec 4, with results; each test
// says what the run found when it checked Dec 5 (summary.checked).
jest.mock(
  './generated/liveRecord.json',
  () => {
    const summary = require('./liveRecordFixture.json');
    return { ...summary, as_of: '2026-12-04', today: [...summary.recent].reverse() };
  },
  { virtual: true },
);
jest.mock('./generated/model.json', () => null, { virtual: true });
jest.mock('./generated/form.json', () => null, { virtual: true });

beforeEach(() => jest.useFakeTimers().setSystemTime(new Date('2026-12-05T18:00:00Z')));
afterEach(() => jest.useRealTimers());

const tonight = () => screen.getByRole('region', { name: 'Tonight' });

test('finished games show their final score, winner first, and whether the Pick was right', () => {
  render(<App />);

  const list = within(tonight()).getByRole('list', { name: 'Picks for Dec 4, 2026' });
  const [miami, boston, lakers] = within(list).getAllByRole('listitem');
  expect(miami).toHaveTextContent('CHI at MIAMIA 57%Final · MIA 104–99 right');
  expect(boston).toHaveTextContent('NYK at BOSBOS 62%Final · BOS 121–109 right');
  // DEN was picked and LAL won.
  expect(lakers).toHaveTextContent('DEN at LALDEN 62%Final · LAL 118–112 wrong');
});

const NOT_CHECKED = "Today's Picks aren't out yet, or there are no games today.";
const NO_GAMES = 'There are no games to pick on';

/** Renders the page at a time, with what the last daily run checked, and gives Tonight's text. */
const tonightAt = (time, checked) => {
  jest.setSystemTime(new Date(time));
  summary.checked = checked;
  const { unmount } = render(<App />);
  const text = tonight().textContent;
  // Whatever the line says, the latest Slate stays listed under it.
  expect(within(tonight()).getByRole('list', { name: 'Picks for Dec 4, 2026' })).toBeInTheDocument();
  unmount();
  return text;
};

test('on a checked day with no games, Tonight says so and promises no Picks', () => {
  const text = tonightAt('2026-12-05T12:00:00Z', { date: '2026-12-05', games: 0 });
  expect(text).toContain('There are no games to pick on Dec 5, 2026.');
  expect(text).not.toMatch(/aren't out|check back|has no Picks/);
});

test('on a checked day whose games got no Pick, Tonight says so and does not say one is coming', () => {
  const text = tonightAt('2026-12-06T03:30:00Z', { date: '2026-12-05', games: 1 });
  expect(text).toContain('The Dec 5, 2026 Slate has no Picks. Picks are only published before Tip-off.');
  expect(text).not.toMatch(/yet|check back|no games/);
});

test.each([
  ['checked only the day before', { date: '2026-12-04', games: 3 }],
  ['in the offseason or a new season', null],
  ['written before the daily run recorded its check', undefined],
])("with a summary %s, today's Picks aren't out yet", (_, checked) => {
  expect(tonightAt('2026-12-05T18:00:00Z', checked)).toContain(NOT_CHECKED);
});

// Midnight ET is 05:00 UTC in winter and 04:00 UTC in summer. Clocks go forward
// on Mar 14, 2027 and back on Nov 7, 2027, both at 2am ET.
test.each([
  ['2027-03-14', '2027-03-14T05:00:00Z', '2027-03-15T03:59:59Z'],
  ['2027-11-07', '2027-11-07T04:00:00Z', '2027-11-08T04:59:59Z'],
])('a check holds for its whole Eastern day when the clocks change (%s)', (date, first, last) => {
  const checked = { date, games: 0 };
  const second = 1000;
  expect(tonightAt(Date.parse(first) - second, checked)).toContain(NOT_CHECKED);
  expect(tonightAt(first, checked)).toContain(NO_GAMES);
  expect(tonightAt(last, checked)).toContain(NO_GAMES);
  expect(tonightAt(Date.parse(last) + second, checked)).toContain(NOT_CHECKED);
});
