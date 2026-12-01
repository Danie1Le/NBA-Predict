import { render, screen, within } from '@testing-library/react';
import { readFileSync } from 'fs';
import { join } from 'path';
import App from './App';

// The whole page on Dec 5, 2026, after the daily run scored the Dec 4 Slate
// and published nothing: no games today. The latest Slate is Dec 4, with results.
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
  expect(miami).toHaveTextContent('CHI at MIAMIA 57.1%Final · MIA 104–99 right');
  expect(boston).toHaveTextContent('NYK at BOSBOS 62.3%Final · BOS 121–109 right');
  // DEN was picked and LAL won.
  expect(lakers).toHaveTextContent('DEN at LALDEN 61.6%Final · LAL 118–112 wrong');
});

test('after the daily run published nothing, Tonight shows the latest Slate and says no Picks were published today', () => {
  render(<App />);

  expect(tonight()).toHaveTextContent('No Picks published today. Picks publish from 8am ET on game days.');
  expect(tonight()).not.toHaveTextContent('No games');
  expect(within(tonight()).getByRole('list', { name: 'Picks for Dec 4, 2026' })).toBeInTheDocument();
});

// A late run, the 15:30 UTC retry and the redeploy after it can each land
// after 13:00, so a missing Slate is called missing only from 16:00 UTC.
// Before then the line holds on a day with no games too.
test('the line says no Picks were published only from 16:00 UTC, after the retry run and its redeploy', () => {
  jest.setSystemTime(new Date('2026-12-05T15:59:59Z'));
  const { unmount } = render(<App />);
  expect(tonight()).toHaveTextContent('Picks publish from 8am ET on game days.');
  expect(tonight()).not.toHaveTextContent(/No games|published today/);
  unmount();

  jest.setSystemTime(new Date('2026-12-05T16:00:00Z'));
  render(<App />);
  expect(tonight()).toHaveTextContent('No Picks published today.');
});

test("the times Tonight relies on are the Daily Picks run's schedule", () => {
  const workflow = readFileSync(join(__dirname, '..', '..', '.github', 'workflows', 'daily-picks.yml'), 'utf8');
  expect(workflow).toMatch(/- cron: '0 13 \* \* \*'/);
  expect(workflow).toMatch(/- cron: '30 15 \* \* \*'/);
});
