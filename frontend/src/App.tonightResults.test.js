import { render, screen, within } from '@testing-library/react';
import App from './App';

// The whole page at 7am ET on Dec 5, 2026, before the daily run: the latest
// Slate is Dec 4, whose three games were scored that night's morning run.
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

beforeEach(() => jest.useFakeTimers().setSystemTime(new Date('2026-12-05T12:00:00Z')));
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
