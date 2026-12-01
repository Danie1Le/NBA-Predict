import { render, screen, within } from '@testing-library/react';
import App from './App';

// The whole page after a season's last Slate: Game 7 of the Finals on Jun 18,
// 2027, the only game that day, scored and right.
jest.mock(
  './generated/liveRecord.json',
  () => {
    const [, finals] = require('./tonightFixture.json');
    return {
      ...require('./liveRecordFixture.json'),
      as_of: '2027-06-18',
      today: [{
        ...finals,
        slate: '2027-06-18',
        tip_off_utc: '2027-06-19T00:30:00Z',
        published_utc: '2027-06-18T13:04:02Z',
        season_type: 'playoffs',
        result: { home_points: 119, away_points: 112, winner: 'BOS', correct: true },
        scored: true,
      }],
    };
  },
  { virtual: true },
);
jest.mock('./generated/model.json', () => null, { virtual: true });
jest.mock('./generated/form.json', () => null, { virtual: true });

afterEach(() => jest.useRealTimers());

const tonight = () => screen.getByRole('region', { name: 'Tonight' });

test('in the offseason, Tonight shows the final Slate and says the Live Record is final', () => {
  jest.useFakeTimers().setSystemTime(new Date('2027-07-15T12:00:00Z'));
  render(<App />);

  expect(tonight()).toHaveTextContent(
    'The season is over, so the Live Record above is final. Picks pause for the offseason.',
  );
  // The pipeline is pinned to one season (#45), so nothing promises a restart.
  expect(tonight()).not.toHaveTextContent(/publish|next season|again/);
  const [game] = within(within(tonight()).getByRole('list', { name: 'Picks for Jun 18, 2027' })).getAllByRole('listitem');
  expect(game).toHaveTextContent('NYK at BOSBOS 62.3%Final · BOS 119–112 right');
});

test('a playoff Slate becomes the season\'s last after two weeks with no other', () => {
  jest.useFakeTimers().setSystemTime(new Date('2027-07-02T18:00:00Z'));
  const { unmount } = render(<App />);
  expect(tonight()).toHaveTextContent('No Picks published today.');
  unmount();

  jest.setSystemTime(new Date('2027-07-03T18:00:00Z'));
  render(<App />);
  expect(tonight()).toHaveTextContent('The season is over');
});

test('between playoff games in summer time, the 13:00 UTC run is 9am ET', () => {
  jest.useFakeTimers().setSystemTime(new Date('2027-06-20T12:00:00Z'));
  render(<App />);

  expect(tonight()).toHaveTextContent('Picks publish from 9am ET on game days.');
  expect(tonight()).not.toHaveTextContent('season is over');
});
