import { render, screen, within } from '@testing-library/react';
import App from './App';
import summary from './generated/liveRecord.json';

// The whole page after a season's last Slate: Game 7 of the Finals on Jun 18,
// 2027, the only game that day, scored and right.
jest.mock(
  './generated/liveRecord.json',
  () => {
    const [, finals] = require('./tonightFixture.json');
    return {
      ...require('./liveRecordFixture.json'),
      as_of: '2027-06-18',
      checked: null,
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
  // Nothing promises a restart.
  expect(tonight()).not.toHaveTextContent(/aren't out|check back|next season|again/);
  const [game] = within(within(tonight()).getByRole('list', { name: 'Picks for Jun 18, 2027' })).getAllByRole('listitem');
  expect(game).toHaveTextContent('NYK at BOSBOS 62%Final · BOS 119–112 right');
});

test('a playoff Slate becomes the season\'s last after two weeks with no other', () => {
  jest.useFakeTimers().setSystemTime(new Date('2027-07-02T18:00:00Z'));
  const { unmount } = render(<App />);
  expect(tonight()).toHaveTextContent("Today's Picks aren't out yet, or there are no games today.");
  unmount();

  jest.setSystemTime(new Date('2027-07-03T18:00:00Z'));
  render(<App />);
  expect(tonight()).toHaveTextContent('The season is over');
});

test('between playoff games, a checked day with no games says so, not that the season is over', () => {
  jest.useFakeTimers().setSystemTime(new Date('2027-06-20T12:00:00Z'));
  summary.checked = { date: '2027-06-20', games: 0 };
  render(<App />);

  expect(tonight()).toHaveTextContent('There are no games to pick on Jun 20, 2027.');
  expect(tonight()).not.toHaveTextContent('season is over');
});

test("a new season's checked Slate with no Picks is not called the offseason", () => {
  jest.useFakeTimers().setSystemTime(new Date('2027-10-27T03:30:00Z'));
  summary.checked = { date: '2027-10-26', games: 2 };
  render(<App />);

  expect(tonight()).toHaveTextContent('The Oct 26, 2027 Slate has no Picks.');
  expect(tonight()).not.toHaveTextContent('season is over');
});

// The latest Slate stays last June's until the new season's first Pick.
test.each([
  ['opening day, before the run', '2027-10-26T14:00:00Z', null],
  ['the morning after an opening night with no Pick', '2027-10-27T14:00:00Z', { date: '2027-10-26', games: 2 }],
  ['the first day of the new season, 1 October ET', '2027-10-01T04:00:00Z', null],
])("on %s, today's Picks aren't out yet", (_, time, checked) => {
  jest.useFakeTimers().setSystemTime(new Date(time));
  summary.checked = checked;
  render(<App />);

  expect(tonight()).toHaveTextContent("Today's Picks aren't out yet, or there are no games today.");
  expect(tonight()).not.toHaveTextContent('season is over');
});

test('the offseason lasts through 30 September ET', () => {
  jest.useFakeTimers().setSystemTime(new Date('2027-10-01T03:59:59Z'));
  summary.checked = null;
  render(<App />);

  expect(tonight()).toHaveTextContent('The season is over');
});
