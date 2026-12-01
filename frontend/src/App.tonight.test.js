import { render, screen, within } from '@testing-library/react';
import App from './App';

// The whole page on the morning of Dec 5, 2026, after the daily run published
// that Slate's three Picks. The test run's viewer is in US Central time
// (jestTimeZone.js), an hour behind ET.
jest.mock(
  './generated/liveRecord.json',
  () => ({ ...require('./liveRecordFixture.json'), as_of: '2026-12-05', today: require('./tonightFixture.json') }),
  { virtual: true },
);
jest.mock('./generated/model.json', () => null, { virtual: true });
jest.mock('./generated/form.json', () => null, { virtual: true });

beforeEach(() => jest.useFakeTimers().setSystemTime(new Date('2026-12-05T15:00:00Z')));
afterEach(() => jest.useRealTimers());

const tonight = () => screen.getByRole('region', { name: 'Tonight' });
const rows = () => within(within(tonight()).getByRole('list', { name: /^Picks for/ })).getAllByRole('listitem');

test("every game in the Slate is listed in Tip-off order with its local Tip-off, Pick and probability", () => {
  render(<App />);

  expect(within(tonight()).getByRole('list', { name: 'Picks for Dec 5, 2026' })).toBeInTheDocument();
  const [miami, boston, lakers] = rows();
  // 7:30 PM ET is 6:30 PM in Central time. DEN at LAL had LAL at 38.4% at
  // home, so the Pick, DEN, had 61.6%.
  expect(boston).toHaveTextContent('NYK at BOS');
  expect(boston).toHaveTextContent('6:30 PM CST');
  expect(boston).toHaveTextContent('BOS 62.3%');
  expect(lakers).toHaveTextContent('DEN at LAL');
  expect(lakers).toHaveTextContent('9:30 PM CST');
  expect(lakers).toHaveTextContent('DEN 61.6%');
  expect(miami).toHaveTextContent('CHI at MIA');
  expect(miami).toHaveTextContent('MIA 55.7%');
});

test('a Void Pick shows as postponed and not scored, with no right or wrong mark', () => {
  render(<App />);

  const [miami, boston] = rows();
  expect(miami).toHaveTextContent('Postponed · not scored');
  expect(miami).not.toHaveTextContent(/Final|right|wrong|PM/);
  expect(boston).not.toHaveTextContent(/Final|not scored/);
});
