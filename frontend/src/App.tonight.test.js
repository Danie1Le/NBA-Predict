import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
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
  // Today's Picks are out, so there's no line about them.
  expect(tonight()).not.toHaveTextContent(/Picks aren't out|no games|no Picks/);
  const [miami, boston, lakers] = rows();
  // 7:30 PM ET is 6:30 PM in Central time. DEN at LAL had LAL at 38.4% at
  // home, so the Pick, DEN, had 61.6%.
  expect(boston).toHaveTextContent('NYK at BOS');
  expect(boston).toHaveTextContent('6:30 PM CST');
  expect(boston).toHaveTextContent('BOS 62%');
  expect(lakers).toHaveTextContent('DEN at LAL');
  expect(lakers).toHaveTextContent('9:30 PM CST');
  expect(lakers).toHaveTextContent('DEN 62%');
  expect(miami).toHaveTextContent('CHI at MIA');
  expect(miami).toHaveTextContent('MIA 56%');
});

test('a Void Pick shows as postponed and not scored, with no right or wrong mark', () => {
  render(<App />);

  const [miami, boston] = rows();
  expect(miami).toHaveTextContent('Postponed · not scored');
  expect(miami).not.toHaveTextContent(/Final|right|wrong|PM/);
  expect(boston).not.toHaveTextContent(/Final|not scored/);
});

const user = () => userEvent.setup({ advanceTimers: jest.advanceTimersByTime });
const whyThisPick = () => within(tonight()).getByRole('region', { name: 'Why this pick' });

test("choosing a row shows that game's court and its Why this pick, from the Pick's stored Contributions", async () => {
  render(<App />);

  // The first game that isn't Void is shown until another is chosen.
  expect(within(tonight()).getByRole('button', { name: /^NYK at BOS/ })).toHaveAttribute('aria-pressed', 'true');

  await user().click(within(tonight()).getByRole('button', { name: /^DEN at LAL/ }));
  expect(within(tonight()).getByRole('button', { name: /^DEN at LAL/ })).toHaveAttribute('aria-pressed', 'true');
  expect(within(tonight()).getByRole('button', { name: /^NYK at BOS/ })).toHaveAttribute('aria-pressed', 'false');
  // LAL at 38.4% at home: the court reads 62% for DEN and 38% for LAL.
  expect(within(tonight()).getByText('62%')).toBeInTheDocument();
  expect(within(tonight()).getByText('38%')).toBeInTheDocument();
  expect(tonight()).toHaveTextContent('The model favors the Nuggets on the road, with a 62% chance to win.');
  // The fixture's five Contributions; the back-to-back one rounds to 0.00 and is left out.
  const items = within(whyThisPick()).getAllByRole('listitem');
  expect(items.map((item) => item.textContent)).toEqual([
    'Elo gap0.41 toward DEN',
    'Net rating, last 100.19 toward DEN',
    'Rest days0.09 toward LAL',
    'Win %, season0.06 toward DEN',
  ]);
  expect(whyThisPick()).toHaveTextContent('DEN at LAL, Dec 5, 2026: from the inputs the Pick stored before Tip-off.');
});

test('rows are reached with Tab and opened with Enter', async () => {
  render(<App />);
  const keys = user();
  const boston = within(tonight()).getByRole('button', { name: /^NYK at BOS/ });

  while (document.activeElement !== boston) await keys.tab();
  await keys.keyboard('{Enter}');
  expect(boston).toHaveAttribute('aria-pressed', 'true');
  expect(within(whyThisPick()).getAllByRole('listitem')[0]).toHaveTextContent('Elo gap0.30 toward BOS');
});

const NOT_CHECKED =
  "Today's Picks aren't out yet, or there are no games today. The daily run can start hours late, so check back.";

// The summary still says Dec 5 was the last Slate checked, so the page can't
// know whether Dec 6 has games, whatever the hour: no time of day changes the line.
test.each(['2026-12-06T12:00:00Z', '2026-12-06T18:00:00Z', '2026-12-07T04:59:59Z'])(
  "before the next day's run lands, Tonight says today's Picks aren't out yet and keeps the last Slate (%s)",
  (time) => {
    jest.setSystemTime(new Date(time));
    render(<App />);

    expect(tonight()).toHaveTextContent(NOT_CHECKED);
    expect(within(tonight()).getByRole('list', { name: 'Picks for Dec 5, 2026' })).toBeInTheDocument();
    const [miami, boston, lakers] = rows();
    expect(boston).toHaveTextContent('NYK at BOSBOS 62%Result after the next daily run');
    expect(lakers).toHaveTextContent('DEN at LALDEN 62%Result after the next daily run');
    expect(miami).toHaveTextContent('Postponed · not scored');
    expect(tonight()).not.toHaveTextContent(/PM|right|wrong/);
  },
);

// The day turns over at midnight ET, 05:00 UTC in winter, not at midnight UTC.
test("the Slate stays tonight's until midnight ET, then today's Picks aren't out yet", () => {
  jest.setSystemTime(new Date('2026-12-06T04:59:59Z')); // 11:59:59pm ET on Dec 5
  const { unmount } = render(<App />);
  expect(tonight()).not.toHaveTextContent(/Picks aren't out|no games/);
  expect(within(tonight()).getByRole('list', { name: 'Picks for Dec 5, 2026' })).toBeInTheDocument();
  unmount();

  jest.setSystemTime(new Date('2026-12-06T05:00:00Z')); // midnight ET on Dec 6
  render(<App />);
  expect(tonight()).toHaveTextContent(NOT_CHECKED);
  expect(within(tonight()).getByRole('list', { name: 'Picks for Dec 5, 2026' })).toBeInTheDocument();
});

test('Tonight renders with no network request', () => {
  global.fetch = jest.fn();
  const open = jest.spyOn(XMLHttpRequest.prototype, 'open');
  render(<App />);
  expect(rows()).toHaveLength(3);
  expect(global.fetch).not.toHaveBeenCalled();
  expect(open).not.toHaveBeenCalled();
  open.mockRestore();
  delete global.fetch;
});
