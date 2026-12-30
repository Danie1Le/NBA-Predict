import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import summary from './generated/liveRecord.json';

// The whole page on a hand-made Live Record summary: 15 of 23 Scored Games
// right (65.2%) against the Home Baseline's 12 of 23 (52.2%).
jest.mock('./generated/liveRecord.json', () => require('./liveRecordFixture.json'), { virtual: true });
jest.mock('./generated/model.json', () => null, { virtual: true });
jest.mock('./generated/form.json', () => null, { virtual: true });

test('the Live Record headline sits under the page title, before the first section', () => {
  render(<App />);

  const headline = screen.getByText((_, el) => el.tagName === 'P' && el.textContent.startsWith('Live Record:'));
  expect(headline).toHaveTextContent('Live Record: 65% on 23 Scored Games vs 52% for the Home Baseline');
  // It follows the title and comes before Tonight, so it's on the first screen.
  const title = screen.getByRole('heading', { level: 1 });
  const tonight = screen.getByRole('heading', { level: 2, name: 'Tonight' });
  expect(title.compareDocumentPosition(headline) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(headline.compareDocumentPosition(tonight) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
});

describe("the latest Slate's results, under the headline (#66)", () => {
  const { recent, today } = summary;
  afterEach(() => { Object.assign(summary, { recent, today }); });
  const results = () => screen.queryByRole('link', { name: /\d right/ });

  test('one line names the Slate by its date, just after the headline', () => {
    render(<App />);
    expect(results()).toHaveTextContent(/^Dec 4, 2026: 2 of 3 right$/);
    const headline = screen.getByText((_, el) => el.tagName === 'P' && el.textContent.startsWith('Live Record:'));
    expect(headline.nextElementSibling).toContainElement(results());
  });

  test('it links to the table of those Picks, which can take focus', () => {
    render(<App />);
    const table = screen.getByRole('table', { name: 'Recent scored Picks' });
    expect(results().getAttribute('href')).toBe(`#${table.id}`);
    expect(table).toHaveAttribute('tabindex', '-1');
  });

  test('a night with none right still shows, and earlier Slates are not counted in it', () => {
    const wrong = recent.slice(0, 2).map((pick) => ({ ...pick, result: { ...pick.result, correct: false } }));
    summary.recent = [...wrong, { ...recent[2], slate: '2026-12-03' }];
    render(<App />);
    expect(results()).toHaveTextContent(/^Dec 4, 2026: 0 of 2 right$/);
  });

  test('while Picks of that Slate still wait for a result it says "so far", but not for a Void Pick', () => {
    const waiting = { ...recent[0], game_id: 'waiting', result: null, scored: false };
    summary.today = [...recent, waiting];
    const { unmount } = render(<App />);
    expect(results()).toHaveTextContent(/^Dec 4, 2026: 2 of 3 right so far$/);
    unmount();

    summary.today = [...recent, { ...waiting, void: true, void_reason: 'postponed' }];
    render(<App />);
    expect(results()).toHaveTextContent(/^Dec 4, 2026: 2 of 3 right$/);
  });
});

const liveRecord = () => screen.getByRole('region', { name: 'Live Record' });
// A figure's label with its value and notes, as one run of text.
const figure = (label) => within(liveRecord()).getByText(label, { selector: 'dt' }).parentElement.textContent;

test('the Record shows each figure from the summary, each next to its Home Baseline', () => {
  render(<App />);

  expect(figure('Accuracy')).toBe(
    'Accuracy65%95% confidence interval 45%–81%Home Baseline 52%, always picking home',
  );
  expect(figure('Brier score')).toBe(
    'Brier score0.221Lower is better. Home Baseline 0.250, a fixed 54% for home every game, the 2024-25 home-win rate set before Picks began',
  );
  expect(figure('Scored Games')).toBe('Scored Games2315 right, since Dec 2, 2026');
  expect(liveRecord()).toHaveTextContent('Model Version 3f9a1c0e7b2d');
  expect(liveRecord()).toHaveTextContent('as of Dec 5, 2026');
});

describe('the games with no Pick (#64)', () => {
  const { coverage } = summary;
  afterEach(() => { summary.coverage = coverage; });
  const line = () => within(liveRecord()).queryByText(/had a Pick/)?.textContent;

  test('the Record says how many games had a Pick', () => {
    render(<App />);
    expect(line()).toBe('23 of 25 games had a Pick.');
  });

  test('a Pick that is not counted is named, so the line agrees with the Scored Games', () => {
    summary.coverage = { games: 25, with_pick: 24, not_counted: 1 };
    render(<App />);
    expect(line()).toBe('24 of 25 games had a Pick, 1 of them not counted.');
  });

  test.each([['before a game is over', null], ['in a summary from before it was counted', undefined]])(
    'there is no line %s',
    (_, missing) => {
      summary.coverage = missing;
      render(<App />);
      expect(line()).toBeUndefined();
      expect(figure('Scored Games')).toBe('Scored Games2315 right, since Dec 2, 2026');
    },
  );
});

describe('accuracy by confidence, beside the 2024-25 Backtest (#65)', () => {
  const [version] = summary.model_versions;
  const { by_confidence: measured } = version;
  afterEach(() => { version.by_confidence = measured; });
  const table = () => within(liveRecord()).queryByRole('table', { name: 'Accuracy by confidence' });
  const rows = () =>
    within(table()).getAllByRole('row').map((row) => [...row.children].map((cell) => cell.textContent));

  test('each band shows its accuracy with its games, live and in the Backtest', () => {
    render(<App />);
    expect(rows()).toEqual([
      ['Confidence', 'Live Record', '2024-25 Backtest'],
      ['Clear favorites', '80% (8 of 10)', '74% (317 of 427)'],
      ['Favors', '63% (5 of 8)', '61% (107 of 176)'],
      ['Close games', '40% (2 of 5)', '53% (88 of 166)'],
    ]);
    expect(within(table()).getAllByRole('columnheader')).toHaveLength(3);
    expect(within(table()).getAllByRole('rowheader')).toHaveLength(3);
  });

  test('a band with no Scored Games says so and shows no live percentage', () => {
    version.by_confidence = [{ confidence: 'High', scored_games: 0, correct: 0 }, ...measured.slice(1)];
    render(<App />);
    expect(rows()[1]).toEqual(['Clear favorites', '0 Scored Games', '74% (317 of 427)']);
  });

  test('a summary from before the bands were counted shows no table', () => {
    delete version.by_confidence;
    render(<App />);
    expect(table()).not.toBeInTheDocument();
    expect(figure('Accuracy')).toMatch(/^Accuracy65%/);
  });
});

// A line's points as [x, y] pairs in the plot's 0-100 box, y down.
const pointsOf = (line) => line.getAttribute('points').split(' ').map((p) => p.split(',').map(Number));

test('the running-accuracy chart draws the model in ink and the Home Baseline in grey, on a y-scale', () => {
  render(<App />);

  const chart = within(liveRecord()).getByRole('img', {
    name: 'Running accuracy from Dec 2, 2026 to Dec 4, 2026: Model 65%, Home Baseline 52%, over 23 Scored Games.',
  });
  // The fixture's values run from 52.2% to 75%, so the scale runs 50% to 80% in 10-point steps.
  expect(within(chart).getAllByText(/^\d+%$/).map((tick) => tick.textContent)).toEqual(['50%', '60%', '70%', '80%']);
  expect(chart).toHaveTextContent('Dec 2, 2026');
  expect(chart).toHaveTextContent('Dec 4, 2026');

  const [model, baseline] = chart.querySelectorAll('polyline');
  expect(within(chart).getByText('Model')).toBeInTheDocument();
  expect(model).toHaveAttribute('stroke', 'rgb(var(--ink))');
  expect(within(chart).getByText('Home Baseline')).toBeInTheDocument();
  expect(baseline).toHaveAttribute('stroke', 'rgb(var(--muted))');

  // Dec 2, 3 and 4 sit at x 0, 50 and 100. Model: 75% is 25 of the 30 points
  // up the scale (y 16.67), then 64.3% (y 52.38) and 65.2% (y 49.28).
  const expectPoints = (line, expected) => pointsOf(line).forEach(([x, y], i) => {
    expect(x).toBeCloseTo(expected[i][0], 1);
    expect(y).toBeCloseTo(expected[i][1], 1);
  });
  expectPoints(model, [[0, 16.67], [50, 52.38], [100, 49.28]]);
  // Home Baseline: 62.5% (y 58.33), 57.1% (y 76.19), 52.2% (y 92.75).
  expectPoints(baseline, [[0, 58.33], [50, 76.19], [100, 92.75]]);
});

const cellsOf = (row) => within(row).getAllByRole('cell').map((cell) => cell.textContent);

test('recent scored Picks are listed newest first, each marked right or wrong', () => {
  render(<App />);

  const table = within(liveRecord()).getByRole('table', { name: 'Recent scored Picks' });
  const [, ...rows] = within(table).getAllByRole('row');
  within(table).getAllByRole('columnheader').forEach((header) => expect(header).toHaveAttribute('scope', 'col'));
  // The Pick's probability is the picked team's: DEN at LAL had LAL at 38.4% to win at home.
  expect(rows.map(cellsOf)).toEqual([
    ['Dec 4, 2026'], // the Slate's date, shown only on phones, in place of the Date column
    ['Dec 4, 2026', 'DEN at LAL', 'DEN 62%', 'LAL 118–112', 'wrong'],
    ['Dec 4, 2026', 'NYK at BOS', 'BOS 62%', 'BOS 121–109', 'right'],
    ['Dec 4, 2026', 'CHI at MIA', 'MIA 57%', 'MIA 104–99', 'right'],
  ]);
  // Each mark is drawn as a check or a cross beside its words.
  rows.slice(1).forEach((row) => expect(within(row).getAllByRole('cell').at(-1).querySelector('svg')).not.toBeNull());
});

const whyThisPick = () => within(liveRecord()).getByRole('region', { name: 'Why this pick' });
const reasons = () => within(whyThisPick()).queryAllByRole('listitem').map((item) => item.textContent);

test("choosing a recent Pick shows its stored Contributions in Why this pick, with plain labels", async () => {
  render(<App />);

  // The newest Pick is shown first. Its back-to-back input (0.002) rounds to 0.00 and is left out.
  expect(whyThisPick()).toHaveTextContent('DEN at LAL, Dec 4, 2026');
  expect(reasons()).toEqual([
    'Elo gap0.41 toward DEN',
    'Net rating, last 100.19 toward DEN',
    'Rest days0.09 toward LAL',
    'Win %, season0.06 toward DEN',
  ]);

  await userEvent.click(within(liveRecord()).getByRole('button', { name: 'NYK at BOS' }));
  expect(within(liveRecord()).getByRole('button', { name: 'NYK at BOS' })).toHaveAttribute('aria-pressed', 'true');
  expect(whyThisPick()).toHaveTextContent('NYK at BOS, Dec 4, 2026');
  expect(reasons()).toEqual([
    'Elo gap0.30 toward BOS',
    'Point margin, last 100.14 toward BOS',
    'Shooting, last 100.05 toward NYK',
  ]);

  // A Pick whose Model Version has no committed model file has no Contributions.
  await userEvent.click(within(liveRecord()).getByRole('button', { name: 'CHI at MIA' }));
  expect(whyThisPick()).toHaveTextContent('No Contributions');
  expect(reasons()).toEqual([]);
});

test('the Matchup and the Record each have their own Why this pick', () => {
  render(<App />);

  const panels = screen.getAllByRole('region', { name: 'Why this pick' });
  expect(panels).toHaveLength(2);
  expect(new Set(panels.map((panel) => panel.getAttribute('aria-labelledby'))).size).toBe(2);
});

test("the Record links to the Picks file's commit history, in the same tab as every other link", () => {
  render(<App />);

  expect(within(liveRecord()).getByRole('link', { name: /commit history/ })).toHaveAttribute(
    'href',
    'https://github.com/Danie1Le/NBA-Predict/commits/master/live/picks.csv',
  );
  screen.getAllByRole('link').forEach((link) => expect(link).not.toHaveAttribute('target'));
});
