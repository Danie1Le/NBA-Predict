import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { readFileSync } from 'fs';
import { join } from 'path';
import fixture from './matchupParity.json';
import App from './App';
import { TEAMS } from './teams';

// The whole page on published files: the parity fixture's model and its full
// 2026-11-28 form (written by `cd backend && python browserFiles.py`).
jest.mock('./generated/model.json', () => require('./matchupParity.json').model, { virtual: true });
jest.mock('./generated/form.json', () => require('./matchupParity.json').forms['2026-11-28'], { virtual: true });
jest.mock('./generated/liveRecord.json', () => null, { virtual: true });

// Two matchups the Python frozen model predicted: its strongest home favorite,
// then its strongest road favorite among four other teams.
const CASES = fixture.cases
  .filter((c) => c.form === '2026-11-28')
  .sort((a, b) => b.home_win_prob - a.home_win_prob);
const first = CASES[0];
const second = [...CASES].reverse().find((c) => ![c.home, c.away].some((t) => [first.home, first.away].includes(t)));
const teamOf = (id) => TEAMS.find((team) => team.id === Number(id));
const pct = (p) => `${Math.round(p * 100)}%`;

beforeEach(() => {
  global.fetch = jest.fn();
  jest.spyOn(XMLHttpRequest.prototype, 'open');
  window.history.replaceState(null, '', `/?away=${teamOf(first.away).abbreviation}&home=${teamOf(first.home).abbreviation}`);
});

afterEach(() => jest.restoreAllMocks());

const matchupSection = () => screen.getByRole('region', { name: 'Matchup' });

test("choosing teams shows the frozen model's prediction with no network request, and keeps the URL in step", async () => {
  render(<App />);
  const matchup = matchupSection();
  expect(within(matchup).getByLabelText('Away')).toHaveDisplayValue(teamOf(first.away).name);
  expect(within(matchup).getByLabelText('Home')).toHaveDisplayValue(teamOf(first.home).name);
  expect(within(matchup).getByText(pct(first.home_win_prob))).toBeInTheDocument();
  expect(within(matchup).getByText(pct(1 - first.home_win_prob))).toBeInTheDocument();

  await userEvent.selectOptions(within(matchup).getByLabelText('Away'), teamOf(second.away).name);
  await userEvent.selectOptions(within(matchup).getByLabelText('Home'), teamOf(second.home).name);

  expect(within(matchup).getByText(pct(second.home_win_prob))).toBeInTheDocument();
  expect(within(matchup).getByText(pct(1 - second.home_win_prob))).toBeInTheDocument();
  expect(matchup).toHaveTextContent(/The model (makes|favors|sees)/);
  expect(window.location.search).toBe(`?away=${teamOf(second.away).abbreviation}&home=${teamOf(second.home).abbreviation}`);
  expect(global.fetch).not.toHaveBeenCalled();
  expect(XMLHttpRequest.prototype.open).not.toHaveBeenCalled();
});

// Dropping the #fragment also stops the browser scrolling to the section a link names (#68).
test("a link's #fragment stays in the URL on load, on choosing teams and on swapping", async () => {
  const teams = (away, home) => `?away=${teamOf(away).abbreviation}&home=${teamOf(home).abbreviation}#live-record`;
  const urlNow = () => window.location.search + window.location.hash;
  window.history.replaceState(null, '', `/${teams(first.away, first.home)}`);
  render(<App />);
  expect(urlNow()).toBe(teams(first.away, first.home));

  await userEvent.selectOptions(within(matchupSection()).getByLabelText('Away'), teamOf(second.away).name);
  expect(urlNow()).toBe(teams(second.away, first.home));

  await userEvent.click(within(matchupSection()).getByRole('button', { name: 'Swap home and away teams' }));
  expect(urlNow()).toBe(teams(first.home, second.away));
});

test('a link with a #fragment and no teams keeps it beside the default matchup', () => {
  window.history.replaceState(null, '', '/#live-record');
  render(<App />);
  expect(window.location.search + window.location.hash).toBe('?away=IND&home=OKC#live-record');
});

test('the Matchup section offers one model, from 2026-27 form, with no predict button', () => {
  render(<App />);
  const matchup = matchupSection();
  expect(matchup).toHaveTextContent('2026-27');
  expect(matchup).not.toHaveTextContent('2024-25 matchup');
  expect(within(matchup).queryByRole('button', { name: /predict/i })).not.toBeInTheDocument();
  expect(within(matchup).queryByRole('radiogroup')).not.toBeInTheDocument();
  expect(matchup).not.toHaveTextContent(/XGBoost/);
});

// Python's top Contributions for a fixture case, as the page should state them.
const statedContributions = (c) =>
  c.top_contributions.map(({ contribution }) => {
    const toward = teamOf(contribution >= 0 ? c.home : c.away).abbreviation;
    return `${Math.abs(contribution).toFixed(2)} toward ${toward}`;
  });

const whyThisPick = () => within(matchupSection()).getByRole('region', { name: 'Why this pick' });

const expectWhyThisPick = (c) => {
  const items = within(whyThisPick()).getAllByRole('listitem');
  expect(items).toHaveLength(5);
  statedContributions(c).forEach((stated, i) => {
    expect(items[i]).toHaveTextContent(stated);
    // A plain label, not the model's input name.
    expect(items[i]).not.toHaveTextContent(/[A-Z]_|_r10|_std/);
  });
};

test("Why this pick lists Python's top five Contributions, each signed toward its team, and notes equal rest", () => {
  render(<App />);
  expectWhyThisPick(first);
  expect(whyThisPick()).toHaveTextContent('2026-27 form, through Nov 28, 2026.');
  expect(matchupSection()).toHaveTextContent(
    'A hypothetical matchup assumes equal rest, so these are Predictions, not Picks.',
  );
});

// A pairing the fixture also has the other way round (teams 15 apart in its id
// order), away from the default IND at OKC so either select can take it.
const DEFAULTS = ['1610612754', '1610612760'];
const swappable = CASES.find(
  (c) => !DEFAULTS.includes(c.home) && !DEFAULTS.includes(c.away)
    && CASES.some((r) => r.home === c.away && r.away === c.home),
);
const swapped = CASES.find((r) => r.home === swappable.away && r.away === swappable.home);

test('changing either team or swapping updates the court and Why this pick at once, with no request', async () => {
  window.history.replaceState(null, '', '/');
  render(<App />);
  const matchup = matchupSection();

  await userEvent.selectOptions(within(matchup).getByLabelText('Home'), teamOf(swappable.home).name);
  await userEvent.selectOptions(within(matchup).getByLabelText('Away'), teamOf(swappable.away).name);
  expect(within(matchup).getByText(pct(swappable.home_win_prob))).toBeInTheDocument();
  expectWhyThisPick(swappable);

  await userEvent.click(within(matchup).getByRole('button', { name: 'Swap home and away teams' }));
  expect(within(matchup).getByLabelText('Home')).toHaveDisplayValue(teamOf(swapped.home).name);
  expect(within(matchup).getByText(pct(swapped.home_win_prob))).toBeInTheDocument();
  expectWhyThisPick(swapped);
  expect(window.location.search).toBe(
    `?away=${teamOf(swapped.away).abbreviation}&home=${teamOf(swapped.home).abbreviation}`,
  );

  expect(global.fetch).not.toHaveBeenCalled();
  expect(XMLHttpRequest.prototype.open).not.toHaveBeenCalled();
});

test('the Matchup shows no box-score table', () => {
  render(<App />);
  expect(within(matchupSection()).queryByRole('table')).not.toBeInTheDocument();
  expect(matchupSection()).not.toHaveTextContent(/Head to head|Field goal|recommended/i);
});

test('the Record section holds the Live Record, and Tonight waits for its Picks', () => {
  render(<App />);
  const record = screen.getByRole('region', { name: 'Record' });
  expect(within(record).getByRole('region', { name: 'Live Record' })).toHaveTextContent(
    'The Live Record starts with the first published Picks.',
  );
  // The README links to /#live-record.
  expect(record.querySelector('#live-record')).not.toBeNull();

  expect(screen.getByRole('region', { name: 'Tonight' })).toHaveTextContent('Picks begin with the first daily run.');
});

const SECTIONS = [
  ['Tonight', 'tonight'],
  ['Record', 'record'],
  ['Matchup', 'matchup'],
  ["How it's tested", 'how-its-tested'],
];

test('the page is called Halfcourt and says what it is', () => {
  render(<App />);

  const topBar = screen.getByRole('banner');
  expect(within(topBar).getByRole('heading', { level: 1 })).toHaveTextContent('Halfcourt');
  expect(within(topBar).getByText('NBA win probabilities, picked before tip-off')).toBeInTheDocument();
  expect(screen.getByText(/Not affiliated with the NBA/)).toBeInTheDocument();

  const indexHtml = readFileSync(join(__dirname, '..', 'public', 'index.html'), 'utf8');
  expect(indexHtml).toMatch(/<title>Halfcourt<\/title>/);
});

test('the top bar links to four sections, each with a heading and an anchor', () => {
  render(<App />);

  const nav = screen.getByRole('navigation', { name: 'Sections' });
  for (const [name, anchor] of SECTIONS) {
    expect(within(nav).getByRole('link', { name })).toHaveAttribute('href', `#${anchor}`);

    const heading = screen.getByRole('heading', { level: 2, name });
    expect(heading.closest('section')).toHaveAttribute('id', anchor);
  }

  expect(within(screen.getByRole('banner')).getByRole('link', { name: 'GitHub' })).toHaveAttribute(
    'href',
    'https://github.com/Danie1Le/NBA-Predict',
  );
});

const cellsOf = (row) => within(row).getAllByRole('cell').map((cell) => cell.textContent);

test("How it's tested shows the 2024-25 Backtest with the README's figures", () => {
  render(<App />);

  const section = screen.getByRole('region', { name: "How it's tested" });
  const table = within(section).getByRole('table', { name: /2024-25 Backtest/ });
  expect(within(table).getAllByRole('columnheader').map((cell) => cell.textContent)).toEqual([
    '2024-25 Backtest',
    'Accuracy',
    'AUC',
    'Log loss',
  ]);

  const [, shipped, forest, xgboost, elo, home] = within(table).getAllByRole('row');
  expect(within(shipped).getByRole('rowheader')).toHaveTextContent(/Shipped model/);
  expect(cellsOf(shipped)).toEqual(['66.6%', '0.721', '0.613']);
  expect(within(forest).getByRole('rowheader')).toHaveTextContent(/Random forest/);
  expect(cellsOf(forest)).toEqual(['63.3%', '0.698', '0.629']);
  expect(within(xgboost).getByRole('rowheader')).toHaveTextContent(/XGBoost/);
  expect(cellsOf(xgboost)).toEqual(['62.5%', '0.681', '0.649']);
  expect(within(elo).getByRole('rowheader')).toHaveTextContent(/Elo rating alone/);
  expect(cellsOf(elo)).toEqual(['66.1%', '0.717', '0.615']);
  expect(within(home).getByRole('rowheader')).toHaveTextContent(/Always pick the home team/);
  expect(cellsOf(home)).toEqual(['54.1%', '–', '–']);
  expect(within(section).getByRole('region', { name: '2024-25 Backtest' })).toHaveTextContent(
    /Logistic regression makes the Picks because, with about 1,000 training games, the tree models overfit\./,
  );

  // The proof sits on the page; nothing opens a popup to show it.
  expect(screen.queryByRole('button', { name: /How it works/i })).not.toBeInTheDocument();
  expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
});

test("How it's tested says how to check the Picks, what the model can't see, and where the source is", () => {
  render(<App />);

  const section = screen.getByRole('region', { name: "How it's tested" });

  const checking = within(section).getByRole('region', { name: 'How Picks are timestamped' });
  // The hourly window of .github/workflows/daily-picks.yml, with no fixed time
  // and no Pick promised for every game (#63).
  expect(checking).toHaveTextContent(/tried every hour from about 6am to 10pm ET \(7am to 11pm in summer\)/);
  expect(checking).toHaveTextContent(/GitHub can start a run hours late or skip it/);
  expect(checking).toHaveTextContent(/a game that tips off first gets no Pick/);
  expect(checking).not.toHaveTextContent(/morning|each game|every game/);
  expect(checking).toHaveTextContent(/before its Tip-off/);
  expect(checking).toHaveTextContent(/never edited or deleted/);
  expect(within(checking).getByRole('link', { name: /git history/ })).toHaveAttribute(
    'href',
    'https://github.com/Danie1Le/NBA-Predict/commits/master/live/picks.csv',
  );
  expect(within(checking).getByRole('link', { name: /Actions logs/ })).toHaveAttribute(
    'href',
    'https://github.com/Danie1Le/NBA-Predict/actions',
  );

  const limits = within(section).getByRole('region', { name: "What the model can't see" });
  for (const unseen of [/injuries/, /lineups/, /trades/]) expect(limits).toHaveTextContent(unseen);
  // Only last-10 rolling inputs (backend/featureEngineering.MODEL_FEATURES).
  expect(limits).toHaveTextContent(/form over the last 10 games, season win rate,/);

  expect(within(section).getByRole('link', { name: 'Source on GitHub' })).toHaveAttribute(
    'href',
    'https://github.com/Danie1Le/NBA-Predict',
  );
});
