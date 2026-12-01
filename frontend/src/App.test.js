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

const FORM = fixture.forms['2026-11-28'];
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

test('the Matchup section offers one model, from 2026-27 form, with no predict button', () => {
  render(<App />);
  const matchup = matchupSection();
  expect(matchup).toHaveTextContent('2026–27');
  expect(matchup).not.toHaveTextContent('2024–25 matchup');
  expect(within(matchup).queryByRole('button', { name: /predict/i })).not.toBeInTheDocument();
  expect(within(matchup).queryByRole('radiogroup')).not.toBeInTheDocument();
  expect(matchup).not.toHaveTextContent(/XGBoost/);
});

test('team stats render from the published form', () => {
  render(<App />);
  const matchup = matchupSection();
  const stats = (id) => FORM.teams[id].stats;
  const record = (s) => `${s.season_wins}–${s.season_games - s.season_wins}`;

  expect(matchup).toHaveTextContent('2026–27 season, through Nov 28, 2026.');
  expect(matchup).toHaveTextContent(record(stats(first.away)));
  expect(matchup).toHaveTextContent(record(stats(first.home)));
  expect(matchup).toHaveTextContent(stats(first.home).season_pts.toFixed(1));
});

test('the Record section holds the Live Record, and Tonight waits for its Picks', () => {
  render(<App />);
  const record = screen.getByRole('region', { name: 'Record' });
  expect(within(record).getByRole('region', { name: 'Live Record' })).toHaveTextContent(
    'The Live Record starts with the first published Picks.',
  );
  // The README links to /#live-record.
  expect(record.querySelector('#live-record')).not.toBeNull();

  expect(screen.getByRole('region', { name: 'Tonight' })).toHaveTextContent(/Tonight's Picks/);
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

  const [, shipped, elo, home] = within(table).getAllByRole('row');
  expect(within(shipped).getByRole('rowheader')).toHaveTextContent(/Shipped model/);
  expect(cellsOf(shipped)).toEqual(['66.6%', '0.721', '0.613']);
  expect(within(elo).getByRole('rowheader')).toHaveTextContent(/Elo rating alone/);
  expect(cellsOf(elo)).toEqual(['66.1%', '0.717', '0.615']);
  expect(within(home).getByRole('rowheader')).toHaveTextContent(/Always pick the home team/);
  expect(cellsOf(home)).toEqual(['54.1%', '–', '–']);

  // The proof sits on the page; nothing opens a popup to show it.
  expect(screen.queryByRole('button', { name: /How it works/i })).not.toBeInTheDocument();
  expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
});

test("How it's tested says how to check the Picks, what the model can't see, and where the source is", () => {
  render(<App />);

  const section = screen.getByRole('region', { name: "How it's tested" });

  const checking = within(section).getByRole('region', { name: 'How Picks are timestamped' });
  expect(checking).toHaveTextContent(/before its Tip-off/);
  expect(checking).toHaveTextContent(/never edited or deleted/);
  expect(within(checking).getByRole('link', { name: /git history/ })).toHaveAttribute(
    'href',
    'https://github.com/Danie1Le/NBA-Predict/commits/master',
  );
  expect(within(checking).getByRole('link', { name: /Actions logs/ })).toHaveAttribute(
    'href',
    'https://github.com/Danie1Le/NBA-Predict/actions',
  );

  const limits = within(section).getByRole('region', { name: "What the model can't see" });
  for (const unseen of [/injuries/, /lineups/, /trades/]) expect(limits).toHaveTextContent(unseen);

  expect(within(section).getByRole('link', { name: 'Source on GitHub' })).toHaveAttribute(
    'href',
    'https://github.com/Danie1Le/NBA-Predict',
  );
});
