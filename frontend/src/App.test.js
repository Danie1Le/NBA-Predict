import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { readFileSync } from 'fs';
import { join } from 'path';
import App from './App';
import * as api from './api';

// The page is tested from the outside, with a fake API client in place of
// the network. Only the matchup tool talks to the API.
jest.mock('./api', () => ({
  checkHealth: jest.fn(),
  getTeams: jest.fn(),
  getModels: jest.fn(),
  getTeamStats: jest.fn(),
  predictGame: jest.fn(),
  describeError: () => "Couldn't reach the prediction server. Check your connection.",
}));

beforeEach(() => {
  jest.resetAllMocks();
  window.history.replaceState(null, '', '/');
  api.checkHealth.mockResolvedValue(true);
  api.getTeams.mockResolvedValue(null);
  api.getModels.mockResolvedValue(null);
  api.getTeamStats.mockReturnValue(new Promise(() => {}));
});

test('the matchup tool predicts the matchup in the URL and keeps the URL in step', async () => {
  window.history.replaceState(null, '', '/?away=BOS&home=LAL');
  api.predictGame.mockResolvedValue({
    home_win_probability: 0.62,
    away_win_probability: 0.38,
    prediction: 1,
    confidence: 'medium',
    model_used: 'xgb',
  });
  render(<App />);

  const matchup = screen.getByRole('region', { name: 'Matchup' });
  expect(within(matchup).getByLabelText('Away')).toHaveDisplayValue('Boston Celtics');
  expect(within(matchup).getByLabelText('Home')).toHaveDisplayValue('Los Angeles Lakers');

  const predict = await within(matchup).findByRole('button', { name: 'Predict winner' });
  await waitFor(() => expect(predict).toBeEnabled());
  await userEvent.click(predict);

  expect(api.predictGame).toHaveBeenCalledWith({
    homeTeamId: 1610612747,
    awayTeamId: 1610612738,
    model: 'xgb',
  });
  expect(await within(matchup).findByText('62%')).toBeInTheDocument();
  expect(within(matchup).getByText('38%')).toBeInTheDocument();

  await userEvent.selectOptions(within(matchup).getByLabelText('Away'), 'Miami Heat');
  expect(new URLSearchParams(window.location.search).get('away')).toBe('MIA');
  expect(new URLSearchParams(window.location.search).get('home')).toBe('LAL');
});

const SECTIONS = [
  ['Tonight', 'tonight'],
  ['Record', 'record'],
  ['Matchup', 'matchup'],
  ["How it's tested", 'how-its-tested'],
];

test('the page is called Halfcourt and says what it is', async () => {
  render(<App />);

  const topBar = screen.getByRole('banner');
  expect(within(topBar).getByRole('heading', { level: 1 })).toHaveTextContent('Halfcourt');
  expect(within(topBar).getByText('NBA win probabilities, picked before tip-off')).toBeInTheDocument();
  expect(screen.getByText(/Not affiliated with the NBA/)).toBeInTheDocument();

  const indexHtml = readFileSync(join(__dirname, '..', 'public', 'index.html'), 'utf8');
  expect(indexHtml).toMatch(/<title>Halfcourt<\/title>/);
  await screen.findByRole('button', { name: 'Predict winner' });
});

test('the top bar links to four sections, each with a heading and an anchor', async () => {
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
  await screen.findByRole('button', { name: 'Predict winner' });
});

const cellsOf = (row) => within(row).getAllByRole('cell').map((cell) => cell.textContent);

test("How it's tested shows the 2024-25 Backtest with the README's figures", async () => {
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
  await screen.findByRole('button', { name: 'Predict winner' });
});

test("How it's tested says how to check the Picks, what the model can't see, and where the source is", async () => {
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
  await screen.findByRole('button', { name: 'Predict winner' });
});

describe('when the API is waking or down', () => {
  beforeEach(() => jest.useFakeTimers());
  afterEach(() => jest.useRealTimers());

  // Lets the page's connection attempts run their course.
  const waitSeconds = async (seconds) => {
    for (let elapsed = 0; elapsed < seconds; elapsed += 1) {
      // eslint-disable-next-line no-await-in-loop
      await act(async () => {
        jest.advanceTimersByTime(1000);
      });
    }
  };

  const expectOtherSectionsReadable = () => {
    for (const name of ['Tonight', 'Record', "How it's tested"]) {
      const region = screen.getByRole('region', { name });
      expect(within(region).queryByRole('status')).not.toBeInTheDocument();
      expect(within(region).queryByRole('alert')).not.toBeInTheDocument();
    }
    const tested = screen.getByRole('region', { name: "How it's tested" });
    expect(within(tested).getByRole('table', { name: /2024-25 Backtest/ })).toHaveTextContent('66.6%');
  };

  test('only Matchup says the API is waking, with a retry', async () => {
    api.checkHealth.mockReturnValue(new Promise(() => {}));
    render(<App />);
    await waitSeconds(4);

    const matchup = screen.getByRole('region', { name: 'Matchup' });
    expect(within(matchup).getByRole('status')).toHaveTextContent(
      'The prediction server is waking up, which can take up to a minute.',
    );
    expect(within(matchup).getByRole('button', { name: 'Retry' })).toBeInTheDocument();
    expect(screen.getAllByRole('status')).toHaveLength(1);
    expectOtherSectionsReadable();
  });

  test('only Matchup says the API is down, and its retry tries again', async () => {
    api.checkHealth.mockRejectedValue(new Error('Network Error'));
    render(<App />);
    await waitSeconds(20);

    const matchup = screen.getByRole('region', { name: 'Matchup' });
    expect(within(matchup).getByRole('alert')).toHaveTextContent("Couldn't reach the prediction server.");
    expect(screen.getAllByRole('alert')).toHaveLength(1);
    expectOtherSectionsReadable();

    const callsBefore = api.checkHealth.mock.calls.length;
    api.checkHealth.mockResolvedValue(true);
    fireEvent.click(within(matchup).getByRole('button', { name: 'Retry' }));
    await waitSeconds(1);

    expect(api.checkHealth.mock.calls.length).toBeGreaterThan(callsBefore);
    expect(within(matchup).queryByRole('alert')).not.toBeInTheDocument();
    expect(within(matchup).getByRole('button', { name: 'Predict winner' })).toBeEnabled();
  });
});
