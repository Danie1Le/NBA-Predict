import { render, screen, waitFor, within } from '@testing-library/react';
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
