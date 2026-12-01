import React from 'react';
import { act } from 'react-dom/test-utils';
import { createRoot } from 'react-dom/client';
import LiveRecord from './LiveRecord';

globalThis.IS_REACT_ACT_ENVIRONMENT = true;

let container;
let root;

beforeEach(() => {
  container = document.createElement('div');
  document.body.appendChild(container);
  root = createRoot(container);
});

afterEach(() => {
  act(() => root.unmount());
  container.remove();
});

const render = (summary) => {
  act(() => root.render(<LiveRecord summary={summary} />));
  return container;
};

const text = () => container.textContent.replace(/\s+/g, ' ');

test('before the first published Picks, the Live Record says when it starts', () => {
  render(null);

  expect(text()).toContain('The Live Record starts with the first published Picks');
  expect(container.querySelector('#live-record')).not.toBeNull();
});

const VERSION = '3f9a1c0e7b2d4a6f8e1c3b5d7f9a2c4e6b8d0f1a3c5e7b9d2f4a6c8e0b1d3f5a';

const pick = (overrides) => ({
  game_id: '401810001',
  slate: '2026-12-02',
  tip_off_utc: '2026-12-03T00:30:00Z',
  published_utc: '2026-12-02T13:04:11Z',
  season_type: 'regular',
  model_version: VERSION,
  home_team: 'BOS',
  away_team: 'NYK',
  home_win_prob: 0.623,
  picked_winner: 'BOS',
  void: false,
  void_reason: null,
  result: null,
  contributions: null,
  ...overrides,
});

test('on the first day, with zero Scored Games, it shows the start date and today\'s Picks without an accuracy', () => {
  render({
    as_of: '2026-12-02',
    home_baseline_probability: 0.541,
    model_versions: [{
      model_version: VERSION,
      start_date: '2026-12-02',
      as_of: '2026-12-02',
      scored_games: 0,
      correct: 0,
      accuracy: null,
      accuracy_ci95: null,
      brier: null,
      home_baseline: { accuracy: null, brier: null },
      running_accuracy: [],
    }],
    today: [
      pick({}),
      pick({ game_id: '401810002', home_team: 'LAL', away_team: 'DEN', home_win_prob: 0.384, picked_winner: 'DEN' }),
    ],
    recent: [],
  });

  expect(text()).toContain('0 Scored Games');
  expect(text()).toContain('since Dec 2, 2026');
  expect(text()).toContain('No Scored Games yet');
  expect(text()).not.toContain('%–'); // no confidence interval before any game is scored
  expect(text()).toContain('NYK at BOS');
  expect(text()).toContain('Pick: BOS');
  expect(text()).toContain('home win 62.3%');
  expect(text()).toContain('DEN at LAL');
  expect(text()).toContain('home win 38.4%');
  expect(text()).toContain('No scored Picks yet');
});

const MANY_GAMES = {
  as_of: '2027-01-14',
  home_baseline_probability: 0.541,
  model_versions: [{
    model_version: VERSION,
    start_date: '2026-12-02',
    as_of: '2027-01-14',
    scored_games: 312,
    correct: 204,
    accuracy: 0.6538461538461539,
    accuracy_ci95: [0.5994, 0.7044],
    brier: 0.21337,
    home_baseline: { accuracy: 0.5480769230769231, brier: 0.24712 },
    running_accuracy: [],
  }],
  today: [pick({ game_id: '401810900', slate: '2027-01-14', tip_off_utc: '2027-01-15T00:00:00Z' })],
  recent: [
    pick({
      game_id: '401810890',
      slate: '2027-01-13',
      home_team: 'MIA',
      away_team: 'CHI',
      home_win_prob: 0.571,
      picked_winner: 'MIA',
      result: { home_points: 104, away_points: 111, winner: 'CHI', correct: false },
      contributions: [
        { feature: 'ELO_DIFF', feature_value: 41.2, contribution: 0.318, toward: 'home', team: 'MIA' },
        { feature: 'NET_RATING_L10_DIFF', feature_value: -3.1, contribution: -0.207, toward: 'away', team: 'CHI' },
      ],
    }),
    pick({
      game_id: '401810891',
      slate: '2027-01-13',
      home_team: 'PHX',
      away_team: 'SAC',
      home_win_prob: 0.702,
      picked_winner: 'PHX',
      result: { home_points: 120, away_points: 99, winner: 'PHX', correct: true },
    }),
  ],
};

test('with many Scored Games it shows accuracy with its interval and Brier, each next to its Home Baseline', () => {
  render(MANY_GAMES);

  expect(text()).toContain('312 Scored Games');
  expect(text()).toContain('since Dec 2, 2026');
  expect(text()).toContain('65.4% (204 of 312)');
  expect(text()).toContain('95% confidence interval 59.9%–70.4%');
  expect(text()).toContain('Home Baseline accuracy54.8%');
  expect(text()).toContain('Always picks the home team');
  expect(text()).toContain('Brier score0.213Lower is better');
  expect(text()).toContain('Home Baseline Brier0.247');
  expect(text()).toContain('Gives the home team 54.1% every game');
  expect(text()).toContain(VERSION.slice(0, 12));
});

test('recent scored Picks show their outcome and Contributions', () => {
  render(MANY_GAMES);

  expect(text()).toContain('CHI at MIA');
  expect(text()).toContain('CHI 111, MIA 104: wrong');
  expect(text()).toContain('SAC 99, PHX 120: correct');
  expect(text()).toContain('ELO_DIFF+0.32 toward MIA');
  expect(text()).toContain('NET_RATING_L10_DIFF−0.21 toward CHI');
});

test('a postponed game shows as a Void Pick', () => {
  render({ ...MANY_GAMES, today: [pick({ void: true, void_reason: 'postponed' })] });

  expect(text()).toContain('Void (postponed)');
});

test('a Pick with no result a week after Tip-off shows as a Void Pick', () => {
  render({ ...MANY_GAMES, today: [pick({ void: true, void_reason: 'no_result' })] });

  expect(text()).toContain('Void (no result)');
});

test("the latest Slate's Picks are titled with its date", () => {
  render(MANY_GAMES);

  expect(text()).toContain('Picks for Jan 14, 2027');
});

test('the Picks file history link opens its commit history on GitHub', () => {
  render(MANY_GAMES);

  const link = [...container.querySelectorAll('a')].find((a) => a.textContent.includes('history'));
  expect(link.getAttribute('href')).toBe('https://github.com/Danie1Le/NBA-Predict/commits/master/live/picks.csv');
});
