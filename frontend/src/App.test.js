import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import fixture from './matchupParity.json';
import App from './App';
import { TEAMS } from './teams';

// The whole page on published files: the parity fixture's model and its full
// 2026-11-28 form (written by `cd backend && python browserFiles.py`).
jest.mock('./generated/model.json', () => require('./matchupParity.json').model, { virtual: true });
jest.mock('./generated/form.json', () => require('./matchupParity.json').forms['2026-11-28'], { virtual: true });
jest.mock('./generated/liveRecord.json', () => null, { virtual: true });

globalThis.IS_REACT_ACT_ENVIRONMENT = true;

const FORM = fixture.forms['2026-11-28'];
// Two matchups the Python frozen model predicted: its strongest home favorite,
// then its strongest road favorite among four other teams.
const CASES = fixture.cases
  .filter((c) => c.form === '2026-11-28')
  .sort((a, b) => b.home_win_prob - a.home_win_prob);
const first = CASES[0];
const second = [...CASES].reverse().find((c) => ![c.home, c.away].some((t) => [first.home, first.away].includes(t)));
const abbreviation = (id) => TEAMS.find((team) => team.id === Number(id)).abbreviation;

let container;
let root;

beforeEach(() => {
  // jsdom has no matchMedia; reduced motion skips the count-up animation.
  window.matchMedia = () => ({ matches: true });
  global.fetch = jest.fn();
  jest.spyOn(XMLHttpRequest.prototype, 'open');
  window.history.replaceState(null, '', `/?away=${abbreviation(first.away)}&home=${abbreviation(first.home)}`);
  container = document.createElement('div');
  document.body.appendChild(container);
  root = createRoot(container);
  act(() => root.render(<App />));
});

afterEach(() => {
  act(() => root.unmount());
  container.remove();
  jest.restoreAllMocks();
});

const text = () => container.textContent.replace(/\s+/g, ' ');
const pct = (p) => `${Math.round(p * 100)}%`;

const chooseTeam = (id, teamId) => {
  const select = container.querySelector(`#${id}`);
  act(() => {
    select.value = String(teamId);
    select.dispatchEvent(new Event('change', { bubbles: true }));
  });
};

test('choosing teams shows the frozen model\'s prediction with no network request', () => {
  expect(text()).toContain(pct(first.home_win_prob));
  expect(text()).toContain(pct(1 - first.home_win_prob));

  chooseTeam('away-team', second.away);
  chooseTeam('home-team', second.home);

  expect(text()).toContain(pct(second.home_win_prob));
  expect(text()).toContain(pct(1 - second.home_win_prob));
  expect(text()).toMatch(/The model (makes|favors|sees)/);
  expect(window.location.search).toBe(`?away=${abbreviation(second.away)}&home=${abbreviation(second.home)}`);
  expect(global.fetch).not.toHaveBeenCalled();
  expect(XMLHttpRequest.prototype.open).not.toHaveBeenCalled();
});

test('team stats render from the published form', () => {
  const stats = (id) => FORM.teams[id].stats;
  const record = (s) => `${s.season_wins}–${s.season_games - s.season_wins}`;

  expect(text()).toContain('2026–27 season, through Nov 28, 2026.');
  expect(text()).toContain(record(stats(first.away)));
  expect(text()).toContain(record(stats(first.home)));
  expect(text()).toContain(stats(first.home).season_pts.toFixed(1));
});
