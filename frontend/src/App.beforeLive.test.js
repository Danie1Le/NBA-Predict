import { render, screen, within } from '@testing-library/react';
import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';

// Before the first daily run, live/ doesn't exist and every published file
// bundles as null (scripts/bundleLiveFiles.js).
jest.mock('./generated/model.json', () => null, { virtual: true });
jest.mock('./generated/form.json', () => null, { virtual: true });
jest.mock('./generated/liveRecord.json', () => null, { virtual: true });

globalThis.IS_REACT_ACT_ENVIRONMENT = true;

afterEach(() => jest.useRealTimers());

test('before live/ exists the page renders, saying when the predictor, its Contributions and the Live Record start', () => {
  window.matchMedia = () => ({ matches: true });
  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  act(() => root.render(<App />));
  const text = container.textContent.replace(/\s+/g, ' ');

  expect(text).toContain('The predictor starts with the first daily run');
  expect(text).toContain('Contributions appear with the first daily run');
  expect(text).toContain('The Live Record starts with the first published Picks');
  expect(text).toContain('Live Record: starts with the first published Picks.');
  // No prediction yet: the Matchup shows no percentages (How it's tested's Backtest does).
  expect(container.querySelector('#matchup').textContent).not.toMatch(/\d%/);
  expect(container.querySelector('#away-team').value).toBe('1610612754'); // IND
  expect(container.querySelector('#home-team').value).toBe('1610612760'); // OKC

  act(() => root.unmount());
  container.remove();
});

// Morning or afternoon, a game day or not: with no summary the page knows
// nothing about today, so it only says when Picks begin.
test.each(['2026-12-01T12:00:00Z', '2026-12-01T18:00:00Z'])(
  'before the first Picks, Tonight says they begin with the first daily run, with no Slate to show (%s)',
  (time) => {
    jest.useFakeTimers().setSystemTime(new Date(time));
    render(<App />);
    const tonight = screen.getByRole('region', { name: 'Tonight' });

    expect(tonight).toHaveTextContent('Picks begin with the first daily run.');
    expect(tonight).not.toHaveTextContent(/No games|published today|publish from/);
    expect(within(tonight).queryByRole('list')).not.toBeInTheDocument();
  },
);
