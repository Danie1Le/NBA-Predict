import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';

// Before the first daily run, live/ doesn't exist and every published file
// bundles as null (scripts/bundleLiveFiles.js).
jest.mock('./generated/model.json', () => null, { virtual: true });
jest.mock('./generated/form.json', () => null, { virtual: true });
jest.mock('./generated/liveRecord.json', () => null, { virtual: true });

globalThis.IS_REACT_ACT_ENVIRONMENT = true;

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
