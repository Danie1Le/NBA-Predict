import { render, screen, within } from '@testing-library/react';
import App from './App';

// The Live Record after a Model Version change: the fixture's version, then a
// newer one with its own figures (3 of 4 right, 75% against 50%).
jest.mock(
  './generated/liveRecord.json',
  () => {
    const summary = JSON.parse(JSON.stringify(require('./liveRecordFixture.json')));
    summary.as_of = '2026-12-09';
    summary.model_versions.push({
      ...summary.model_versions[0],
      model_version: '9c1d5e7a2b4f6081a3c5e7f9b1d3a5c7e9f1b3d5a7c9e1f3b5d7a9c1e3f5b7d9',
      start_date: '2026-12-06',
      as_of: '2026-12-09',
      scored_games: 4,
      correct: 3,
      accuracy: 0.75,
      accuracy_ci95: [0.3006, 0.9544],
      brier: 0.19,
      home_baseline: { accuracy: 0.5, brier: 0.25 },
      by_confidence: [
        { confidence: 'High', scored_games: 0, correct: 0 },
        { confidence: 'Medium', scored_games: 3, correct: 2 },
        { confidence: 'Low', scored_games: 1, correct: 1 },
      ],
    });
    return summary;
  },
  { virtual: true },
);
jest.mock('./generated/model.json', () => null, { virtual: true });
jest.mock('./generated/form.json', () => null, { virtual: true });

test('each Model Version has its own named card of figures, oldest first', () => {
  render(<App />);

  const groups = within(screen.getByRole('region', { name: 'Live Record' })).getAllByRole('group');
  expect(groups).toHaveLength(2);
  const [first, second] = groups;

  expect(first).toHaveAccessibleName(/^Model Version 3f9a1c0e7b2d\s*, as of Dec 5, 2026$/);
  expect(first).toHaveTextContent('65%');
  expect(first).toHaveTextContent('15 right, since Dec 2, 2026');
  expect(first).not.toHaveTextContent('75%');

  expect(second).toHaveAccessibleName(/^Model Version 9c1d5e7a2b4f\s*, as of Dec 9, 2026$/);
  expect(second).toHaveTextContent('75%');
  expect(second).toHaveTextContent('3 right, since Dec 6, 2026');
  expect(second).not.toHaveTextContent('65%');
});

test('each Model Version has its own accuracy by confidence, beside the same Backtest', () => {
  render(<App />);

  const [first, second] = screen.getAllByRole('table', { name: 'Accuracy by confidence' });
  const row = (table, name) => within(table).getByRole('row', { name: new RegExp(`^${name}`) }).textContent;
  expect(row(first, 'Clear favorites')).toBe('Clear favorites80% (8 of 10)74% (317 of 427)');
  expect(row(second, 'Clear favorites')).toBe('Clear favorites0 Scored Games74% (317 of 427)');
  expect(row(second, 'Favors')).toBe('Favors67% (2 of 3)61% (107 of 176)');
});

test('the headline reports the latest Model Version only', () => {
  render(<App />);

  const headline = screen.getByText((_, el) => el.tagName === 'P' && el.textContent.startsWith('Live Record:'));
  expect(headline).toHaveTextContent('Live Record: 75% on 4 Scored Games vs 50% for the Home Baseline');
});
