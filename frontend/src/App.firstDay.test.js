import { render, screen } from '@testing-library/react';
import App from './App';

// The first morning: Picks are published but no game has finished, so the
// summary has a Model Version with zero Scored Games and no accuracy yet.
jest.mock('./generated/liveRecord.json', () => {
  const summary = require('./liveRecordFixture.json');
  const [version] = summary.model_versions;
  return {
    ...summary,
    as_of: '2026-12-02',
    model_versions: [{
      ...version,
      as_of: '2026-12-02',
      scored_games: 0,
      correct: 0,
      accuracy: null,
      accuracy_ci95: null,
      brier: null,
      home_baseline: { accuracy: null, brier: null },
      running_accuracy: [],
    }],
    recent: [],
  };
}, { virtual: true });
jest.mock('./generated/model.json', () => null, { virtual: true });
jest.mock('./generated/form.json', () => null, { virtual: true });

const headline = () =>
  screen.getByText((_, el) => el.tagName === 'P' && el.textContent.startsWith('Live Record:'));

test('with zero Scored Games the headline says so and gives the start date, with no percentages', () => {
  render(<App />);

  expect(headline()).toHaveTextContent('Live Record: no Scored Games yet. Picks began Dec 2, 2026.');
  expect(headline()).not.toHaveTextContent('%');
});
