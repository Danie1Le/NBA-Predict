import { render } from '@testing-library/react';
import { LiveRecordHeadline } from './LiveRecord';
import summary from '../liveRecordFixture.json';

// The page's own states are tested whole in App.*.test.js; this covers the
// headline's one boundary: a single Scored Game.
test('after one Scored Game the headline says "1 Scored Game"', () => {
  const [version] = summary.model_versions;
  const oneGame = {
    ...version,
    scored_games: 1,
    correct: 1,
    accuracy: 1,
    home_baseline: { accuracy: 0, brier: 0.292681 },
  };
  const { container } = render(<LiveRecordHeadline summary={{ ...summary, model_versions: [oneGame] }} />);

  expect(container).toHaveTextContent(
    'Live Record: 100.0% on 1 Scored Game vs 0.0% for the Home Baseline',
  );
});
