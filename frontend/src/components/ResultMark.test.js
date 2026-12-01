import { render, screen } from '@testing-library/react';
import ResultMark from './ResultMark';

const scored = (correct) => ({ void: false, scored: true, result: { home_points: 118, away_points: 112, winner: 'LAL', correct } });

test('a Scored Game is marked right or wrong', () => {
  const { container, rerender } = render(<ResultMark pick={scored(true)} />);
  expect(screen.getByText('right')).toBeInTheDocument();
  expect(container.querySelectorAll('svg')).toHaveLength(1);

  rerender(<ResultMark pick={scored(false)} />);
  expect(screen.getByText('wrong')).toBeInTheDocument();
  expect(container.querySelectorAll('svg')).toHaveLength(1);
});

test.each([
  ['a Void Pick', { void: true, void_reason: 'postponed', result: null }],
  ['a Void Pick that somehow carries a result', { ...scored(false), void: true }],
  ['an unscored Pick', { void: false, scored: false, result: null }],
  ['a final Pick the Live Record does not count', { ...scored(true), scored: false }],
  ['a final Pick with no scored flag', { void: false, result: scored(true).result }],
  ['a Pick with no result field', { void: false }],
  ['a result with no correctness', { void: false, scored: true, result: { home_points: 118, away_points: 112, winner: 'LAL' } }],
])('%s gets no mark', (_, pick) => {
  const { container } = render(<ResultMark pick={pick} />);
  expect(container).toBeEmptyDOMElement();
});
