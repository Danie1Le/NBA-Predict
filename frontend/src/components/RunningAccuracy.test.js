import { render, screen } from '@testing-library/react';
import RunningAccuracy from './RunningAccuracy';

const point = (date, accuracy, baseline, games) => ({
  date,
  scored_games: games,
  accuracy,
  home_baseline_accuracy: baseline,
});

test('with no scored date it draws nothing', () => {
  const { container } = render(<RunningAccuracy points={[]} />);

  expect(container).toBeEmptyDOMElement();
});

test('with one scored date there is no line yet, and it says when one starts', () => {
  render(<RunningAccuracy points={[point('2026-12-02', 0.75, 0.625, 8)]} />);

  expect(screen.queryByRole('figure')).not.toBeInTheDocument();
  expect(screen.getByText('The running-accuracy line starts after a second scored date.')).toBeInTheDocument();
});

test('a range wider than 50 points steps in 20s, from 0% to 100%', () => {
  // After one game the model is 1 of 1 and the Home Baseline 0 of 1.
  render(<RunningAccuracy points={[point('2026-12-02', 1, 0, 1), point('2026-12-03', 0.5, 0.5, 2)]} />);

  const ticks = screen.getAllByText(/^\d+%$/).map((tick) => tick.textContent);
  expect(ticks).toEqual(['0%', '20%', '40%', '60%', '80%', '100%']);
});

test('series labels that would overlap are pushed apart', () => {
  // Both lines end at 50%.
  render(<RunningAccuracy points={[point('2026-12-02', 0.6, 0.4, 5), point('2026-12-09', 0.5, 0.5, 40)]} />);

  const top = (label) => parseFloat(screen.getByText(label).style.top);
  expect(Math.abs(top('Model') - top('Home Baseline'))).toBeGreaterThanOrEqual(12);
});

test('one summary names the date range, the latest accuracies and the Scored Games', () => {
  render(<RunningAccuracy points={[point('2026-12-02', 0.75, 0.625, 8), point('2026-12-09', 0.6, 0.5, 40)]} />);

  expect(screen.getByRole('img')).toHaveAccessibleName(
    'Running accuracy from Dec 2, 2026 to Dec 9, 2026: Model 60%, Home Baseline 50%, over 40 Scored Games.',
  );
});

test('with fewer than two scored dates there is no chart to describe', () => {
  const { rerender } = render(<RunningAccuracy points={[]} />);
  expect(screen.queryByRole('img')).not.toBeInTheDocument();

  rerender(<RunningAccuracy points={[point('2026-12-02', 0.75, 0.625, 8)]} />);
  expect(screen.queryByRole('img')).not.toBeInTheDocument();
});

test('the Home Baseline line is dashed and the Model line is solid, so they read apart without colour', () => {
  const { container } = render(<RunningAccuracy points={[point('2026-12-02', 0.75, 0.625, 8), point('2026-12-09', 0.6, 0.5, 40)]} />);

  const [model, baseline] = container.querySelectorAll('polyline');
  expect(model).not.toHaveAttribute('stroke-dasharray');
  expect(baseline).toHaveAttribute('stroke-dasharray', '6 4');
});
