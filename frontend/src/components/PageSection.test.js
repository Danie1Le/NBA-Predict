import { render, screen } from '@testing-library/react';
import { Card } from './PageSection';

test('a Card is a div by default, keeps the card frame with added classes, and passes other props on', () => {
  render(<Card className="self-start" data-testid="card">Slate</Card>);

  const card = screen.getByTestId('card');
  expect(card.tagName).toBe('DIV');
  expect(card).toHaveClass('rounded-card', 'border', 'bg-surface', 'p-4', 'self-start');
  expect(card).toHaveTextContent('Slate');
});

test('a Card can render as a labelled section', () => {
  render(
    <Card as="section" aria-labelledby="why">
      <h3 id="why">Why this pick</h3>
    </Card>,
  );

  expect(screen.getByRole('region', { name: 'Why this pick' })).toHaveClass('rounded-card');
});
