import { render, screen } from '@testing-library/react';
import { Card } from './PageSection';

test('a Card is a div by default, keeps the card frame with added classes, and passes other props on', () => {
  render(<Card className="self-start" data-testid="card">Slate</Card>);

  const card = screen.getByTestId('card');
  expect(card.tagName).toBe('DIV');
  expect(card).toHaveClass('rounded-card', 'border', 'bg-surface', 'p-4', 'self-start');
  expect(card).toHaveTextContent('Slate');
});
