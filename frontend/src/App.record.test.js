import { render, screen } from '@testing-library/react';
import App from './App';

// The whole page on a hand-made Live Record summary: 15 of 23 Scored Games
// right (65.2%) against the Home Baseline's 12 of 23 (52.2%).
jest.mock('./generated/liveRecord.json', () => require('./liveRecordFixture.json'), { virtual: true });
jest.mock('./generated/model.json', () => null, { virtual: true });
jest.mock('./generated/form.json', () => null, { virtual: true });

test('the Live Record headline sits under the page title, before the first section', () => {
  render(<App />);

  const headline = screen.getByText((_, el) => el.tagName === 'P' && el.textContent.startsWith('Live Record:'));
  expect(headline).toHaveTextContent('Live Record: 65.2% on 23 Scored Games vs 52.2% for the Home Baseline');
  // It follows the title and comes before Tonight, so it's on the first screen.
  const title = screen.getByRole('heading', { level: 1 });
  const tonight = screen.getByRole('heading', { level: 2, name: 'Tonight' });
  expect(title.compareDocumentPosition(headline) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(headline.compareDocumentPosition(tonight) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
});
