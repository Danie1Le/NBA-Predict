import { render, screen, within } from '@testing-library/react';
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

const liveRecord = () => screen.getByRole('region', { name: 'Live Record' });
// A figure's label with its value and notes, as one run of text.
const figure = (label) => within(liveRecord()).getByText(label, { selector: 'dt' }).parentElement.textContent;

test('the Record shows each figure from the summary, each next to its Home Baseline', () => {
  render(<App />);

  expect(figure('Accuracy')).toBe(
    'Accuracy65.2%95% confidence interval 44.9%–81.2%Home Baseline 52.2%, always picking home',
  );
  expect(figure('Brier score')).toBe(
    'Brier score0.221Lower is better. Home Baseline 0.250, a fixed 54.1% for home every game, the 2024–25 home-win rate set before Picks began',
  );
  expect(figure('Scored Games')).toBe('Scored Games2315 right, since Dec 2, 2026');
  expect(liveRecord()).toHaveTextContent('Model Version 3f9a1c0e7b2d');
  expect(liveRecord()).toHaveTextContent('as of Dec 5, 2026');
});
