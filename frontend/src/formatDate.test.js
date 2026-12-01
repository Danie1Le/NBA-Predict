import { formatDate } from './formatDate';

test('a calendar date reads as month, day and year', () => {
  expect(formatDate('2026-12-02')).toBe('Dec 2, 2026');
  expect(formatDate('2027-01-31')).toBe('Jan 31, 2027');
});
