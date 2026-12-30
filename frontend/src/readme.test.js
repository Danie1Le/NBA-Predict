import { readFileSync } from 'fs';
import { join } from 'path';
import BACKTEST from './backtest.json';

const readme = readFileSync(join(__dirname, '..', '..', 'README.md'), 'utf8');

// The README's Backtest table, one array of cells per row, bold dropped.
const readmeBacktestRows = () => {
  const lines = readme.slice(readme.indexOf('| 2024-25 Backtest |')).split(/\r?\n/);
  const end = lines.findIndex((line) => !line.startsWith('|'));
  return lines
    .slice(2, end)
    .map((line) => line.split('|').slice(1, -1).map((cell) => cell.replace(/\*\*/g, '').trim()));
};

// GitHub starts scheduled runs hours late or skips them, so no text may promise
// a fixed time or a Pick for every game (#63).
test('the README gives the hourly window and its delays, not a fixed publish time', () => {
  const text = readme.replace(/\s+/g, ' ');
  expect(text).toContain('at minute 7 of every hour from 11:07 to 03:07 UTC');
  expect(text).toContain('GitHub can start a scheduled run hours late or skip it');
  expect(text).not.toMatch(/every morning|13:00|15:30|\b[89]am|Pick for every game/);
});

// How it's tested renders backtest.json; the README must show the same rows (#31).
test("the README's Backtest table matches backtest.json row for row", () => {
  expect(readmeBacktestRows()).toEqual(
    BACKTEST.map((row) => [
      expect.stringMatching(new RegExp(`^${row.model}`)),
      ...[row.accuracy, row.auc, row.logLoss].map((figure) => figure ?? '–'),
    ]),
  );
});
