const fs = require('fs');
const path = require('path');
const BACKTEST = require('./backtest.json');

const readme = fs.readFileSync(path.join(__dirname, '..', '..', 'README.md'), 'utf8');

// The README's Backtest table, one array of cells per row, bold dropped.
const readmeBacktestRows = () => {
  const lines = readme.slice(readme.indexOf('| 2024-25 Backtest |')).split(/\r?\n/);
  const end = lines.findIndex((line) => !line.startsWith('|'));
  return lines
    .slice(2, end)
    .map((line) => line.split('|').slice(1, -1).map((cell) => cell.replace(/\*\*/g, '').trim()));
};

// How it's tested renders backtest.json; the README must show the same rows (#31).
test("the README's Backtest table matches backtest.json row for row", () => {
  expect(readmeBacktestRows()).toEqual(
    BACKTEST.map((row) => [
      expect.stringMatching(new RegExp(`^${row.model}`)),
      ...[row.accuracy, row.auc, row.logLoss].map((figure) => figure ?? '–'),
    ]),
  );
});
