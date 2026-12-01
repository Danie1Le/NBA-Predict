const fs = require('fs');
const path = require('path');

const html = fs.readFileSync(path.join(__dirname, '..', 'public', 'index.html'), 'utf8');

// The static site predicts in the browser from published files (#26), so the page itself
// must make no call to another origin.
test('index.html references no external origin', () => {
  expect(html.match(/https?:\/\/[^\s"']+/g) || []).toEqual([]);
});

test('the meta description describes the current site', () => {
  const description = html.match(/name="description"\s+content="([^"]*)"/)[1];
  expect(description).toMatch(/win probabilit/i);
  expect(description).toMatch(/before tip-off/i);
  expect(description).toMatch(/live record/i);
});
