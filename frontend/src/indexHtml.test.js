const fs = require('fs');
const path = require('path');

const html = fs.readFileSync(path.join(__dirname, '..', 'public', 'index.html'), 'utf8');

const SITE = 'https://danie1le.github.io/NBA-Predict/';

// A link preview tag's content, by its property or name.
const tag = (key) => html.match(new RegExp(`<meta\\s+(?:property|name)="${key}"\\s+content="([^"]*)"`))?.[1];

// The static site predicts in the browser from published files (#26), so the page itself
// must make no call to another origin. Browsers never fetch the link preview's own addresses.
test('index.html references no external origin beyond its link preview tags', () => {
  const page = html.replace(/<meta\s+property="og:(url|image)"[^>]*>/g, '');
  expect(page.match(/https?:\/\/[^\s"']+/g) || []).toEqual([]);
});

test('a shared link previews with a title, a description and a large image', () => {
  expect(tag('og:title')).toMatch(/^Halfcourt/);
  expect(tag('og:url')).toBe(SITE);
  expect(tag('twitter:card')).toBe('summary_large_image');
  expect(tag('og:image:alt')).toBeTruthy();
});

// Previews are cached, so they hold no figure that changes, and no promise of
// a Pick for every game or at a set hour (#60).
test('the link preview claims only what stays true all season', () => {
  const text = `${tag('og:title')} ${tag('og:description')}`;
  expect(text).toMatch(/before Tip-off/);
  expect(text).not.toMatch(/\d|every|each|all games|daily|morning/i);
});

test('the preview image is a file the Pages workflow serves', () => {
  const repo = path.join(__dirname, '..', '..');
  const image = tag('og:image');
  expect(image.startsWith(`${SITE}media/`)).toBe(true);

  const file = `docs/media/${path.basename(image)}`;
  expect(fs.existsSync(path.join(repo, file))).toBe(true);
  const deploy = fs.readFileSync(path.join(repo, '.github', 'workflows', 'pages.yml'), 'utf8');
  expect(deploy.match(/cp (.*) frontend\/build\/media\//)[1].split(' ')).toContain(file);
});

test('the meta description describes the current site', () => {
  const description = html.match(/name="description"\s+content="([^"]*)"/)[1];
  expect(description).toMatch(/win probabilit/i);
  expect(description).toMatch(/before tip-off/i);
  expect(description).toMatch(/live record/i);
});
