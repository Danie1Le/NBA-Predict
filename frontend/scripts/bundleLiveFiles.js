// Copies the daily run's published files from live/ into src/generated/ so the
// build bundles them. The site never fetches anything at runtime; a bot commit
// redeploys the site with the new files (docs/adr/0005).
//
// - live_record.json: the Live Record summary
// - model.json and form.json: the frozen model and each team's form, which the
//   matchup tool predicts from (backend/browserFiles.py)
//
// Before the first daily run none of them exists. Then each bundles as `null`,
// and the page shows its empty states.

const fs = require('fs');
const path = require('path');

// live/ file -> src/generated/ file
const FILES = {
  'live_record.json': 'liveRecord.json',
  'model.json': 'model.json',
  'form.json': 'form.json',
};

const liveDir = path.resolve(__dirname, '..', '..', 'live');
const generatedDir = path.resolve(__dirname, '..', 'src', 'generated');
fs.mkdirSync(generatedDir, { recursive: true });

Object.entries(FILES).forEach(([name, target]) => {
  const source = path.join(liveDir, name);
  let data = null;
  if (fs.existsSync(source)) {
    // Parse so a malformed file fails the build instead of shipping.
    data = JSON.parse(fs.readFileSync(source, 'utf8'));
    console.log(`Bundling ${source}`);
  } else {
    console.log(`No ${source} yet; bundling null.`);
  }
  fs.writeFileSync(path.join(generatedDir, target), `${JSON.stringify(data)}\n`);
});
