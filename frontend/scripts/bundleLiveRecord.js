// Copies the committed Live Record summary (live/live_record.json, written by
// the daily run) into src/ so the build bundles it. The site never fetches it
// at runtime; a bot commit redeploys the site with the new summary.
//
// Before the daily run's first Picks the file doesn't exist yet. Then the
// bundle gets `null` and the Live Record section says when the record starts.

const fs = require('fs');
const path = require('path');

const source = path.resolve(__dirname, '..', '..', 'live', 'live_record.json');
const target = path.resolve(__dirname, '..', 'src', 'generated', 'liveRecord.json');

let summary = null;
if (fs.existsSync(source)) {
  // Parse so a malformed summary fails the build instead of shipping.
  summary = JSON.parse(fs.readFileSync(source, 'utf8'));
  console.log(`Bundling the Live Record summary from ${source}`);
} else {
  console.log(`No ${source} yet; the Live Record section will show its empty state.`);
}

fs.mkdirSync(path.dirname(target), { recursive: true });
fs.writeFileSync(target, `${JSON.stringify(summary)}\n`);
