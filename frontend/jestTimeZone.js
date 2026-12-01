// Jest global setup: every test runs as a viewer in US Central time, so Tip-off
// times "in the viewer's local time" read the same on any machine and in CI.
module.exports = () => {
  process.env.TZ = 'America/Chicago';
};
