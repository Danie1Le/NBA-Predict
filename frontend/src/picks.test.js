import { finalScore, gameName, percent, pickedChance, pickTeams, publishHour, scoredGames, slateDate, tipOff } from './picks';

test('a Slate date is the US-Eastern date, which turns over at 05:00 UTC in winter', () => {
  expect(slateDate(new Date('2026-12-06T04:59:59Z'))).toBe('2026-12-05');
  expect(slateDate(new Date('2026-12-06T05:00:00Z'))).toBe('2026-12-06');
});

// 13:00 UTC is inside the hourly run window (App.tonightResults.test.js holds that to the cron).
test('the daily run publishes at 8am ET in standard time and 9am in daylight time', () => {
  expect(publishHour(new Date('2026-12-05T20:00:00Z'))).toBe('8am');
  expect(publishHour(new Date('2027-06-05T20:00:00Z'))).toBe('9am');
  // Clocks go forward at 2am ET on Mar 14, 2027, before that day's run.
  expect(publishHour(new Date('2027-03-13T12:00:00Z'))).toBe('8am');
  expect(publishHour(new Date('2027-03-14T12:00:00Z'))).toBe('9am');
});

test('a game is named away at home', () => {
  expect(gameName({ away_team: 'DEN', home_team: 'LAL' })).toBe('DEN at LAL');
});

test('Scored Games are counted in the singular only for one', () => {
  expect(scoredGames(0)).toBe('0 Scored Games');
  expect(scoredGames(1)).toBe('1 Scored Game');
  expect(scoredGames(23)).toBe('23 Scored Games');
});

const pick = { home_team: 'LAL', away_team: 'DEN', home_win_prob: 0.384 };

test("a Pick's chance is the picked team's, home or away", () => {
  expect(percent(pickedChance({ ...pick, picked_winner: 'DEN' }))).toBe('62%');
  expect(percent(pickedChance({ ...pick, picked_winner: 'LAL' }))).toBe('38%');
});

// One rule for every percentage on the page, the court's: whole numbers (#49).
test('a percentage is a whole number, rounded half up', () => {
  expect(percent(0.623)).toBe('62%');
  expect(percent(0.625)).toBe('63%');
  expect(percent(1)).toBe('100%');
  expect(percent(0)).toBe('0%');
});

test('a final score puts the winner and the higher score first, home or away', () => {
  expect(finalScore({ result: { home_points: 118, away_points: 112, winner: 'LAL' } })).toBe('LAL 118–112');
  expect(finalScore({ result: { home_points: 99, away_points: 104, winner: 'CHI' } })).toBe('CHI 104–99');
});

test("a Pick's teams come with their court colours, the home team in its primary", () => {
  const { awayTeam, homeTeam, colors } = pickTeams({ away_team: 'DEN', home_team: 'LAL' });
  expect(awayTeam.name).toBe('Denver Nuggets');
  expect(homeTeam.name).toBe('Los Angeles Lakers');
  expect(colors.home).toBe('#552583');
});

test('a Pick at exactly 0.5 goes to the home team, at 50%', () => {
  expect(percent(pickedChance({ ...pick, home_win_prob: 0.5, picked_winner: 'LAL' }))).toBe('50%');
});

test('a Void or unscored Pick has no final score', () => {
  expect(finalScore({ result: null })).toBeNull();
  expect(finalScore({})).toBeNull();
});

// A Slate's date is US Eastern; the viewer may be a day ahead of it.
test.each([
  ['America/New_York', '2026-12-05', '2026-12-06T00:30:00Z', '7:30 PM EST'],
  ['America/New_York', '2026-12-05', '2026-12-06T03:30:00Z', '10:30 PM EST'],
  ['Asia/Tokyo', '2026-12-05', '2026-12-06T00:30:00Z', 'Dec 6, 9:30 AM GMT+9'],
  ['Europe/London', '2026-12-05', '2026-12-06T03:30:00Z', 'Dec 6, 3:30 AM GMT'],
  // US clocks fall back at 2am ET on Nov 1, 2026 and spring forward on Mar 14, 2027.
  ['America/New_York', '2026-11-01', '2026-11-02T00:30:00Z', '7:30 PM EST'],
  ['America/New_York', '2027-03-14', '2027-03-14T23:30:00Z', '7:30 PM EDT'],
  ['Asia/Tokyo', '2027-03-14', '2027-03-14T23:30:00Z', 'Mar 15, 8:30 AM GMT+9'],
])('in %s, a Tip-off on the %s Slate at %s reads %s', (timeZone, slate, utc, shown) => {
  expect(tipOff({ slate, tip_off_utc: utc }, timeZone)).toBe(shown);
});
