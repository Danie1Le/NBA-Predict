import { finalScore, percent, pickedChance, pickTeams } from './picks';

const pick = { home_team: 'LAL', away_team: 'DEN', home_win_prob: 0.384 };

test("a Pick's chance is the picked team's, home or away", () => {
  expect(percent(pickedChance({ ...pick, picked_winner: 'DEN' }))).toBe('61.6%');
  expect(percent(pickedChance({ ...pick, picked_winner: 'LAL' }))).toBe('38.4%');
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
  expect(percent(pickedChance({ ...pick, home_win_prob: 0.5, picked_winner: 'LAL' }))).toBe('50.0%');
});

test('a Void or unscored Pick has no final score', () => {
  expect(finalScore({ result: null })).toBeNull();
  expect(finalScore({})).toBeNull();
});
