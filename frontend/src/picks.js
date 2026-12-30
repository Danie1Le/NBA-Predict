import { useState } from 'react';
import { findByAbbreviation, matchupColors } from './teams';

// Helpers for showing a Pick from the Live Record summary (shape in
// backend/liveRecord.py), shared by Tonight and the Record.

/** A Pick's away and home teams, with the colours its court and bar use. */
export const pickTeams = (pick) => {
  const awayTeam = findByAbbreviation(pick.away_team);
  const homeTeam = findByAbbreviation(pick.home_team);
  return { awayTeam, homeTeam, colors: matchupColors(awayTeam, homeTeam) };
};

/**
 * A probability or accuracy as a whole percentage, as the court shows it:
 * 0.623 -> '62%'. Every live figure on the page uses it (#49).
 */
export const percent = (value) => `${Math.round(value * 100)}%`;

/** A Pick's game, away team first: 'DEN at LAL'. */
export const gameName = (pick) => `${pick.away_team} at ${pick.home_team}`;

/** A count of Scored Games, singular for one: '1 Scored Game', '23 Scored Games'. */
export const scoredGames = (n) => `${n} Scored Game${n === 1 ? '' : 's'}`;

/** The chance the model gave the team it picked. */
export const pickedChance = (pick) =>
  pick.picked_winner === pick.home_team ? pick.home_win_prob : 1 - pick.home_win_prob;

/** A finished game's score, winner first: 'LAL 118–112'. Null for a Void or unscored Pick. */
export const finalScore = ({ result }) =>
  result == null
    ? null
    : `${result.winner} ${Math.max(result.home_points, result.away_points)}–${Math.min(result.home_points, result.away_points)}`;

const ET = 'America/New_York';

/** The US-Eastern date of a moment, as Slates are dated: '2026-12-05'. */
export const slateDate = (now) => now.toLocaleDateString('en-CA', { timeZone: ET });

/**
 * The hour the page says Picks publish from on the US-Eastern day of `now`, in
 * ET: '8am' in winter, '9am' in summer, from 13:00 UTC. The run itself is tried
 * hourly from 11:07 UTC (.github/workflows/daily-picks.yml); #63 replaces this copy.
 */
export const publishHour = (now) => {
  return new Date(`${slateDate(now)}T13:00:00Z`)
    .toLocaleTimeString('en-US', { timeZone: ET, hour: 'numeric' }).replace(/\s/g, '').toLowerCase();
};

/**
 * The Pick a list has chosen, the first non-void one until another is chosen
 * (the first of all if every Pick is void), and the function that chooses one
 * by its game: Tonight and the Record each keep one.
 */
export const useChosenPick = (picks) => {
  const [chosenId, setChosenId] = useState(null);
  const fallback = picks.find((pick) => !pick.void) ?? picks[0];
  return [picks.find((pick) => pick.game_id === chosenId) ?? fallback, (pick) => setChosenId(pick.game_id)];
};

/**
 * Tip-off in the viewer's time zone (or the one given, for tests), named, with
 * the local date only when it isn't the Slate's: '7:30 PM EST', 'Dec 6, 9:30 AM GMT+9'.
 */
export const tipOff = (pick, timeZone) => {
  const at = new Date(pick.tip_off_utc);
  const onSlateDate = at.toLocaleDateString('en-CA', { timeZone }) === pick.slate;
  return at.toLocaleString('en-US', {
    ...(onSlateDate ? {} : { month: 'short', day: 'numeric' }),
    hour: 'numeric',
    minute: '2-digit',
    timeZoneName: 'short',
    timeZone,
  });
};
