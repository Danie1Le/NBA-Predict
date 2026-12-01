import { useState } from 'react';
import { findByAbbreviation, matchupColors } from './teams';

// How a Pick from the Live Record summary (shape in backend/liveRecord.py) is
// written on the page, shared by Tonight and the Record.

/** A Pick's away and home teams, with the colours its court and bar use. */
export const pickTeams = (pick) => {
  const awayTeam = findByAbbreviation(pick.away_team);
  const homeTeam = findByAbbreviation(pick.home_team);
  return { awayTeam, homeTeam, colors: matchupColors(awayTeam, homeTeam) };
};

/** A probability as a percentage with one decimal: 0.623 -> '62.3%'. */
export const percent = (value) => `${(value * 100).toFixed(1)}%`;

/** The chance the model gave the team it picked. */
export const pickedChance = (pick) =>
  pick.picked_winner === pick.home_team ? pick.home_win_prob : 1 - pick.home_win_prob;

/** A finished game's score, winner first: 'LAL 118–112'. Null for a Void or unscored Pick. */
export const finalScore = ({ result }) =>
  result == null
    ? null
    : `${result.winner} ${Math.max(result.home_points, result.away_points)}–${Math.min(result.home_points, result.away_points)}`;

/**
 * The Pick a list has chosen, the first until another is chosen, and the
 * function that chooses one by its game: Tonight and the Record each keep one.
 */
export const useChosenPick = (picks) => {
  const [chosenId, setChosenId] = useState(null);
  return [picks.find((pick) => pick.game_id === chosenId) ?? picks[0], (pick) => setChosenId(pick.game_id)];
};
