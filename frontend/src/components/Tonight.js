import React from 'react';
import { formatDate } from '../formatDate';
import { finalScore, percent, pickedChance } from '../picks';
import { findByAbbreviation, matchupColors } from '../teams';
import { Placeholder } from './PageSection';
import { Court } from './PredictionResult';
import ResultMark from './ResultMark';

// Why a Void Pick was never scored, from the results file's STATUS (backend/liveRecord.py).
const VOID_LABELS = {
  postponed: 'Postponed',
  canceled: 'Canceled',
  forfeit: 'Forfeited',
  no_result: 'No result',
};

// Tip-off in the viewer's own time zone, named: '7:30 PM EST'.
const tipOff = (utc) =>
  new Date(utc).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit', timeZoneName: 'short' });

// Tip-off until the game is over, then its final score or why it never counted.
// No live scores: a result arrives with the next morning's scoring run. Only a
// Pick the Live Record counts (scored) gets a right or wrong mark.
const Status = ({ pick }) => {
  if (pick.void) return `${VOID_LABELS[pick.void_reason] ?? 'Not played'} · not scored`;
  if (!pick.result) return tipOff(pick.tip_off_utc);
  if (!pick.scored) return `Final · ${finalScore(pick)} · not counted (published after Tip-off)`;
  return (
    <span className="inline-flex items-center gap-1">
      Final · {finalScore(pick)} <ResultMark pick={pick} />
    </span>
  );
};

// One game: two lines on a phone (teams and Pick, then status and court bar), one line wider up.
const PickRow = ({ pick }) => {
  const away = findByAbbreviation(pick.away_team);
  const home = findByAbbreviation(pick.home_team);
  return (
    <li className="grid min-h-11 grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1 py-2 sm:grid-cols-[minmax(0,1fr)_7rem_minmax(0,1fr)_6rem]">
      <span className="truncate font-medium">{pick.away_team} at {pick.home_team}</span>
      <span className="text-right">{pick.picked_winner} {percent(pickedChance(pick))}</span>
      <span className="truncate text-muted"><Status pick={pick} /></span>
      <span aria-hidden="true" className="w-16 sm:w-full">
        <Court colors={matchupColors(away, home)} homeWinProbability={pick.home_win_prob} slim />
      </span>
    </li>
  );
};

/** The Tonight section: the latest Slate's Picks from the bundled Live Record summary, one row per game. */
const Tonight = ({ summary }) => {
  const picks = summary?.today ?? [];
  if (!picks.length) return <Placeholder>Tonight's Picks, each published before Tip-off, will be listed here.</Placeholder>;
  return (
    <div className="rounded-card border border-border bg-surface p-4 sm:p-5">
      <h3 id="tonight-slate" className="text-section font-medium">Picks for {formatDate(summary.as_of)}</h3>
      <ul aria-labelledby="tonight-slate" className="text-body">
        {picks.map((pick) => <PickRow key={pick.game_id} pick={pick} />)}
      </ul>
    </div>
  );
};

export default Tonight;
