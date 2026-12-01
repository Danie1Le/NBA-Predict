import React from 'react';
import { formatDate } from '../formatDate';
import { finalScore, percent, pickedChance, pickTeams, tipOff, useChosenPick } from '../picks';
import { Placeholder } from './PageSection';
import PredictionResult, { Court } from './PredictionResult';
import ResultMark from './ResultMark';
import { PickWhyThisPick } from './WhyThisPick';

// Why a Void Pick was never scored, from the results file's STATUS (backend/liveRecord.py).
const VOID_LABELS = {
  postponed: 'Postponed',
  canceled: 'Canceled',
  forfeit: 'Forfeited',
  no_result: 'No result',
};

// Tip-off until the game starts, then its final score or why it never counted.
// No live scores: a result arrives with the next morning's daily run. Only a
// Pick the Live Record counts (scored) gets a right or wrong mark.
const Status = ({ pick, now }) => {
  if (pick.void) return `${VOID_LABELS[pick.void_reason] ?? 'Not played'} · not scored`;
  if (!pick.result) return now < new Date(pick.tip_off_utc) ? tipOff(pick) : 'Result after the next daily run';
  if (!pick.scored) return `Final · ${finalScore(pick)} · not counted`;
  return (
    <span className="inline-flex items-center gap-1">
      Final · {finalScore(pick)} <ResultMark pick={pick} />
    </span>
  );
};

// One game, a button that shows its court: two lines (teams and Pick, then
// status and court bar), and one line on a desktop, where the list beside the
// court is wide enough.
const PickRow = ({ pick, now, selected, onSelect }) => (
  <li>
    <button
      type="button"
      aria-pressed={selected}
      onClick={onSelect}
      className={`grid min-h-11 w-full grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1 rounded-control px-2 py-2 text-left
                  hover:bg-raised lg:grid-cols-[minmax(0,1fr)_7rem_minmax(0,1fr)_6rem] ${selected ? 'bg-raised' : ''}`}
    >
      <span className="truncate font-medium">{pick.away_team} at {pick.home_team}</span>
      <span className="text-right">{pick.picked_winner} {percent(pickedChance(pick))}</span>
      <span className="truncate text-muted"><Status pick={pick} now={now} /></span>
      <span aria-hidden="true" className="w-16 lg:w-full">
        <Court colors={pickTeams(pick).colors} homeWinProbability={pick.home_win_prob} slim />
      </span>
    </button>
  </li>
);

const ET = 'America/New_York';
const DAY = 24 * 60 * 60 * 1000;
// The playoffs' longest break, before the Finals, is about 10 days; a playoff
// Slate older than this was the season's last.
const OFFSEASON_AFTER_DAYS = 14;

// What Tonight says when the latest Slate isn't today's, judged by the
// viewer's clock against the summary (which is dated by its own data, not by
// the day it was made). Null when today's Picks are out. The page can't tell a
// day with no games from a late or failed run, so each line holds for both.
const noSlateLine = (summary, now) => {
  if (!summary?.as_of) return 'Picks begin with the first daily run.';
  const today = now.toLocaleDateString('en-CA', { timeZone: ET }); // 2026-12-05
  if (summary.as_of === today) return null;
  const playoffs = summary.today.length && summary.today.every((pick) => pick.season_type === 'playoffs');
  if (playoffs && Date.parse(today) - Date.parse(summary.as_of) > OFFSEASON_AFTER_DAYS * DAY) {
    return 'The season is over, so the Live Record above is final. Picks pause for the offseason.';
  }
  // The Daily Picks run starts at 13:00 UTC, 8am ET in winter and 9am in
  // summer, and retries at 15:30 (.github/workflows/daily-picks.yml). Runs start
  // late and the site redeploys after each, so only from 16:00 UTC is a
  // missing Slate called missing.
  const hour = new Date(`${today}T13:00:00Z`)
    .toLocaleTimeString('en-US', { timeZone: ET, hour: 'numeric' }).replace(/\s/g, '').toLowerCase();
  // shortcut: the next Slate's date isn't in the Picks or results, so a day
  // with no games names the next publish instead; add the date if the summary gains it.
  const publish = `Picks publish from ${hour} ET on game days.`;
  return now < new Date(`${today}T16:00:00Z`) ? publish : `No Picks published today. ${publish}`;
};

/**
 * The Tonight section: the latest Slate's Picks from the bundled Live Record
 * summary, one row per game, with a line saying why when that Slate isn't
 * today's. The chosen game (the first until another is chosen) shows its full
 * court and Why this pick.
 */
const Tonight = ({ summary }) => {
  const now = new Date();
  const line = noSlateLine(summary, now);
  const picks = summary?.today ?? [];
  const [chosen, choose] = useChosenPick(picks);
  if (!picks.length) return <Placeholder>{line}</Placeholder>;

  return (
    <>
      {line && <p className="text-body">{line}</p>}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
        <div className="self-start rounded-card border border-border bg-surface p-4 sm:p-5">
          <h3 id="tonight-slate" className="pb-2 text-section font-medium">Picks for {formatDate(summary.as_of)}</h3>
          <ul aria-labelledby="tonight-slate" className="-mx-2 text-body">
            {picks.map((pick) => (
              <PickRow
                key={pick.game_id}
                pick={pick}
                now={now}
                selected={pick === chosen}
                onSelect={() => choose(pick)}
              />
            ))}
          </ul>
        </div>

        <div className="flex flex-col gap-3">
          {/* The court sizes itself to its card's height from tablet width up (index.css). */}
          <div className="flex flex-col rounded-card border border-border bg-surface p-4 sm:p-5 md:h-[26rem]">
            <PredictionResult {...pickTeams(chosen)} homeWinProbability={chosen.home_win_prob} />
          </div>
          <PickWhyThisPick pick={chosen} />
        </div>
      </div>
    </>
  );
};

export default Tonight;
