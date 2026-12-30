import React from 'react';
import { formatDate } from '../formatDate';
import { finalScore, gameName, percent, pickedChance, pickTeams, slateDate, tipOff, useChosenPick } from '../picks';
import { Card, Placeholder } from './PageSection';
import PredictionResult, { Court, CourtLayout } from './PredictionResult';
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
// No live scores: a result arrives with the first daily run after the game. Only a
// Pick the Live Record counts (scored) gets a right or wrong mark. A summary
// written before Picks carried `scored` leaves it unknown until the next run (#49).
const Status = ({ pick, now }) => {
  const pending = 'Result after the next daily run';
  if (pick.void) return `${VOID_LABELS[pick.void_reason] ?? 'Not played'} · not scored`;
  if (!pick.result) return now < new Date(pick.tip_off_utc) ? tipOff(pick) : pending;
  if (pick.scored == null) return pending;
  if (!pick.scored) return `Final · ${finalScore(pick)} · not counted`;
  return (
    <span className="inline-flex items-center gap-1">
      Final · {finalScore(pick)} <ResultMark pick={pick} />
    </span>
  );
};

// One game, a button that shows its court, in two lines: teams and Pick, then
// status and court bar.
const PickRow = ({ pick, now, selected, onSelect }) => (
  <li>
    <button
      type="button"
      aria-pressed={selected}
      onClick={onSelect}
      className={`grid min-h-11 w-full grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1 rounded-control px-2 py-2 text-left
                  hover:bg-raised ${selected ? 'bg-raised' : ''}`}
    >
      <span className="truncate font-medium">{gameName(pick)}</span>
      <span className="text-right">{pick.picked_winner} {percent(pickedChance(pick))}</span>
      <span className="truncate text-muted"><Status pick={pick} now={now} /></span>
      <span aria-hidden="true" className="w-16">
        <Court colors={pickTeams(pick).colors} homeWinProbability={pick.home_win_prob} slim />
      </span>
    </button>
  </li>
);

const DAY = 24 * 60 * 60 * 1000;
// The playoffs' longest break, before the Finals, is about 10 days; a playoff
// Slate older than this was the season's last. The daily run stops recording its
// checks after as long (OFFSEASON_AFTER in backend/dailyRun.py).
const OFFSEASON_AFTER_DAYS = 14;

// What Tonight says when the latest Slate isn't today's, judged by the
// viewer's clock against the summary: as_of is its latest Slate, and checked is
// the last Slate a daily run looked at, with its number of games (#63). Null when
// today's Picks are out. Until today is checked the page can't tell a day with no
// games from a late or failed run, so that line holds for both. What a check
// found names its date, so it stays true in a tab left open overnight.
const noSlateLine = (summary, now) => {
  if (!summary?.as_of) return 'Picks begin with the first daily run.';
  const today = slateDate(now);
  if (summary.as_of === today) return null;
  if (summary.checked?.date === today) {
    return summary.checked.games
      ? `The ${formatDate(today)} Slate has no Picks. Picks are only published before Tip-off.`
      : `There are no games to pick on ${formatDate(today)}.`;
  }
  const playoffs = summary.today.length && summary.today.every((pick) => pick.season_type === 'playoffs');
  const newSeason = today >= `${summary.as_of.slice(0, 4)}-10-01`; // as season_of in backend/liveFiles.py
  if (playoffs && !newSeason && Date.parse(today) - Date.parse(summary.as_of) > OFFSEASON_AFTER_DAYS * DAY) {
    return 'The season is over, so the Live Record above is final. Picks pause for the offseason.';
  }
  return "Today's Picks aren't out yet, or there are no games today. The daily run can start hours late, so check back.";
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
      <CourtLayout
        first={
          <Card>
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
          </Card>
        }
        court={<PredictionResult {...pickTeams(chosen)} homeWinProbability={chosen.home_win_prob} />}
        why={<PickWhyThisPick pick={chosen} />}
      />
    </>
  );
};

export default Tonight;
