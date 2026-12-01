import React from 'react';

// Every number here comes from the Live Record summary (live/live_record.json,
// shape in backend/liveRecord.py). This component only formats them.

const PICKS_HISTORY_URL = 'https://github.com/Danie1Le/NBA-Predict/commits/master/live/picks.csv';

const percent = (value) => `${(value * 100).toFixed(1)}%`;
const brier = (value) => value.toFixed(3);

/** An ISO date as 'Dec 2, 2026'. */
export const slateDate = (isoDate) =>
  new Date(`${isoDate}T00:00:00Z`).toLocaleDateString('en-US', {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
    timeZone: 'UTC',
  });

const tipOffTime = (utc) =>
  `${new Date(utc).toLocaleTimeString('en-US', {
    hour: 'numeric',
    minute: '2-digit',
    timeZone: 'America/New_York',
  })} ET`;

const Stat = ({ label, value, note }) => (
  <div className="rounded-xl bg-fill/60 p-3">
    <dt className="text-xs font-medium uppercase tracking-wide text-label-2">{label}</dt>
    <dd className="mt-1 text-lg font-semibold tabular-nums">{value}</dd>
    {note && <dd className="mt-0.5 text-xs text-label-2">{note}</dd>}
  </div>
);

const VersionRecord = ({ record, homeBaselineProbability }) => {
  const scored = record.scored_games > 0;
  return (
    <div className="space-y-3">
      <p className="text-sm text-label-2">
        <span className="font-semibold text-label">
          {record.scored_games} Scored Game{record.scored_games === 1 ? '' : 's'}
        </span>{' '}
        since {slateDate(record.start_date)}, as of {slateDate(record.as_of)}. Model Version{' '}
        <code title={record.model_version} className="rounded bg-fill px-1 py-0.5 text-xs">
          {record.model_version.slice(0, 12)}
        </code>
      </p>

      {scored ? (
        <dl className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          <Stat
            label="Accuracy"
            value={`${percent(record.accuracy)} (${record.correct} of ${record.scored_games})`}
            note={`95% confidence interval ${percent(record.accuracy_ci95[0])}–${percent(record.accuracy_ci95[1])}`}
          />
          <Stat
            label="Home Baseline accuracy"
            value={percent(record.home_baseline.accuracy)}
            note="Always picks the home team"
          />
          <Stat label="Brier score" value={brier(record.brier)} note="Lower is better" />
          <Stat
            label="Home Baseline Brier"
            value={brier(record.home_baseline.brier)}
            note={`Gives the home team ${percent(homeBaselineProbability)} every game. Lower is better`}
          />
        </dl>
      ) : (
        <p className="rounded-xl bg-fill/60 p-3 text-sm text-label-2">
          No Scored Games yet. Accuracy and Brier score appear once the first picked game is final.
        </p>
      )}
    </div>
  );
};

const Contributions = ({ items }) => (
  <ul className="mt-1 space-y-0.5 text-xs text-label-2">
    {items.map((item) => (
      <li key={item.feature} className="flex justify-between gap-3">
        <span className="truncate">{item.feature}</span>
        <span className="shrink-0 tabular-nums">
          {item.contribution >= 0 ? '+' : '−'}
          {Math.abs(item.contribution).toFixed(2)} toward {item.team}
        </span>
      </li>
    ))}
  </ul>
);

// Why a Void Pick is never scored, from the results file's STATUS.
const VOID_REASONS = {
  postponed: 'postponed',
  canceled: 'canceled',
  forfeit: 'forfeit',
  no_result: 'no result',
};

const PickRow = ({ pick }) => {
  const { result } = pick;
  let outcome = null;
  if (pick.void) {
    outcome = (
      <span className="text-label-2">Void ({VOID_REASONS[pick.void_reason] ?? 'not played'})</span>
    );
  }
  else if (result) {
    outcome = (
      <span className={result.correct ? 'font-medium text-tint' : 'text-danger'}>
        {pick.away_team} {result.away_points}, {pick.home_team} {result.home_points}:{' '}
        {result.correct ? 'correct' : 'wrong'}
      </span>
    );
  }

  return (
    <li className="rounded-xl bg-fill/60 p-3 text-sm">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3">
        <span className="font-semibold">
          {pick.away_team} at {pick.home_team}
        </span>
        <span className="text-xs text-label-2">
          {slateDate(pick.slate)}, tip-off {tipOffTime(pick.tip_off_utc)}
        </span>
      </div>
      <div className="mt-0.5 flex flex-wrap items-baseline justify-between gap-x-3">
        <span>
          Pick: {pick.picked_winner}{' '}
          <span className="text-label-2">(home win {percent(pick.home_win_prob)})</span>
        </span>
        {outcome}
      </div>
      {pick.contributions?.length > 0 && <Contributions items={pick.contributions} />}
    </li>
  );
};

const PickList = ({ title, picks, empty }) => (
  <div>
    <h3 className="mb-2 text-sm font-semibold uppercase tracking-wide text-label-2">{title}</h3>
    {picks.length ? (
      <ul className="space-y-2">
        {picks.map((pick) => (
          <PickRow key={pick.game_id} pick={pick} />
        ))}
      </ul>
    ) : (
      <p className="text-sm text-label-2">{empty}</p>
    )}
  </div>
);

// The site's Live Record section, from the bundled summary; an empty state before the first Picks.
const LiveRecord = ({ summary }) => {
  const records = summary?.model_versions ?? [];
  return (
    <section
      id="live-record"
      aria-labelledby="live-record-heading"
      className="space-y-4 rounded-2xl bg-surface p-4 shadow-sm ring-1 ring-separator sm:p-5"
    >
      <h2 id="live-record-heading" className="text-xl font-bold tracking-tight">Live Record</h2>

      {records.length === 0 ? (
        <p className="text-sm text-label-2">
          The Live Record starts with the first published Picks.
        </p>
      ) : (
        <>
          {records.map((record) => (
            <VersionRecord
              key={record.model_version}
              record={record}
              homeBaselineProbability={summary.home_baseline_probability}
            />
          ))}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <PickList
              title={`Picks for ${slateDate(summary.as_of)}`}
              picks={summary.today}
              empty="No Picks for this Slate."
            />
            <PickList title="Recent scored Picks" picks={summary.recent} empty="No scored Picks yet." />
          </div>
          <p className="border-t border-separator pt-3 text-sm text-label-2">
            Every Pick is committed before Tip-off and never edited.{' '}
            <a
              href={PICKS_HISTORY_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="font-medium text-tint underline-offset-2 hover:underline"
            >
              Check the Picks file's commit history on GitHub
            </a>
          </p>
        </>
      )}
    </section>
  );
};

export default LiveRecord;
