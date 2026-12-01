import React from 'react';
import { formatDate } from '../formatDate';

// Every number here comes from the Live Record summary (live/live_record.json,
// shape in backend/liveRecord.py). This component only formats them.

const PICKS_HISTORY_URL = 'https://github.com/Danie1Le/NBA-Predict/commits/master/live/picks.csv';

const percent = (value) => `${(value * 100).toFixed(1)}%`;
const brier = (value) => value.toFixed(3);
const scoredGames = (n) => `${n} Scored Game${n === 1 ? '' : 's'}`;

const tipOffTime = (utc) =>
  `${new Date(utc).toLocaleTimeString('en-US', {
    hour: 'numeric',
    minute: '2-digit',
    timeZone: 'America/New_York',
  })} ET`;

const Stat = ({ label, value, note }) => (
  <div className="rounded-control bg-raised/60 p-3">
    <dt className="text-xs font-medium text-muted">{label}</dt>
    <dd className="mt-1 text-lg font-medium tabular-nums">{value}</dd>
    {note && <dd className="mt-0.5 text-xs text-muted">{note}</dd>}
  </div>
);

const VersionRecord = ({ record, homeBaselineProbability }) => {
  const scored = record.scored_games > 0;
  return (
    <div className="space-y-3">
      <p className="text-sm text-muted">
        <span className="font-medium text-ink">
          {scoredGames(record.scored_games)}
        </span>{' '}
        since {formatDate(record.start_date)}, as of {formatDate(record.as_of)}. Model Version{' '}
        <code title={record.model_version} className="rounded bg-raised px-1 py-0.5 text-xs">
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
        <p className="rounded-control bg-raised/60 p-3 text-sm text-muted">
          No Scored Games yet. Accuracy and Brier score appear once the first picked game is final.
        </p>
      )}
    </div>
  );
};

const Contributions = ({ items }) => (
  <ul className="mt-1 space-y-0.5 text-xs text-muted">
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
      <span className="text-muted">Void ({VOID_REASONS[pick.void_reason] ?? 'not played'})</span>
    );
  }
  else if (result) {
    outcome = (
      <span className={result.correct ? 'font-medium text-ink' : 'text-negative'}>
        {pick.away_team} {result.away_points}, {pick.home_team} {result.home_points}:{' '}
        {result.correct ? 'correct' : 'wrong'}
      </span>
    );
  }

  return (
    <li className="rounded-control bg-raised/60 p-3 text-sm">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3">
        <span className="font-medium">
          {pick.away_team} at {pick.home_team}
        </span>
        <span className="text-xs text-muted">
          {formatDate(pick.slate)}, tip-off {tipOffTime(pick.tip_off_utc)}
        </span>
      </div>
      <div className="mt-0.5 flex flex-wrap items-baseline justify-between gap-x-3">
        <span>
          Pick: {pick.picked_winner}{' '}
          <span className="text-muted">(home win {percent(pick.home_win_prob)})</span>
        </span>
        {outcome}
      </div>
      {pick.contributions?.length > 0 && <Contributions items={pick.contributions} />}
    </li>
  );
};

const PickList = ({ title, picks, empty }) => (
  <div>
    <h4 className="mb-2 text-sm font-medium text-muted">{title}</h4>
    {picks.length ? (
      <ul className="space-y-2">
        {picks.map((pick) => (
          <PickRow key={pick.game_id} pick={pick} />
        ))}
      </ul>
    ) : (
      <p className="text-sm text-muted">{empty}</p>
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
      className="space-y-4 rounded-card border border-border bg-surface p-4 sm:p-5"
    >
      <h3 id="live-record-heading" className="text-section font-medium">Live Record</h3>

      {records.length === 0 ? (
        <p className="text-sm text-muted">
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
              title={`Picks for ${formatDate(summary.as_of)}`}
              picks={summary.today}
              empty="No Picks for this Slate."
            />
            <PickList title="Recent scored Picks" picks={summary.recent} empty="No scored Picks yet." />
          </div>
          <p className="text-sm text-muted">
            Every Pick is committed before Tip-off and never edited.{' '}
            <a
              href={PICKS_HISTORY_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="font-medium text-ink underline underline-offset-2"
            >
              Check the Picks file's commit history on GitHub
            </a>
          </p>
        </>
      )}
    </section>
  );
};

/**
 * The Live Record in one line, for under the page title: the current Model
 * Version's accuracy against the Home Baseline's, straight from the summary.
 */
export const LiveRecordHeadline = ({ summary }) => {
  // Versions are listed oldest first, so the last one is making today's Picks.
  const versions = summary?.model_versions ?? [];
  const record = versions[versions.length - 1];
  let line = 'starts with the first published Picks.';
  if (record?.scored_games) {
    line = `${percent(record.accuracy)} on ${scoredGames(record.scored_games)} vs ${percent(record.home_baseline.accuracy)} for the Home Baseline`;
  } else if (record) {
    line = `no Scored Games yet. Picks began ${formatDate(record.start_date)}.`;
  }
  return (
    <p className="text-section">
      <span className="text-muted">Live Record:</span> {line}
    </p>
  );
};

export default LiveRecord;
