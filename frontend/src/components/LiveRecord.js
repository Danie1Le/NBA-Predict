import React, { useId } from 'react';
import { formatDate } from '../formatDate';
import RunningAccuracy from './RunningAccuracy';

// Every number here comes from the Live Record summary (live/live_record.json,
// shape in backend/liveRecord.py). This component only formats them.

const PICKS_HISTORY_URL = 'https://github.com/Danie1Le/NBA-Predict/commits/master/live/picks.csv';

const percent = (value) => `${(value * 100).toFixed(1)}%`;
const brier = (value) => value.toFixed(3);

const tipOffTime = (utc) =>
  `${new Date(utc).toLocaleTimeString('en-US', {
    hour: 'numeric',
    minute: '2-digit',
    timeZone: 'America/New_York',
  })} ET`;

// One cell of the figures strip. A missing value is a grey dash at label size.
const Figure = ({ label, value, valueClass, children }) => (
  <div className="flex flex-col gap-1 p-4">
    <dt className="text-body text-muted">{label}</dt>
    <dd className={value == null ? 'text-body text-muted' : valueClass}>{value ?? '–'}</dd>
    <dd className="text-small text-muted">{children}</dd>
  </div>
);

const NOT_YET = 'Appears once the first picked game is final';

const VersionRecord = ({ record, homeBaselineProbability }) => {
  const scored = record.scored_games > 0;
  const { accuracy_ci95: ci, home_baseline: baseline } = record;
  const metaId = useId();
  // Named by its meta line so several Model Versions' cards can be told apart.
  return (
    <div role="group" aria-labelledby={metaId} className="flex flex-col gap-4 rounded-card border border-border bg-surface p-4 sm:p-5">
      <p id={metaId} className="text-small text-muted">
        Model Version <code title={record.model_version}>{record.model_version.slice(0, 12)}</code>, as of{' '}
        {formatDate(record.as_of)}
      </p>

      {/* Accuracy is the answer figure, so it leads at 30px; the others sit at 24px. */}
      <dl className="-mx-4 grid grid-cols-1 divide-y divide-border border-y border-border sm:-mx-5 sm:grid-cols-3 sm:divide-x sm:divide-y-0" /* One container split by 1px dividers: the app style's figures strip. taste-skill-ignore */>
        <Figure label="Accuracy" valueClass="text-figure" value={scored ? percent(record.accuracy) : null}>
          {scored ? (
            <>
              95% confidence interval {percent(ci[0])}–{percent(ci[1])}
              <br />
              Home Baseline {percent(baseline.accuracy)}, always picking home
            </>
          ) : NOT_YET}
        </Figure>
        <Figure label="Brier score" valueClass="text-title" value={scored ? brier(record.brier) : null}>
          Lower is better.{' '}
          {scored
            ? `Home Baseline ${brier(baseline.brier)}, a fixed ${percent(homeBaselineProbability)} for home every game, the 2024–25 home-win rate set before Picks began`
            : NOT_YET}
        </Figure>
        <Figure label="Scored Games" valueClass="text-title" value={record.scored_games}>
          {scored && `${record.correct} right, `}since {formatDate(record.start_date)}
        </Figure>
      </dl>

      <RunningAccuracy points={record.running_accuracy} />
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
      className="flex flex-col gap-3"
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
    const games = `${record.scored_games} Scored Game${record.scored_games === 1 ? '' : 's'}`;
    line = `${percent(record.accuracy)} on ${games} vs ${percent(record.home_baseline.accuracy)} for the Home Baseline`;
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
