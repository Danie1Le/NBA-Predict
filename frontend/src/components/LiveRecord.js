import { Check, X } from 'lucide-react';
import React, { useId, useState } from 'react';
import { formatDate } from '../formatDate';
import { findByAbbreviation, matchupColors } from '../teams';
import { Placeholder } from './PageSection';
import RunningAccuracy from './RunningAccuracy';
import WhyThisPick from './WhyThisPick';

// Every number here comes from the Live Record summary (live/live_record.json,
// shape in backend/liveRecord.py). This component only formats them.

const PICKS_HISTORY_URL = 'https://github.com/Danie1Le/NBA-Predict/commits/master/live/picks.csv';

const percent = (value) => `${(value * 100).toFixed(1)}%`;
const brier = (value) => value.toFixed(3);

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

// The chance the model gave the team it picked.
const pickedChance = (pick) =>
  pick.picked_winner === pick.home_team ? pick.home_win_prob : 1 - pick.home_win_prob;

const finalScore = ({ result }) =>
  `${result.winner} ${Math.max(result.home_points, result.away_points)}–${Math.min(result.home_points, result.away_points)}`;

// The latest Scored Games' Picks, newest first, each marked right or wrong.
// Choosing one shows its stored Contributions in Why this pick beside the table.
const RecentPicks = ({ picks }) => {
  const [chosenId, setChosenId] = useState(null);
  if (!picks.length) return <Placeholder>No scored Picks yet.</Placeholder>;

  const chosen = picks.find((pick) => pick.game_id === chosenId) ?? picks[0];
  const awayTeam = findByAbbreviation(chosen.away_team);
  const homeTeam = findByAbbreviation(chosen.home_team);
  const chosenGame = `${chosen.away_team} at ${chosen.home_team}, ${formatDate(chosen.slate)}`;
  return (
    <div className="grid grid-cols-1 gap-3 md:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
      <div className="self-start rounded-card border border-border bg-surface p-4 sm:p-5">
        <table className="w-full text-left text-body">
          <caption className="pb-2 text-left text-section font-medium">Recent scored Picks</caption>
          <thead className="text-small text-muted">
            <tr>
              <th scope="col" className="hidden pr-3 font-normal sm:table-cell">Date</th>
              <th scope="col" className="pr-3 font-normal">Game</th>
              <th scope="col" className="pr-3 text-right font-normal">Pick</th>
              <th scope="col" className="pr-3 text-right font-normal">Final</th>
              <th scope="col" className="font-normal"><span className="sr-only">Result</span></th>
            </tr>
          </thead>
          <tbody>
            {picks.map((pick) => {
              const selected = pick === chosen;
              return (
                // Real table rows keep their rules. taste-skill-ignore
                <tr key={pick.game_id} className={`border-t border-rule ${selected ? 'bg-raised' : ''}`}>
                  <td className="hidden pr-3 text-muted sm:table-cell">{formatDate(pick.slate)}</td>
                  <td className="pr-3">
                    <button
                      type="button"
                      aria-pressed={selected}
                      onClick={() => setChosenId(pick.game_id)}
                      className="min-h-11 whitespace-nowrap font-medium underline-offset-2 hover:underline"
                    >
                      {pick.away_team} at {pick.home_team}
                    </button>
                  </td>
                  <td className="whitespace-nowrap pr-3 text-right">{pick.picked_winner} {percent(pickedChance(pick))}</td>
                  <td className="whitespace-nowrap pr-3 text-right">{finalScore(pick)}</td>
                  <td>
                    {/* Spec #18's check and cross, drawn as icons since the inspector fails text marks as emoji. */}
                    {pick.result.correct ? <Check aria-hidden="true" className="size-4" /> : <X aria-hidden="true" className="size-4" />}
                    <span className="sr-only">{pick.result.correct ? 'right' : 'wrong'}</span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <WhyThisPick
        contributions={chosen.contributions}
        awayTeam={awayTeam}
        homeTeam={homeTeam}
        colors={matchupColors(awayTeam, homeTeam)}
        // Contributions come from the inputs each Pick stored (ADR-0004); they are null
        // when no committed model file has the Pick's Model Version (backend/liveRecord.py).
        caption={
          chosen.contributions
            ? `${chosenGame}: from the inputs the Pick stored before Tip-off.`
            : `${chosenGame}. No Contributions: no committed model file has this Pick's Model Version.`
        }
      />
    </div>
  );
};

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
        <Placeholder>
          The Live Record starts with the first published Picks.
        </Placeholder>
      ) : (
        <>
          {records.map((record) => (
            <VersionRecord
              key={record.model_version}
              record={record}
              homeBaselineProbability={summary.home_baseline_probability}
            />
          ))}
          <RecentPicks picks={summary.recent} />
          <p className="text-body text-muted">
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
