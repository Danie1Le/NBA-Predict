import React, { useId } from 'react';
import { formatDate } from '../formatDate';
import { finalScore, gameName, percent, pickedChance, scoredGames, useChosenPick } from '../picks';
import AccuracyByConfidence from './AccuracyByConfidence';
import { Card, Placeholder } from './PageSection';
import ResultMark from './ResultMark';
import RunningAccuracy from './RunningAccuracy';
import { PICKS_HISTORY_URL } from './TopBar';
import { PickWhyThisPick } from './WhyThisPick';

// Every number here comes from the Live Record summary (live/live_record.json,
// shape in backend/liveRecord.py). This component only formats them.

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
    <Card role="group" aria-labelledby={metaId} className="flex flex-col gap-4">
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
            ? `Home Baseline ${brier(baseline.brier)}, a fixed ${percent(homeBaselineProbability)} for home every game, the 2024-25 home-win rate set before Picks began`
            : NOT_YET}
        </Figure>
        <Figure label="Scored Games" valueClass="text-title" value={record.scored_games}>
          {scored && `${record.correct} right, `}since {formatDate(record.start_date)}
        </Figure>
      </dl>

      <RunningAccuracy points={record.running_accuracy} />

      {/* Absent from a summary made before the daily run counted it (#65). */}
      {scored && record.by_confidence && <AccuracyByConfidence bands={record.by_confidence} />}
    </Card>
  );
};

// How many games since Picks began had a Pick (#64). Nothing before a game is
// over, or in a summary made before the daily run counted them.
const Coverage = ({ coverage }) =>
  coverage ? (
    <p className="text-body text-muted">
      {coverage.with_pick} of {coverage.games} games had a Pick
      {coverage.not_counted > 0 && `, ${coverage.not_counted} of them not counted`}.
    </p>
  ) : null;

const RECENT_PICKS_ID = 'recent-picks';

// The latest Scored Games' Picks, newest first, each marked right or wrong.
// Choosing one shows its stored Contributions in Why this pick beside the table.
const RecentPicks = ({ picks }) => {
  const [chosen, choose] = useChosenPick(picks);
  if (!picks.length) return <Placeholder>No scored Picks yet.</Placeholder>;

  return (
    <div className="grid grid-cols-1 gap-3 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
      <Card className="self-start">
        {/* Focusable, so the latest-results link moves the keyboard and screen reader here (#66). */}
        <table id={RECENT_PICKS_ID} tabIndex={-1} className="w-full scroll-mt-8 text-left text-body">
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
            {picks.map((pick, i) => {
              const selected = pick === chosen;
              return (
                <React.Fragment key={pick.game_id}>
                  {/* A phone has no room for the Date column, so each Slate's date heads its rows. */}
                  {pick.slate !== picks[i - 1]?.slate && (
                    <tr className="border-t border-rule sm:hidden" /* taste-skill-ignore: a real table row rule */>
                      <td colSpan={4} className="pb-1 pt-3 text-small text-muted">{formatDate(pick.slate)}</td>
                    </tr>
                  )}
                  <tr className={`border-t border-rule ${selected ? 'bg-raised' : ''}`} /* taste-skill-ignore: a real table row rule */>
                    <td className="hidden pr-3 text-muted sm:table-cell">{formatDate(pick.slate)}</td>
                    <td className="pr-3">
                      <button
                        type="button"
                        aria-pressed={selected}
                        onClick={() => choose(pick)}
                        className="min-h-11 whitespace-nowrap font-medium underline-offset-2 hover:underline"
                      >
                        {gameName(pick)}
                      </button>
                    </td>
                    <td className="whitespace-nowrap pr-3 text-right">{pick.picked_winner} {percent(pickedChance(pick))}</td>
                    <td className="whitespace-nowrap pr-3 text-right">{finalScore(pick)}</td>
                    <td><ResultMark pick={pick} /></td>
                  </tr>
                </React.Fragment>
              );
            })}
          </tbody>
        </table>
      </Card>

      {/* Beside a long list, the explanation stays in view while the rows scroll. */}
      <div className="lg:sticky lg:top-4 lg:self-start">
        <PickWhyThisPick pick={chosen} />
      </div>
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
      {/* Read out, not shown: on screen it would repeat the Record heading just above. */}
      <h3 id="live-record-heading" className="sr-only">Live Record</h3>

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
          <Coverage coverage={summary.coverage} />
          <RecentPicks picks={summary.recent} />
          <p className="text-body text-muted">
            Every Pick is committed before Tip-off and never edited.{' '}
            <a
              href={PICKS_HISTORY_URL}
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

/**
 * The latest Slate's results in one line, for under the headline, linking to
 * its Picks in the Record: 'Dec 28, 2026: 3 of 4 right'. Only Scored Picks
 * count, and `recent` always holds the whole Slate (RECENT_PICKS in
 * backend/liveRecord.py). A run can come before the Slate's last game is over;
 * then it says "so far". Nothing before a Pick is scored.
 */
export const LatestResults = ({ summary }) => {
  if (!summary?.recent.length) return null;
  const { slate } = summary.recent[0];
  const scored = summary.recent.filter((pick) => pick.slate === slate);
  const right = scored.filter((pick) => pick.result.correct).length;
  const waiting = summary.today.some((pick) => pick.slate === slate && !pick.void && !pick.result);
  return (
    <p className="text-body">
      <a href={`#${RECENT_PICKS_ID}`} className="text-ink underline underline-offset-2">
        {formatDate(slate)}: {right} of {scored.length} right{waiting && ' so far'}
      </a>
    </p>
  );
};

export default LiveRecord;
