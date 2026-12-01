import React from 'react';
import { SOURCE_URL } from './TopBar';

// The 2024-25 Backtest, as published in the README. It's bundled with the
// page, so this section is static: no runtime data and no network calls.
const BACKTEST = [
  {
    model: 'Shipped model',
    detail: 'Logistic regression, 12 features. It makes the Picks.',
    accuracy: '66.6%',
    auc: '0.721',
    logLoss: '0.613',
    shipped: true,
  },
  {
    model: 'Elo rating alone',
    detail: 'The two teams’ Elo ratings and nothing else.',
    accuracy: '66.1%',
    auc: '0.717',
    logLoss: '0.615',
  },
  { model: 'Home Baseline', detail: 'Always pick the home team.', accuracy: '54.1%', auc: null, logLoss: null },
];

// A value the row doesn't have is a grey dash, never a zero.
const Figure = ({ value }) => (value === null ? <span className="text-muted">–</span> : value);

const TextLink = ({ href, children }) => (
  <a href={href} className="text-ink underline underline-offset-2">
    {children}
  </a>
);

// One titled card of the section, labelled by its heading. Its text is in
// full ink at body size, on desktop and phone alike.
const Part = ({ id, title, className = '', children }) => (
  <section aria-labelledby={id} className={`rounded-card border border-border bg-surface p-4 sm:p-5 ${className}`}>
    <h3 id={id} className="text-section font-medium">
      {title}
    </h3>
    <div className="mt-1 space-y-3 text-body text-ink">{children}</div>
  </section>
);

const numberCell = 'py-2.5 pl-3 text-right align-top';

const Backtest = () => (
  <Part id="backtest-heading" title="2024-25 Backtest" className="lg:col-span-2">
    <p className="max-w-prose">
      The 2024-25 season replayed in date order. The season is split into six blocks and every Prediction comes from a
      model trained only on games played before it.
    </p>
    <table aria-labelledby="backtest-heading" className="w-full text-left">
      <thead>
        <tr className="border-b border-border" /* taste-skill-ignore: a real table's header rule */>
          <th scope="col" className="py-2 pr-3 font-medium">
            2024-25 Backtest
          </th>
          <th scope="col" className="py-2 pl-3 text-right font-medium">
            Accuracy
          </th>
          <th scope="col" className="py-2 pl-3 text-right font-medium">
            AUC
          </th>
          <th scope="col" className="py-2 pl-3 text-right font-medium">
            Log loss
          </th>
        </tr>
      </thead>
      <tbody>
        {BACKTEST.map((row) => (
          <tr key={row.model} className="border-b border-rule last:border-0" /* taste-skill-ignore: a real table row rule */>
            <th scope="row" className="py-2.5 pr-3 align-top font-normal">
              <span className={row.shipped ? 'font-medium' : undefined}>{row.model}</span>
              <span className="block">{row.detail}</span>
            </th>
            <td className={`${numberCell} ${row.shipped ? 'font-medium' : ''}`}>
              <Figure value={row.accuracy} />
            </td>
            <td className={numberCell}>
              <Figure value={row.auc} />
            </td>
            <td className={numberCell}>
              <Figure value={row.logLoss} />
            </td>
          </tr>
        ))}
      </tbody>
    </table>
    <p className="max-w-prose">
      On its high-confidence calls, 55% of games, the shipped model was right 74% of the time. Reproduce the table by
      running evaluate.py in the backend folder of the <TextLink href={SOURCE_URL}>Source on GitHub</TextLink>.
    </p>
  </Part>
);

// The proof, inline: the Backtest, how to audit the Picks, and the model's
// blind spots. It replaces the old "How it works" popup.
const HowItsTested = () => (
  <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
    <Backtest />

    <Part id="timestamps-heading" title="How Picks are timestamped">
      <p>
        Every morning at 8am ET a scheduled GitHub Action makes a Pick for each game on the Slate and commits it to
        the repo. A Pick counts toward the Live Record only if the commit that added it reached GitHub before its
        Tip-off. Picks are only ever appended, never edited or deleted: a check in CI and in the bot's own job fails
        on any change to an existing row, and the main branch can't be force-pushed.
      </p>
      <p>To check a Pick yourself:</p>
      <ol className="list-decimal space-y-1 pl-5">
        <li>
          Find the commit that added it in the <TextLink href={`${SOURCE_URL}/commits/master`}>git history</TextLink>{' '}
          and compare its time with the game's Tip-off.
        </li>
        <li>
          Open that morning's run in the <TextLink href={`${SOURCE_URL}/actions`}>Actions logs</TextLink> to see the
          Pick made and pushed.
        </li>
        <li>Hash the committed model file and match it to the Model Version stamped on the Pick.</li>
      </ol>
    </Part>

    <Part id="limits-heading" title="What the model can't see">
      <p>
        The model sees team results only: Elo ratings, form over the last 5 and 10 games, season record, rest and home
        court. It can't see injuries, lineups, trades or who is resting, so a Pick is a read on team strength and
        recent form, not on who plays that night.
      </p>
      <p>
        That caps it. If its probabilities were exactly right, the best it could do is about 68%. Betting markets,
        which price in injuries and lineups, land near 70%.
      </p>
    </Part>
  </div>
);

export default HowItsTested;
