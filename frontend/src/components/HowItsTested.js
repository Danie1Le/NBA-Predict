import React from 'react';
import { Card } from './PageSection';
import { PICKS_HISTORY_URL, SOURCE_URL } from './TopBar';
// The 2024-25 Backtest, copied by hand from evaluate.py's output and bundled with
// the page (no runtime data or network calls). readme.test.js holds the README's
// table to the same file (#31).
import BACKTEST from '../backtest.json';

// A value the row doesn't have is a grey dash, never a zero.
const Figure = ({ value }) => (value == null ? <span className="text-muted">–</span> : value);

const TextLink = ({ href, children }) => (
  <a href={href} className="text-ink underline underline-offset-2">
    {children}
  </a>
);

// One titled card of the section, labelled by its heading. Its text is in
// full ink at body size, on desktop and phone alike.
const Part = ({ id, title, className = '', children }) => (
  <Card as="section" aria-labelledby={id} className={className}>
    <h3 id={id} className="text-section font-medium">
      {title}
    </h3>
    <div className="mt-1 space-y-3 text-body text-ink">{children}</div>
  </Card>
);

const numberCell = 'py-3 pl-3 text-right align-top';

const Backtest = () => (
  <Part id="backtest-heading" title="2024-25 Backtest" className="lg:row-span-2">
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
            <th scope="row" className="py-3 pr-3 align-top font-normal">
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
      Logistic regression makes the Picks because, with about 1,000 training games, the tree models overfit.
    </p>
    <p className="max-w-prose">
      On its high-confidence calls, 55% of games, the shipped model was right 74% of the time. Reproduce the table by
      running evaluate.py in the backend folder of the <TextLink href={SOURCE_URL}>Source on GitHub</TextLink>.
    </p>
  </Part>
);

// The proof, inline: the Backtest, how to audit the Picks, and the model's
// blind spots. It replaces the old "How it works" popup. From desktop width the
// Backtest sits beside the other two, each card at its own height.
const HowItsTested = () => (
  <div className="grid grid-cols-1 items-start gap-3 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] lg:grid-rows-[auto_1fr]">
    <Backtest />

    <Part id="timestamps-heading" title="How Picks are timestamped">
      <p>
        The daily run is tried every hour from about 6am to 10pm ET (7am to 11pm in summer). It makes Picks for the
        day's Slate and commits them to the repo. GitHub can start a run hours late or skip it, so Picks have no fixed
        time, and a game that tips off first gets no Pick.
      </p>
      <p>
        A Pick counts toward the Live Record only if the commit that added it reached GitHub before its Tip-off. Picks
        are only ever appended, never edited or deleted: a check in CI and in the daily run itself fails on any change
        to an existing row, and the main branch can't be force-pushed.
      </p>
      <p>To check a Pick yourself:</p>
      <ol className="list-decimal space-y-1 pl-5">
        <li>
          Find the commit that added it in the <TextLink href={PICKS_HISTORY_URL}>git history</TextLink>{' '}
          and compare its time with the game's Tip-off.
        </li>
        <li>
          Open the daily run that made it in the <TextLink href={`${SOURCE_URL}/actions`}>Actions logs</TextLink> to see
          the Pick made and pushed.
        </li>
        <li>Hash the committed model file and match it to the Model Version stamped on the Pick.</li>
      </ol>
    </Part>

    <Part id="limits-heading" title="What the model can't see">
      <p>
        The model sees team results only: Elo ratings, form over the last 10 games, season win rate, rest and home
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
