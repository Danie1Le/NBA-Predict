import React, { useId } from 'react';
import { formatDate } from '../formatDate';
import { pickTeams } from '../picks';
import { teamFill } from '../teams';

// Plain names for the model's inputs (backend/featureEngineering.MODEL_FEATURES).
// Each is the home team's value minus the away team's, or Elo's home-win chance.
const INPUT_LABELS = {
  ELO_EXP_HOME: 'Elo win chance',
  ELO_EXP_SLOW: 'Long-run Elo win chance',
  D_ELO_PRE: 'Elo gap',
  D_REST: 'Rest days',
  D_B2B: 'Back-to-back',
  D_MARGIN_r10: 'Point margin, last 10',
  D_NET_RTG_r10: 'Net rating, last 10',
  D_WIN_PCT_std: 'Win %, season',
  D_EFG_r10: 'Shooting, last 10',
  D_OPP_EFG_r10: 'Shooting allowed, last 10',
  D_TOV_RATE_r10: 'Turnover rate, last 10',
  D_OREB_PCT_r10: 'Offensive rebounding, last 10',
};

const Dot = ({ colors, side }) => (
  <span aria-hidden="true" className="team-fill inline-block size-2 shrink-0 rounded-full ring-1 ring-black/10" style={teamFill(colors, side)} />
);

// A Contribution that rounds to 0.00 says nothing: an equal-rest input of a
// hypothetical matchup, or one imputed early in the season, which only moves
// the logit by its training mean. The list is biggest first, so nothing larger
// is left out; in opening week fewer than five may show.
const shows = ({ contribution }) => Math.abs(contribution) >= 0.005;

/**
 * The top Contributions behind a Prediction, each signed toward the team it
 * pushes to ({ feature, contribution }, + toward home, as backend/liveRecord.py
 * signs them). `caption` says which form they come from; with no
 * contributions it says why there are none.
 */
const WhyThisPick = ({ contributions, awayTeam, homeTeam, colors, caption }) => {
  // The Matchup, Tonight and the Record each show one, so the heading's id is generated.
  const headingId = useId();
  return (
    <section
      aria-labelledby={headingId}
      className="flex min-h-0 flex-col gap-3 self-start rounded-card border border-border bg-surface p-4 sm:p-5"
    >
      <div>
        <h3 id={headingId} className="text-section font-medium">
          Why this pick
        </h3>
        <p className="text-small text-muted">{caption}</p>
      </div>

      {contributions && (
        <>
          <ol className="flex flex-col gap-1">
            {contributions.filter(shows).map(({ feature, contribution }) => {
              const home = contribution >= 0;
              return (
                <li
                  key={feature}
                  className="flex min-h-11 items-center justify-between gap-3"
                >
                  <span className="min-w-0 text-body text-ink">{INPUT_LABELS[feature] ?? feature}</span>
                  <span className="inline-flex shrink-0 items-center gap-2 text-body tabular-nums text-muted">
                    {Math.abs(contribution).toFixed(2)} toward{' '}
                    <span className="inline-flex items-center gap-1.5 font-medium text-ink">
                      <Dot colors={colors} side={home ? 'home' : 'away'} />
                      {(home ? homeTeam : awayTeam).abbreviation}
                    </span>
                  </span>
                </li>
              );
            })}
          </ol>
          <p className="text-small text-muted">
            The largest pushes, in log-odds. All 12 inputs together with the model's baseline give the home
            team's chance to win.
          </p>
        </>
      )}
    </section>
  );
};

/**
 * Why this pick for a published Pick (Tonight's and the Record's), captioned
 * with its game and Slate date. Its Contributions come from the inputs the Pick
 * stored (ADR-0004); they are null when no committed model file has the Pick's
 * Model Version (backend/liveRecord.py).
 */
export const PickWhyThisPick = ({ pick }) => {
  const game = `${pick.away_team} at ${pick.home_team}, ${formatDate(pick.slate)}`;
  return (
    <WhyThisPick
      contributions={pick.contributions}
      {...pickTeams(pick)}
      caption={
        pick.contributions
          ? `${game}: from the inputs the Pick stored before Tip-off.`
          : `${game}. No Contributions: no committed model file has this Pick's Model Version.`
      }
    />
  );
};

export default WhyThisPick;
