import React, { useEffect, useRef, useState } from 'react';
import { teamFill } from '../teams';
import { Card } from './PageSection';

// Top-down NBA court in feet (94 x 50), with a 2.5 ft apron around it.
// Corner threes run straight until they meet the 23.75 ft arc at x = 14.2.
const LEFT_END = 'M0 17H19V33H0 M19 19A6 6 0 0 1 19 31 M0 3H14.2A23.75 23.75 0 0 1 14.2 47H0 M5.25 21A4 4 0 0 1 5.25 29 M4 22V28';
const RIGHT_END = 'M94 17H75V33H94 M75 19A6 6 0 0 0 75 31 M94 3H79.8A23.75 23.75 0 0 0 79.8 47H94 M88.75 21A4 4 0 0 0 88.75 29 M90 22V28';

// Drawn in the layer's text colour, which team-fill sets from the fill shown.
const CourtLines = () => (
  <svg viewBox="-2.5 -2.5 99 55" aria-hidden="true" focusable="false">
    <g fill="currentColor" fillOpacity="0.08">
      <rect x="0" y="17" width="19" height="16" />
      <rect x="75" y="17" width="19" height="16" />
    </g>
    <g fill="none" stroke="currentColor" strokeOpacity="0.5" strokeWidth="1.5">
      <rect x="0" y="0" width="94" height="50" />
      <path d="M47 0V50" />
      <circle cx="47" cy="25" r="6" />
      <path d={LEFT_END} />
      <path d={RIGHT_END} />
      <circle cx="5.25" cy="25" r="0.75" />
      <circle cx="88.75" cy="25" r="0.75" />
    </g>
  </svg>
);

// Counts from the previous value to the new one in step with the court split.
const useCountUp = (target, duration = 700) => {
  const [value, setValue] = useState(target);
  const fromRef = useRef(target ?? 50);

  useEffect(() => {
    if (target == null) {
      fromRef.current = 50;
      setValue(null);
      return undefined;
    }
    const from = fromRef.current;
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduceMotion || from === target) {
      fromRef.current = target;
      setValue(target);
      return undefined;
    }

    let frame;
    const start = performance.now();
    const tick = (now) => {
      const progress = Math.min(1, (now - start) / duration);
      const next = from + (target - from) * (1 - (1 - progress) ** 3);
      fromRef.current = next;
      setValue(next);
      if (progress < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [target, duration]);

  return value;
};

// "an 82%", "an 11%", "a 64%"
const withArticle = (pct) => `${/^(8|11|18)/.test(String(pct)) ? 'an' : 'a'} ${pct}%`;

// How sure the model is, from the gap between the two teams' chances. The edges
// and the sum are backend/confidence.py's, so both round the same way at an edge.
const summarize = (homeWinProbability, favorite, favoriteIsHome, favoritePct) => {
  const gap = Math.abs(homeWinProbability - (1 - homeWinProbability));
  const venue = favoriteIsHome ? 'at home' : 'on the road';
  const chance = `with ${withArticle(favoritePct)} chance to win`;
  if (gap > 0.3) return `The model makes the ${favorite.nickname} clear favorites ${venue}, ${chance}.`;
  if (gap > 0.15) return `The model favors the ${favorite.nickname} ${venue}, ${chance}.`;
  return `The model sees a close game. The ${favorite.nickname} get a slight edge ${venue}, ${chance}.`;
};

const TeamFigure = ({ team, pct, favored, align }) => (
  <div className={`min-w-0 ${align === 'right' ? 'text-right' : ''}`}>
    <p className="truncate text-body text-muted">{team.nickname}</p>
    <p
      className={`text-figure font-medium transition-colors
                  ${pct != null && !favored ? 'text-muted' : 'text-ink'}`}
    >
      {pct == null ? team.abbreviation : `${pct}%`}
    </p>
  </div>
);

/**
 * The half-court in the two teams' colours, split at the home team's chance
 * (evenly before there is one). `slim` draws it as Tonight's court bar, with no
 * court lines. Spans, so it may sit inside a button.
 */
export const Court = ({ colors, homeWinProbability, slim = false }) => {
  const split = homeWinProbability == null ? '50%' : `${((1 - homeWinProbability) * 100).toFixed(2)}%`;
  return (
    <span className={slim ? 'court court-bar' : 'court'} style={{ '--split': split }}>
      <span className="court-layer team-fill" style={teamFill(colors, 'home')}>
        {!slim && <CourtLines />}
      </span>
      <span className="court-layer court-away team-fill" style={teamFill(colors, 'away')}>
        {!slim && <CourtLines />}
      </span>
      <span className="court-seam" />
    </span>
  );
};

/** The court split between the two teams' chances, with a sentence saying who the model favors. */
const PredictionResult = ({ awayTeam, homeTeam, colors, homeWinProbability }) => {
  const predicted = homeWinProbability != null;
  const homePct = predicted ? Math.round(homeWinProbability * 100) : null;
  const animatedHome = useCountUp(homePct);
  const shownHome = animatedHome == null ? null : Math.round(animatedHome);
  const shownAway = shownHome == null ? null : 100 - shownHome;

  // A Pick goes to the home team at 0.5 too (dailyRun.py).
  const homeFavored = predicted ? homeWinProbability >= 0.5 : null;

  return (
    <div>
      <div className="mb-3 flex items-end justify-between gap-4">
        <TeamFigure team={awayTeam} pct={shownAway} favored={homeFavored === false} align="left" />
        <TeamFigure team={homeTeam} pct={shownHome} favored={homeFavored === true} align="right" />
      </div>

      <Court colors={colors} homeWinProbability={homeWinProbability} />

      <div aria-live="polite" className="mt-3 min-h-[3.25rem] text-pretty md:text-balance md:text-center">
        {predicted ? (
          <p className="text-ink">
            {summarize(homeWinProbability, homeFavored ? homeTeam : awayTeam, homeFavored,
              homeFavored ? homePct : 100 - homePct)}
          </p>
        ) : (
          <p className="text-muted">
            The predictor starts with the first daily run, which publishes each team's 2026-27 form.
          </p>
        )}
      </div>
    </div>
  );
};

/**
 * Tonight's and the Matchup's layout. From desktop width the court's card sits
 * on the right, beside a column of `first` (the Slate, or the team choice) over
 * `why` (Why this pick), so the court stays on the first screen and neither
 * column leaves a hole. Narrower screens stack first, court, why.
 */
export const CourtLayout = ({ first, court, why }) => (
  <div className="grid grid-cols-1 gap-3 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)] lg:grid-rows-[auto_1fr]">
    <div className="lg:col-start-1 lg:row-start-1">{first}</div>
    <Card className="self-start lg:col-start-2 lg:row-span-2 lg:row-start-1">{court}</Card>
    <div className="lg:col-start-1 lg:row-start-2">{why}</div>
  </div>
);

export default PredictionResult;
