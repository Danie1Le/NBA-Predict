import React from 'react';
import { formatDate } from '../formatDate';
import { percent, scoredGames } from '../picks';

const dayNumber = (isoDate) => Date.parse(`${isoDate}T00:00:00Z`) / 86400000;

// Round ticks in tenths, one step past both lines at each end, in steps of 10
// points (20 when the range is wide), so neither line touches the plot's edge.
const ticksFor = (values) => {
  const [min, max] = [Math.min(...values), Math.max(...values)];
  const step = max - min > 0.5 ? 2 : 1;
  const low = Math.max(0, Math.floor((Math.ceil(min * 10) - 1) / step) * step);
  const high = Math.min(10, Math.ceil((Math.floor(max * 10) + 1) / step) * step);
  const ticks = [];
  for (let t = low; t <= high; t += step) ticks.push(t / 10);
  return ticks;
};

// Series end labels closer than this (in % of the plot's height) are pushed apart.
const LABEL_GAP = 12;

/**
 * The Live Record's running accuracy, one point per scored date: the model in
 * ink against the Home Baseline in grey and dashed, so the two read apart in
 * both themes, on a time axis with a y-scale.
 * Lines are SVG stretched to the plot; every label is HTML so it stays
 * readable at any width. A line needs two scored dates; before the second
 * it says so, and with none it draws nothing.
 */
const RunningAccuracy = ({ points }) => {
  if (points.length === 0) return null;
  if (points.length === 1) {
    return <p className="text-small text-muted">The running-accuracy line starts after a second scored date.</p>;
  }

  const ticks = ticksFor(points.flatMap((p) => [p.accuracy, p.home_baseline_accuracy]));
  const [low, high] = [ticks[0], ticks[ticks.length - 1]];
  const latest = points[points.length - 1];
  const [first, last] = [dayNumber(points[0].date), dayNumber(latest.date)];
  const x = (p) => ((dayNumber(p.date) - first) / (last - first)) * 100;
  const y = (value) => 100 - ((value - low) / (high - low)) * 100;
  const line = (key) => points.map((p) => `${x(p)},${y(p[key])}`).join(' ');

  const series = [
    { key: 'accuracy', label: 'Model', stroke: 'rgb(var(--ink))', className: 'text-ink' },
    { key: 'home_baseline_accuracy', label: 'Home Baseline', stroke: 'rgb(var(--muted))', dash: '6 4', className: 'text-muted' },
  ].map((s) => ({ ...s, end: y(latest[s.key]) }));
  const [model, baseline] = series;
  const summary =
    `Running accuracy from ${formatDate(points[0].date)} to ${formatDate(latest.date)}: ` +
    `Model ${percent(latest.accuracy)}, Home Baseline ${percent(latest.home_baseline_accuracy)}, over ${scoredGames(latest.scored_games)}.`;
  const overlap = LABEL_GAP - Math.abs(model.end - baseline.end);
  if (overlap > 0) {
    const [upper, lower] = model.end <= baseline.end ? [model, baseline] : [baseline, model];
    upper.end -= overlap / 2;
    lower.end += overlap / 2;
  }

  return (
    // role="img" makes the ticks, series names and dates presentational, so a screen reader reads only this summary.
    <figure role="img" aria-label={summary} className="flex flex-col gap-2">
      <figcaption className="text-body text-muted">Running accuracy</figcaption>
      {/* The margins hold the y-scale on the left and the series labels on the right. */}
      <div className="ml-10 mr-28 flex flex-col gap-2">
        <div className="relative h-48">
          {ticks.map((tick) => (
            <span
              key={tick}
              className="absolute -left-10 w-8 -translate-y-1/2 text-right text-small text-muted"
              style={{ top: `${y(tick)}%` }}
            >
              {percent(tick)}
            </span>
          ))}
          <svg
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
            className="absolute inset-0 size-full overflow-visible"
          >
            {ticks.map((tick) => (
              <line
                key={tick}
                x1="0"
                x2="100"
                y1={y(tick)}
                y2={y(tick)}
                stroke="rgb(var(--border))"
                vectorEffect="non-scaling-stroke"
              />
            ))}
            {series.map((s) => (
              <polyline
                key={s.key}
                points={line(s.key)}
                fill="none"
                stroke={s.stroke}
                strokeDasharray={s.dash}
                strokeWidth="2"
                strokeLinejoin="round"
                vectorEffect="non-scaling-stroke"
              />
            ))}
          </svg>
          {series.map((s) => (
            <span
              key={s.key}
              className={`absolute left-full ml-2 -translate-y-1/2 whitespace-nowrap text-small ${s.className}`}
              style={{ top: `${s.end}%` }}
            >
              {s.label}
            </span>
          ))}
        </div>
        <div className="flex justify-between text-small text-muted">
          <span>{formatDate(points[0].date)}</span>
          <span>{formatDate(latest.date)}</span>
        </div>
      </div>
    </figure>
  );
};

export default RunningAccuracy;
