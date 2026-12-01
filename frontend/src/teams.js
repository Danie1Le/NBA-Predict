// Static team metadata. IDs match backend/Data/NBA_TEAMS.csv and the published
// form's team keys. `colors` lists the primary first, then alternates for clashes.
export const TEAMS = [
  { id: 1610612737, abbreviation: 'ATL', name: 'Atlanta Hawks', nickname: 'Hawks', conference: 'East', colors: ['#E03A3E', '#26282A', '#C1D32F'] },
  { id: 1610612738, abbreviation: 'BOS', name: 'Boston Celtics', nickname: 'Celtics', conference: 'East', colors: ['#007A33', '#BA9653', '#000000'] },
  { id: 1610612739, abbreviation: 'CLE', name: 'Cleveland Cavaliers', nickname: 'Cavaliers', conference: 'East', colors: ['#860038', '#FDBB30', '#041E42'] },
  { id: 1610612740, abbreviation: 'NOP', name: 'New Orleans Pelicans', nickname: 'Pelicans', conference: 'West', colors: ['#0C2340', '#C8102E', '#85714D'] },
  { id: 1610612741, abbreviation: 'CHI', name: 'Chicago Bulls', nickname: 'Bulls', conference: 'East', colors: ['#CE1141', '#000000'] },
  { id: 1610612742, abbreviation: 'DAL', name: 'Dallas Mavericks', nickname: 'Mavericks', conference: 'West', colors: ['#00538C', '#B8C4CA', '#002B5E'] },
  { id: 1610612743, abbreviation: 'DEN', name: 'Denver Nuggets', nickname: 'Nuggets', conference: 'West', colors: ['#0E2240', '#FEC524', '#8B2131'] },
  { id: 1610612744, abbreviation: 'GSW', name: 'Golden State Warriors', nickname: 'Warriors', conference: 'West', colors: ['#1D428A', '#FFC72C'] },
  { id: 1610612745, abbreviation: 'HOU', name: 'Houston Rockets', nickname: 'Rockets', conference: 'West', colors: ['#CE1141', '#000000', '#C4CED4'] },
  { id: 1610612746, abbreviation: 'LAC', name: 'Los Angeles Clippers', nickname: 'Clippers', conference: 'West', colors: ['#C8102E', '#1D428A', '#BEC0C2'] },
  { id: 1610612747, abbreviation: 'LAL', name: 'Los Angeles Lakers', nickname: 'Lakers', conference: 'West', colors: ['#552583', '#FDB927', '#000000'] },
  { id: 1610612748, abbreviation: 'MIA', name: 'Miami Heat', nickname: 'Heat', conference: 'East', colors: ['#98002E', '#F9A01B', '#000000'] },
  { id: 1610612749, abbreviation: 'MIL', name: 'Milwaukee Bucks', nickname: 'Bucks', conference: 'East', colors: ['#00471B', '#0077C0', '#000000'] },
  { id: 1610612750, abbreviation: 'MIN', name: 'Minnesota Timberwolves', nickname: 'Timberwolves', conference: 'West', colors: ['#0C2340', '#78BE20', '#236192'] },
  { id: 1610612751, abbreviation: 'BKN', name: 'Brooklyn Nets', nickname: 'Nets', conference: 'East', colors: ['#000000', '#777D84'] },
  { id: 1610612752, abbreviation: 'NYK', name: 'New York Knicks', nickname: 'Knicks', conference: 'East', colors: ['#006BB6', '#F58426', '#BEC0C2'] },
  { id: 1610612753, abbreviation: 'ORL', name: 'Orlando Magic', nickname: 'Magic', conference: 'East', colors: ['#0077C0', '#000000', '#C4CED4'] },
  { id: 1610612754, abbreviation: 'IND', name: 'Indiana Pacers', nickname: 'Pacers', conference: 'East', colors: ['#002D62', '#FDBB30', '#BEC0C2'] },
  { id: 1610612755, abbreviation: 'PHI', name: 'Philadelphia 76ers', nickname: '76ers', conference: 'East', colors: ['#006BB6', '#ED174C', '#002B5C'] },
  { id: 1610612756, abbreviation: 'PHX', name: 'Phoenix Suns', nickname: 'Suns', conference: 'West', colors: ['#1D1160', '#E56020', '#000000'] },
  { id: 1610612757, abbreviation: 'POR', name: 'Portland Trail Blazers', nickname: 'Trail Blazers', conference: 'West', colors: ['#E03A3E', '#000000'] },
  { id: 1610612758, abbreviation: 'SAC', name: 'Sacramento Kings', nickname: 'Kings', conference: 'West', colors: ['#5A2D81', '#63727A', '#000000'] },
  { id: 1610612759, abbreviation: 'SAS', name: 'San Antonio Spurs', nickname: 'Spurs', conference: 'West', colors: ['#C4CED4', '#000000'] },
  { id: 1610612760, abbreviation: 'OKC', name: 'Oklahoma City Thunder', nickname: 'Thunder', conference: 'West', colors: ['#007AC1', '#EF3B24', '#002D62'] },
  { id: 1610612761, abbreviation: 'TOR', name: 'Toronto Raptors', nickname: 'Raptors', conference: 'East', colors: ['#CE1141', '#000000', '#A1A1A4'] },
  { id: 1610612762, abbreviation: 'UTA', name: 'Utah Jazz', nickname: 'Jazz', conference: 'West', colors: ['#F9A01B', '#000000', '#002B5C'] },
  { id: 1610612763, abbreviation: 'MEM', name: 'Memphis Grizzlies', nickname: 'Grizzlies', conference: 'West', colors: ['#5D76A9', '#12173F', '#F5B112'] },
  { id: 1610612764, abbreviation: 'WAS', name: 'Washington Wizards', nickname: 'Wizards', conference: 'East', colors: ['#002B5C', '#E31837', '#C4CED4'] },
  { id: 1610612765, abbreviation: 'DET', name: 'Detroit Pistons', nickname: 'Pistons', conference: 'East', colors: ['#1D42BA', '#C8102E', '#BEC0C2'] },
  { id: 1610612766, abbreviation: 'CHA', name: 'Charlotte Hornets', nickname: 'Hornets', conference: 'East', colors: ['#00788C', '#1D1160', '#A1A1A4'] },
];

/** The team with this abbreviation, in any case ('okc' or 'OKC'); undefined if there is none. */
export const findByAbbreviation = (abbreviation) =>
  TEAMS.find((team) => team.abbreviation === abbreviation?.toUpperCase());

// --- Color helpers -----------------------------------------------------------

const toLinear = (channel) => {
  const c = channel / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
};

const linearRgb = (hex) => [1, 3, 5].map((i) => toLinear(parseInt(hex.slice(i, i + 2), 16)));

const oklab = (hex) => {
  const [r, g, b] = linearRgb(hex);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
};

const distance = (a, b) => {
  const [L1, a1, b1] = oklab(a);
  const [L2, a2, b2] = oklab(b);
  return 100 * Math.hypot(L1 - L2, a1 - a2, b1 - b2);
};

// Two fills clash when they're close in OKLab, or are both saturated shades
// of the same hue (navy next to royal blue reads as "one team").
export const clashes = (a, b) => {
  const [, a1, b1] = oklab(a);
  const [, a2, b2] = oklab(b);
  const bothSaturated = Math.hypot(a1, b1) > 0.06 && Math.hypot(a2, b2) > 0.06;
  const hueGap = Math.abs(Math.atan2(b1, a1) - Math.atan2(b2, a2)) * (180 / Math.PI);
  const sameHue = Math.min(hueGap, 360 - hueGap) < 35;
  return distance(a, b) < 20 || (bothSaturated && sameHue);
};

// The dark-mode card surface (--surface in index.css): what team fills must stand out from.
const DARK_CARD = '#111111';

const luminance = (hex) => {
  const [r, g, b] = linearRgb(hex);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};

/** The WCAG contrast ratio between two hex colours, from 1 to 21. */
export const contrast = (a, b) => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
};

const legible = (color) => contrast(color, DARK_CARD) >= 3;

// Mixes a colour toward white by the fraction t.
const tint = (hex, t) =>
  `#${[1, 3, 5]
    .map((i) => Math.round(parseInt(hex.slice(i, i + 2), 16) * (1 - t) + 255 * t).toString(16).padStart(2, '0')) /* hex digits, taste-skill-ignore */
    .join('')}`;

// Mixes a colour toward white until it reaches 3:1 on the dark card.
const lighten = (hex) => {
  for (let t = 0.1; ; t += 0.1) {
    if (legible(tint(hex, t))) return tint(hex, t);
  }
};

/**
 * A team's colours in the order the dark card should try them: those with at
 * least 3:1 contrast against it first, so a near-black or navy primary gives
 * way to the first legible alternate, then lightened tints of the rest. The
 * tints keep the clash handling an alternate when every legible colour clashes
 * (Bulls against Rockets).
 */
export const legibleOnDark = (colors) => [
  ...colors.filter(legible),
  ...colors.filter((color) => !legible(color)).map(lighten),
];

// Like a road jersey: when colors clash, the away team switches to an alternate.
const pickColors = (awayColors, homeColors) => {
  const homeColor = homeColors[0];
  if (!clashes(awayColors[0], homeColor)) return { away: awayColors[0], home: homeColor };

  const alternate =
    awayColors.slice(1).find((color) => !clashes(color, homeColor)) ??
    [...awayColors].sort((a, b) => distance(b, homeColor) - distance(a, homeColor))[0];
  return { away: alternate, home: homeColor };
};

// The dark card leaves little room between 3:1 against it and a clash with the
// other team (mid greys, blues and greens all land close together), so when the
// away team has no colour that clears the home team's, the home team gives way
// to its next colour too. If no offered pair clears, the away fill is tinted
// further toward white in small steps, and the home fill only if that can't work.
const pickDarkColors = (awayColors, homeColors) => {
  const picks = homeColors.map((home) => pickColors(awayColors, [home]));
  const clear = picks.find(({ away, home }) => !clashes(away, home));
  if (clear) return clear;

  const { away, home } = picks[0];
  const further = (fill, other) =>
    Array.from({ length: 50 }, (_, i) => tint(fill, (i + 1) / 50)).find(
      (color) => legible(color) && !clashes(color, other),
    );
  const awayTint = further(away, home);
  if (awayTint) return { away: awayTint, home };
  const homeTint = further(home, away);
  return homeTint ? { away, home: homeTint } : picks[0];
};

/**
 * The two teams' court fills, with the clash handling applied twice: once for
 * the light page, and once (`dark`) over the colours as the dark card should try them.
 */
export const matchupColors = (away, home) => ({
  ...pickColors(away.colors, home.colors),
  dark: pickDarkColors(legibleOnDark(away.colors), legibleOnDark(home.colors)),
});

// Court lines use white on dark fills and black on light ones.
export const inkFor = (hex) => (contrast(hex, '#FFFFFF') >= 3 ? '#FFFFFF' : '#000000');

/**
 * Style for a `team-fill` element: the light fill and the one dark mode swaps
 * in (index.css), each with the line colour that reads on it (`--line*`).
 */
export const teamFill = (colors, side) => ({
  '--fill': colors[side],
  '--fill-dark': colors.dark[side],
  '--line': inkFor(colors[side]),
  '--line-dark': inkFor(colors.dark[side]),
});
