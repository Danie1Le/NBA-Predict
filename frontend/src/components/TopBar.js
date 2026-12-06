import React from 'react';
import HalfcourtMark from './HalfcourtMark';

export const SOURCE_URL = 'https://github.com/Danie1Le/NBA-Predict';
// Every change to the Picks file: the commits that prove each Pick's time.
export const PICKS_HISTORY_URL = `${SOURCE_URL}/commits/master/live/picks.csv`;

// The page's sections, in order. Each link scrolls to the section's anchor.
export const SECTIONS = [
  { id: 'tonight', title: 'Tonight' },
  { id: 'record', title: 'Record' },
  { id: 'matchup', title: 'Matchup' },
  { id: 'how-its-tested', title: "How it's tested" },
];

const linkClass =
  'inline-flex min-h-[44px] items-center whitespace-nowrap rounded-control px-2.5 text-body text-muted transition-colors hover:text-ink lg:min-h-[36px]';

// A plain top bar: the wordmark and subline, the four section links and the
// source. Below the desktop width the links take their own row, which
// scrolls sideways on a narrow phone rather than wrapping.
const TopBar = () => (
  <header className="mx-auto flex w-full max-w-7xl flex-wrap items-center gap-x-6 px-4 pt-3 sm:px-6">
    <div className="flex min-w-0 flex-1 flex-col md:flex-row md:items-center md:gap-3 lg:flex-none">
      <a href="#tonight" className="flex w-fit shrink-0 items-center gap-2 rounded-control text-ink">
        <HalfcourtMark className="size-6" />
        <h1 className="text-section font-semibold">Halfcourt</h1>
      </a>
      <p className="min-w-0 text-small text-muted md:truncate">NBA win probabilities, picked before tip-off</p>
    </div>

    <a href={SOURCE_URL} className={`${linkClass} -mr-2.5 lg:order-last`}>
      GitHub
    </a>

    <nav
      aria-label="Sections"
      className="-mx-4 mt-1 w-[calc(100%+2rem)] overflow-x-auto px-1.5 sm:-mx-2.5 sm:w-[calc(100%+1.25rem)] sm:px-0 lg:mx-0 lg:mr-auto lg:mt-0 lg:w-auto"
    >
      <ul className="flex">
        {SECTIONS.map((section) => (
          <li key={section.id}>
            <a href={`#${section.id}`} className={linkClass}>
              {section.title}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  </header>
);

export default TopBar;
