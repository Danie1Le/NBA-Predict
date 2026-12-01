import { ArrowLeftRight } from 'lucide-react';
import React, { useEffect, useMemo, useState } from 'react';
import HowItWorks from './components/HowItWorks';
import LiveRecord from './components/LiveRecord';
import PredictionResult from './components/PredictionResult';
import TeamSelector from './components/TeamSelector';
import TeamStats from './components/TeamStats';
import { homeWinProbability } from './matchup';
import { matchupColors, TEAMS } from './teams';
// Bundled at build time from live/ (scripts/bundleLiveFiles.js); each is null
// until the daily run first publishes it. The site makes no network requests.
import form from './generated/form.json';
import liveRecordSummary from './generated/liveRecord.json';
import model from './generated/model.json';

// Open on the 2025 Finals so there's something to look at right away.
const DEFAULT_AWAY = 'IND';
const DEFAULT_HOME = 'OKC';

const findByAbbreviation = (abbreviation) =>
  TEAMS.find((team) => team.abbreviation === abbreviation?.toUpperCase());

const findTeam = (id) => TEAMS.find((team) => team.id === id);

// The matchup lives in the URL so a prediction can be shared or bookmarked.
const readInitialState = () => {
  const params = new URLSearchParams(window.location.search);
  let away = findByAbbreviation(params.get('away')) ?? findByAbbreviation(DEFAULT_AWAY);
  let home = findByAbbreviation(params.get('home')) ?? findByAbbreviation(DEFAULT_HOME);
  if (away.id === home.id) {
    away = findByAbbreviation(DEFAULT_AWAY);
    home = findByAbbreviation(DEFAULT_HOME);
  }
  return { awayId: away.id, homeId: home.id };
};

function App() {
  const [initial] = useState(readInitialState);
  const [awayId, setAwayId] = useState(initial.awayId);
  const [homeId, setHomeId] = useState(initial.homeId);

  const awayTeam = findTeam(awayId);
  const homeTeam = findTeam(homeId);
  const colors = useMemo(() => matchupColors(awayTeam, homeTeam), [awayTeam, homeTeam]);

  const awayForm = form?.teams[awayId];
  const homeForm = form?.teams[homeId];
  const probability = model && awayForm && homeForm ? homeWinProbability(model, homeForm.inputs, awayForm.inputs) : null;

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    params.set('away', awayTeam.abbreviation);
    params.set('home', homeTeam.abbreviation);
    window.history.replaceState(null, '', `${window.location.pathname}?${params}`);
  }, [awayTeam.abbreviation, homeTeam.abbreviation]);

  const swapTeams = () => {
    setAwayId(homeId);
    setHomeId(awayId);
  };

  return (
    // On tablets and up everything fits one screen: the layout is capped to the
    // viewport height and the court and stats table flex to fill it. Phones
    // stack the two panels and scroll.
    <>
    <div className="flex min-h-dvh flex-col justify-center">
      <div className="mx-auto flex w-full max-w-7xl flex-col gap-3 px-4 py-3 sm:px-6 md:h-dvh md:max-h-[60rem] md:min-h-[38rem]">
        <header className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 md:flex-nowrap">
          <div className="min-w-0 md:flex md:flex-1 md:items-baseline md:gap-3">
            <h1 className="text-2xl font-bold leading-tight tracking-tight md:shrink-0 md:whitespace-nowrap">
              NBA Game Predictor
            </h1>
            <p className="text-sm text-label-2 md:min-w-0 md:truncate">
              Each team's chance to win any matchup, from 2026–27 form and a model trained on 2024–25.
            </p>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            <a
              href="#live-record"
              className="inline-flex min-h-[44px] items-center rounded-lg px-3 text-sm font-medium text-label-2 transition-colors hover:bg-fill hover:text-label"
            >
              Live Record
            </a>
            <HowItWorks />
          </div>
        </header>

        <main className="grid min-h-0 flex-1 grid-cols-1 gap-4 md:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] md:grid-rows-[minmax(0,1fr)]">
          <section
            aria-labelledby="matchup-heading"
            className="flex min-h-0 flex-col gap-4 rounded-2xl bg-surface p-4 shadow-sm ring-1 ring-separator sm:p-5"
          >
            <h2 id="matchup-heading" className="sr-only">Matchup</h2>

            <div className="grid grid-cols-1 items-end gap-2 sm:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] md:grid-cols-1 lg:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)]">
              <TeamSelector
                id="away-team"
                label="Away"
                teams={TEAMS}
                selectedTeam={awayTeam}
                otherTeam={homeTeam}
                otherLabel="Home"
                color={colors.away}
                onTeamSelect={setAwayId}
              />
              <button
                type="button"
                onClick={swapTeams}
                aria-label="Swap home and away teams"
                title="Swap home and away"
                className="mx-auto flex size-11 items-center justify-center rounded-full text-label-2 transition-colors hover:bg-fill hover:text-label"
              >
                <ArrowLeftRight
                  aria-hidden="true"
                  className="size-5 rotate-90 sm:rotate-0 md:rotate-90 lg:rotate-0"
                />
              </button>
              <TeamSelector
                id="home-team"
                label="Home"
                teams={TEAMS}
                selectedTeam={homeTeam}
                otherTeam={awayTeam}
                otherLabel="Away"
                color={colors.home}
                onTeamSelect={setHomeId}
              />
            </div>

            <PredictionResult
              awayTeam={awayTeam}
              homeTeam={homeTeam}
              colors={colors}
              homeWinProbability={probability}
            />
          </section>

          <TeamStats
            awayTeam={awayTeam}
            homeTeam={homeTeam}
            colors={colors}
            away={awayForm?.stats}
            home={homeForm?.stats}
            season={form?.season}
            through={form?.through}
          />
        </main>
      </div>
    </div>

    {/* Below the one-screen dashboard; the README links here as /#live-record. */}
    <div className="mx-auto w-full max-w-7xl px-4 pb-6 sm:px-6">
      <LiveRecord summary={liveRecordSummary} />
    </div>
    </>
  );
}

export default App;
