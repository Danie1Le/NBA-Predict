import { ArrowLeftRight } from 'lucide-react';
import React, { useEffect, useMemo, useState } from 'react';
import HowItsTested from './components/HowItsTested';
import LiveRecord, { LiveRecordHeadline } from './components/LiveRecord';
import PageSection, { Placeholder } from './components/PageSection';
import PredictionResult from './components/PredictionResult';
import TeamSelector from './components/TeamSelector';
import TopBar, { SOURCE_URL } from './components/TopBar';
import WhyThisPick from './components/WhyThisPick';
import { formatDate } from './formatDate';
import { contributions, homeWinProbability, topContributions } from './matchup';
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

// Which form the matchup's Contributions come from.
const describeForm = (form) => {
  if (!form) return 'Contributions appear with the first daily run.';
  const years = form.season.replace('-', '–');
  if (!form.through) return `No ${years} games recorded yet.`;
  return `${years} form, through ${formatDate(form.through)}.`;
};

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
  const published = Boolean(model && awayForm && homeForm);
  const probability = published ? homeWinProbability(model, homeForm.inputs, awayForm.inputs) : null;
  const top = published ? topContributions(contributions(model, homeForm.inputs, awayForm.inputs)) : null;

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
    <div className="min-h-dvh">
      <TopBar />

      <main className="mx-auto flex w-full max-w-7xl flex-col gap-12 px-4 pb-12 pt-8 sm:px-6">
        <LiveRecordHeadline summary={liveRecordSummary} />

        <PageSection id="tonight" title="Tonight">
          <Placeholder>Tonight's Picks, each published before Tip-off, will be listed here.</Placeholder>
        </PageSection>

        <PageSection id="record" title="Record">
          <LiveRecord summary={liveRecordSummary} />
        </PageSection>

        <PageSection
          id="matchup"
          title="Matchup"
          subline="Each team's chance to win any 2026–27 matchup, from current form and the model that makes the Picks. A hypothetical matchup assumes equal rest, so these are Predictions, not Picks."
        >
          {/* On tablets and up the court and Why this pick sit side by side in a
              block about one screen high. Phones stack the two cards. */}
          <div className="grid grid-cols-1 gap-3 md:h-[calc(100dvh-8rem)] md:max-h-[45rem] md:min-h-[34rem] md:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] md:grid-rows-[minmax(0,1fr)]">
            <div className="flex min-h-0 flex-col gap-4 rounded-card border border-border bg-surface p-4 sm:p-5">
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
                  className="mx-auto flex size-11 items-center justify-center rounded-control text-muted transition-colors hover:bg-raised hover:text-ink"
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
            </div>

            <WhyThisPick
              contributions={top}
              awayTeam={awayTeam}
              homeTeam={homeTeam}
              colors={colors}
              caption={describeForm(form)}
            />
          </div>
        </PageSection>

        <PageSection id="how-its-tested" title="How it's tested">
          <HowItsTested />
        </PageSection>
      </main>

      <footer className="mx-auto w-full max-w-7xl px-4 pb-8 text-small text-muted sm:px-6">
        <p>
          Not affiliated with the NBA.{' '}
          <a href={SOURCE_URL} className="text-ink underline underline-offset-2">
            Source on GitHub
          </a>
        </p>
      </footer>
    </div>
  );
}

export default App;
