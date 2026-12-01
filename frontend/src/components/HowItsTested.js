import React from 'react';

// The explanation that used to sit in a "How it works" popup, now inline.
const HowItsTested = () => (
  <div className="max-w-prose space-y-3 rounded-card border border-border bg-surface p-4 text-body sm:p-5">
    <p>
      Each model learned from the 1,281 games of the 2024–25 NBA season, playoffs included. For a matchup, it
      compares the two teams' Elo ratings, their form over their last five and ten games (points won by, shooting
      efficiency, turnovers, rebounding), their season records, and home-court advantage, then estimates each
      team's chance to win.
    </p>
    <p>
      It doesn't know about injuries, trades or who's resting, so read the result as a take on team strength and
      recent form rather than a forecast for a specific night.
    </p>
    <p>
      Tested by walk-forward validation, where every prediction comes from a model trained only on earlier games,
      it picked the winner 66.6% of the time (AUC 0.72). Always backing the home team gets 54%. When it calls a
      game with high confidence, which is about half of them, it is right 74% of the time.
    </p>
  </div>
);

export default HowItsTested;
