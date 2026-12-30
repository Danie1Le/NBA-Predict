import React from 'react';
// Copied by hand from evaluate.py's "Accuracy by the app's confidence label", like
// backtest.json; readme.test.js holds the README's figures to the same file.
import BACKTEST_CONFIDENCE from '../backtestConfidence.json';
import { percent, scoredGames } from '../picks';

// The court sentence's words for each label of backend/confidence.py.
const BAND_NAMES = { High: 'Clear favorites', Medium: 'Favors', Low: 'Close games' };

// The counts are as large and dark as the percentage, since a band can hold few games.
const BandCell = ({ band }) => (
  <td className="py-2 pl-3 text-right align-top">
    {band.scored_games ? (
      <>
        {percent(band.correct / band.scored_games)}{' '}
        <span className="block whitespace-nowrap sm:inline">({band.correct} of {band.scored_games})</span>
      </>
    ) : (
      <span className="text-muted">{scoredGames(0)}</span>
    )}
  </td>
);

/**
 * One Model Version's accuracy on clear favorites, favors and close games, each
 * beside the 2024-25 Backtest's, split at the same edges (#65).
 */
const AccuracyByConfidence = ({ bands }) => (
  <table className="w-full max-w-2xl text-left text-body">
    <caption className="pb-1 text-left text-muted">Accuracy by confidence</caption>
    <thead className="text-small text-muted">
      <tr>
        <th scope="col" className="font-normal">Confidence</th>
        <th scope="col" className="pl-3 text-right font-normal">Live Record</th>
        <th scope="col" className="pl-3 text-right font-normal">2024-25 Backtest</th>
      </tr>
    </thead>
    <tbody>
      {bands.map((band) => (
        <tr key={band.confidence} className="border-t border-rule" /* taste-skill-ignore: a real table row rule */>
          <th scope="row" className="whitespace-nowrap py-2 align-top font-normal">{BAND_NAMES[band.confidence]}</th>
          <BandCell band={band} />
          <BandCell band={BACKTEST_CONFIDENCE.find(({ confidence }) => confidence === band.confidence)} />
        </tr>
      ))}
    </tbody>
  </table>
);

export default AccuracyByConfidence;
