import React from 'react';
import LoadingSpinner from './LoadingSpinner';

// Only Matchup waits on the API, so only Matchup says when it's waking or
// down: one sentence and a retry. Every other section reads from bundled data.
const MatchupState = ({ state, onRetry }) => {
  if (state !== 'waking' && state !== 'offline') return null;

  const waking = state === 'waking';
  return (
    <div
      role={waking ? 'status' : 'alert'}
      className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-control bg-raised py-1 pl-3 pr-1 text-body text-ink"
    >
      {waking && <LoadingSpinner className="size-4 shrink-0" />}
      <p className="min-w-0 flex-1">
        {waking
          ? 'The prediction server is waking up, which can take up to a minute.'
          : "Couldn't reach the prediction server."}
      </p>
      <button
        type="button"
        onClick={onRetry}
        className="min-h-[44px] rounded-control px-3 font-medium text-ink underline underline-offset-2"
      >
        Retry
      </button>
    </div>
  );
};

export default MatchupState;
