import { AlertCircle } from 'lucide-react';
import React from 'react';
import LoadingSpinner from './LoadingSpinner';

// Compact pill for the header; only speaks up when the server isn't ready.
const ServerStatus = ({ state, onRetry }) => {
  if (state === 'waking') {
    return (
      <div role="status" className="flex min-h-[36px] items-center gap-2 rounded-control bg-raised px-3 text-body text-muted">
        <LoadingSpinner className="size-4 shrink-0" />
        Server starting, up to a minute
      </div>
    );
  }

  if (state === 'offline') {
    return (
      <div role="alert" className="flex items-center gap-1 rounded-control bg-raised pl-3 text-body text-ink">
        <AlertCircle aria-hidden="true" className="size-4 shrink-0 text-negative" />
        <span className="ml-1">Server unreachable</span>
        <button
          type="button"
          onClick={onRetry}
          className="min-h-[44px] rounded-control px-3 font-medium text-ink underline underline-offset-2"
        >
          Try again
        </button>
      </div>
    );
  }

  return null;
};

export default ServerStatus;
