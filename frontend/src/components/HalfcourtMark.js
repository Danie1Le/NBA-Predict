import React from 'react';

// Halfcourt's mark: one half of the court, seen from above and drawn in ink.
// The baseline is at the bottom and the half-court line at the top, where the
// centre circle is cut in half. Only the outline, the key, the three-point
// arc and the rim are drawn, so it still reads at 20px.
const HalfcourtMark = ({ className = 'size-5' }) => (
  <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false" className={className}>
    <g fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round">
      <rect x="2" y="2.75" width="20" height="18.5" rx="1" />
      <path d="M9 2.75a3 3 0 0 0 6 0" />
      <path d="M9.25 21.25v-6.5h5.5v6.5" />
      <path d="M4 21.25v-3.5a8 8 0 0 1 16 0v3.5" />
      <circle cx="12" cy="18.5" r="0.9" />
    </g>
  </svg>
);

export default HalfcourtMark;
