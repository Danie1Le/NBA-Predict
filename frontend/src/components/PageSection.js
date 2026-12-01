import React from 'react';

// One section of the page: a heading with its own anchor, an optional grey
// subline, and an optional status on the right of the heading.
const PageSection = ({ id, title, subline, aside, children }) => (
  <section id={id} aria-labelledby={`${id}-heading`} className="flex flex-col gap-3">
    <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
      <div className="min-w-0">
        <h2 id={`${id}-heading`} className="text-title font-medium">
          {title}
        </h2>
        {subline && <p className="text-body text-muted">{subline}</p>}
      </div>
      {aside}
    </div>
    {children}
  </section>
);

/**
 * A white card, the page's one container: rendered `as` the element given
 * (a div by default), with any layout classes added and other props passed on.
 */
export const Card = ({ as: Element = 'div', className = '', ...props }) => (
  <Element className={`rounded-card border border-border bg-surface p-4 sm:p-5 ${className}`} {...props} />
);

// A section that has no data yet keeps its frame and says so in one sentence.
export const Placeholder = ({ children }) => (
  <p className="rounded-card border border-dashed border-control px-4 py-2.5 text-body text-muted">{children}</p>
);

export default PageSection;
