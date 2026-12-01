import '@testing-library/jest-dom';

// jsdom has no matchMedia. Report reduced motion, so animated figures land on
// their final values at once.
window.matchMedia = (query) => ({
  matches: query.includes('prefers-reduced-motion'),
  media: query,
  onchange: null,
  addEventListener: () => {},
  removeEventListener: () => {},
  addListener: () => {},
  removeListener: () => {},
  dispatchEvent: () => false,
});
