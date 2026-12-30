import React from 'react';
import { flushSync } from 'react-dom';
import ReactDOM from 'react-dom/client';
import App from './App';
// Geist is bundled from @fontsource/geist so the page makes no call to another origin (ADR-0005).
import '@fontsource/geist/400.css';
import '@fontsource/geist/500.css';
import './index.css';

const root = ReactDOM.createRoot(document.getElementById('root'));
// Render before the script ends: left to its scheduler, React renders after the
// page's load event, when the browser no longer scrolls to a link's #fragment (#68).
flushSync(() => {
  root.render(
    <React.StrictMode>
      <App />
    </React.StrictMode>
  );
});
