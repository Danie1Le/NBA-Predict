import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
// Geist is bundled from @fontsource/geist so the page makes no call to another origin (ADR-0005).
import '@fontsource/geist/400.css';
import '@fontsource/geist/500.css';
import '@fontsource/geist/700.css';
import './index.css';

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
