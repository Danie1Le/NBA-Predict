/** @type {import('tailwindcss').Config} */

// The "achromatic ledger" colours live as RGB channels in src/index.css
// (light and dark), so opacity modifiers like `bg-raised/70` keep working.
const token = (name) => `rgb(var(--${name}) / <alpha-value>)`;

module.exports = {
  content: [
    "./src/**/*.{js,jsx,ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        ground: token('ground'),
        surface: token('surface'),
        raised: token('raised'),
        border: token('border'),
        rule: token('rule'),
        control: token('control'),
        ink: token('ink'),
        muted: token('muted'),
        accent: token('accent'),
        'on-accent': token('on-accent'),
        negative: token('negative'),
      },
      borderRadius: {
        card: '8px',
        control: '6px',
      },
      fontFamily: {
        sans: ['Geist', 'system-ui', '-apple-system', 'Segoe UI', 'sans-serif'],
      },
      fontSize: {
        small: ['12px', '16px'],
        body: ['14px', '20px'],
        section: ['16px', '24px'],
        title: ['24px', '32px'],
        figure: ['30px', '36px'],
      },
    },
  },
  plugins: [],
}
