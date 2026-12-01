# Backend moves from Render to Vercel Python functions

Status: superseded by ADR-0005. The site is static on GitHub Pages, and FastAPI runs locally only.

Render's free web service slept after 15 minutes idle and took about a minute to wake. Its Docker builds were slow, and the service was unreliable. Every alternative checked in Nov 2026 needed a card (Cloud Run, Koyeb, Fly.io) or a paid plan (Hugging Face Docker Spaces), or was too small (PythonAnywhere, Railway's $1/month free credit). The FastAPI app now runs as a Vercel Python function next to the frontend. The tradeoffs are no Docker in production and a 500 MB bundle limit, which leaves little headroom over the ~400 MB of dependencies. The bot's daily commits redeploy the site on purpose, so the API and the Live Record page read committed files with no runtime dependency on GitHub.
