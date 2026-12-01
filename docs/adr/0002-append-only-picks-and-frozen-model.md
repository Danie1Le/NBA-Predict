# Picks are append-only and the picking model is a committed, frozen file

The Live Record is meant to be evidence that the model works on games it has never seen, so it has to be checkable by a stranger. Picks are appended to a file by a scheduled GitHub Action before Tip-off and are never edited or deleted. An append-only check enforces this both in the bot's job and in CI, and `master` is protected against force-pushes and deletion. A Pick is scored only if it was committed before its game's Tip-off, and missed games are never backfilled. The model that makes Picks is committed as a binary, with scikit-learn pinned to an exact version. This is a deliberate exception to the `*.pkl` gitignore. Its hash is the Model Version stamped on every Pick, and a later model gets a new version with its own record instead of rewriting the old one.

## Consequences

- Retraining on a fixed seed at boot was rejected because a library upgrade could silently change the model mid-season.
- The Brier score is compared against a home-win probability fixed before Picks began (0.541, the 2024-25 rate). Changing it later would rewrite the Live Record's meaning.
