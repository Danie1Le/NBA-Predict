# Picks are append-only and the picking model is a committed, frozen file

The Live Record is meant as evidence that the model works on games it has never seen, so a stranger has to be able to check it. A scheduled GitHub Action appends Picks to a file before Tip-off, and they are never edited or deleted. An append-only check enforces this in both the bot's job and CI, and `master` is protected against force-pushes and deletion. A Pick is scored only if it was committed before its game's Tip-off, and missed games are never backfilled. The model that makes Picks is committed as a binary, a deliberate exception to the `*.pkl` gitignore, with scikit-learn pinned to an exact version. Its hash is the Model Version stamped on every Pick. A later model gets a new version with its own record and leaves the old record as it was.

## Consequences

- Retraining on a fixed seed at boot was rejected because a library upgrade could silently change the model mid-season.
- The Brier score is compared against a home-win probability fixed before Picks began (0.541, the 2024-25 rate). Changing it later would rewrite the Live Record's meaning.
