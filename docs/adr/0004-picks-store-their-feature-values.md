# Picks store their feature values

Each append-only Pick stores the values of the 12 model inputs it was made from, computed before Tip-off. Storing them freezes the evidence behind the Pick's explanation, and lets anyone recompute each input's Contribution from the committed Model Version. We rejected recomputing the inputs later from team games, because that risks using post-game data and can drift if preprocessing changes.
