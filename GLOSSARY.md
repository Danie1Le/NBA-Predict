# NBA Predict

Predicts the winner of NBA games from each team's form before tip-off, and keeps a public record of how those predictions fare on games the model has never seen.

## Language

### Predictions

**Prediction**:
A home-win probability the model gives for any pairing of two teams, including made-up matchups with no scheduled date.
_Avoid_: Forecast

**Pick**:
A Prediction for a scheduled NBA game, published before its Tip-off, using that game's real rest days. Only Picks count toward the Live Record. Once published, a Pick is never changed.
_Avoid_: Live prediction, bet

**Tip-off**:
The scheduled start time of a game. A Pick counts only if it was published before this.
_Avoid_: Game time, start

**Void Pick**:
A Pick for a game that was postponed, canceled or forfeited, or that still has no result 7 days after its Tip-off. It is left in the record but never scored. A rescheduled game gets a new Pick.
_Avoid_: Cancelled pick, deleted pick

**Model Version**:
The frozen, unchanging model that made a Pick. Each Model Version has its own Live Record.
_Avoid_: Retrained model

**Slate**:
The games scheduled on one day.
_Avoid_: Schedule, card

**Contribution**:
How far one model input moves a Pick or Prediction toward one team.
_Avoid_: Feature importance, weight

### Measuring

**Backtest**:
Accuracy measured by replaying a past season in date order, where every Prediction comes from a model trained only on earlier games. The 66.6% figure is a 2024-25 Backtest.
_Avoid_: Held-out accuracy on last season, test accuracy

**Live Record**:
Accuracy and Brier score across all scored Picks of a Model Version, counted from the day Picks began. Nothing is backfilled.
_Avoid_: Live accuracy, track record

**Scored Game**:
A game that has finished and has a non-void Pick. Regular season, NBA Cup, play-in and playoff games count; preseason and All-Star games do not.

**Home Baseline**:
The comparison a Live Record is judged against. For accuracy it always picks the home team. For Brier score it gives the home team the same fixed probability every game, set before Picks began.
_Avoid_: Naive baseline, chance
