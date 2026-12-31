# User csv research note
Uniform Brier score 0.036982. Lower scores are better.

- rolling scored 0.037556 (+0.000574 versus uniform).
- lstm scored 0.037067 (+0.000085 versus uniform).
- transformer scored 0.037050 (+0.000068 versus uniform).

These differences are descriptive. The simulations test draw properties, not model skill.

## Local model commentary

This lottery backtest cannot guarantee future predictive skill because it is based on a limited sample of 60 draws from a large dataset, which may not accurately represent the underlying patterns and trends in the data, and may not account for potential changes or anomalies in the data over time. To check generalization, it's essential to evaluate the backtest's performance on a separate, unseen dataset, often referred to as a "holdout" or "test" set, which can help determine the model's ability to generalize to new, unseen data.
