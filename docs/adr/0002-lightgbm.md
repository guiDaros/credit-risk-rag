# 2. Use LightGBM for the default-probability model

Date: 2026-12-09

Status: Accepted

## Context

The application table has 120 candidate features, mixing numeric and categorical columns,
with many missing values and about 8% positives (see [ADR 0001](0001-home-credit-dataset.md)). The
model has to train on one machine.

## Decision

Use LightGBM (`LGBMClassifier`), a gradient-boosted tree model, because:

- it handles missing values natively, so no imputation is needed;
- it splits on pandas `category` columns directly, so no one-hot encoding is needed;
- it needs no feature scaling and captures non-linear effects and interactions;
- it trains on the full table in seconds.

Start with default hyperparameters and no class weighting. Class weights would distort the
predicted probabilities, which this project needs to be meaningful.

No other model family was benchmarked. Logistic regression, the traditional choice for credit
scorecards, would be easier to explain but needs imputation, encoding and manual treatment of
non-linear effects.

## Consequences

- The model is harder to explain than a scorecard. Reason codes would need an extra method, such
  as SHAP values.
- Categorical columns must have `category` dtype at prediction time too, as produced by
  `creditrag.model.build_features`.
- Tuning is open work. Doing it requires a validation set or cross-validation inside the train
  set, so that the test set stays unused.
