# 3. Calibrate probabilities with isotonic regression

Date: 2026-12-09

Status: Accepted

## Context

Credit risk uses the predicted value as a probability of default, not only as a ranking, for
example in expected-loss estimates and approval cut-offs. Boosted trees are not guaranteed to
produce well-calibrated probabilities.

## Decision

Wrap the classifier in scikit-learn's `CalibratedClassifierCV` with `method="isotonic"` and
`cv=3`.

- Isotonic regression only assumes that the true probability does not decrease as the score
  increases. Sigmoid (Platt) scaling assumes an S-shaped relationship. Isotonic regression is more
  prone to overfitting on small samples, but the train set has about 19,900 defaults.
- With cross-validation, each calibrator is fitted on rows its LightGBM model did not see, and no
  separate calibration set has to be held out.

## Consequences

- The saved model holds three LightGBM models and three calibrators, and averages their
  probabilities. It is larger and slower than a single model, and harder to explain.
- Calibrated probabilities reflect the default rate of the training data (about 8%). They need
  recalibration for a population with a different rate.
- Isotonic regression is a step function, so distinct scores can map to the same probability.
- Training reports the Brier score and a 10-bin reliability table on the test set to check
  calibration; see the [model card](../model-card.md). The uncalibrated model was not measured, so
  these do not show how much calibration improves on it.
