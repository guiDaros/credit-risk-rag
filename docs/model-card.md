# Model card: default-probability model

Date: 2026-12-09

Last updated: 2026-12-18

## Model

A LightGBM binary classifier with isotonic calibration, estimating the probability that a loan
applicant has payment difficulties (`TARGET` = 1). See
[ADR 0002](adr/0002-lightgbm.md) and [ADR 0003](adr/0003-calibration.md).

It is a portfolio and research model. It must not be used to make decisions about real applicants.

## Data

Home Credit's `application_train.csv` (see [ADR 0001](adr/0001-home-credit-dataset.md)):
307,511 applications, with a default rate of 8.07%.

The 119 features are every column except `SK_ID_CURR`, `TARGET` and `CODE_GENDER`; 15 of them are
categorical. Missing values are not imputed, and no features are engineered, selected or scaled.

### Excluded: gender

`CODE_GENDER` is not a model input, for fairness and legal reasons. Using gender to decide who gets
credit, or on what terms, treats applicants differently because of a protected characteristic, and
it is restricted or prohibited in many jurisdictions. In the United States, for example, the Equal
Credit Opportunity Act prohibits discrimination on the basis of sex in any credit transaction.

Removing the column does not make the model gender-neutral: other features may act as proxies for
gender, and this has not been measured.

### Age

`DAYS_BIRTH` is still a feature, and it is a proxy for age: it counts the days from birth to the
application. Age is also a protected characteristic in many jurisdictions, with rules on whether
and how it may be used in credit decisions. This needs a legal and fairness review before any real
use.

### Possible proxies for age or family status

Three further features may carry the same information indirectly. Whether they do has not been
measured, and they are not removed from the model. None of the three has a label in `/explain`, so
when one of them is a reason it appears only as "another item of application data". They still move
the score.

- `NAME_INCOME_TYPE`: has values such as pensioner and maternity leave.
- `NAME_HOUSING_TYPE`: has values such as living with parents.
- `DAYS_EMPLOYED`: length of employment tends to grow with age.

`/explain` never gives `DAYS_BIRTH`, `NAME_FAMILY_STATUS`, `CNT_CHILDREN` or `CNT_FAM_MEMBERS`
as reasons. The model still uses them.

## Split

A random 80/20 split, stratified on `TARGET`, with seed 42 (`CREDITRAG_RANDOM_STATE`).

| Set   | Rows    | Defaults | Default rate |
| ----- | ------- | -------- | ------------ |
| Train | 246,008 | 19,860   | 8.07%        |
| Test  | 61,503  | 4,965    | 8.07%        |

Calibration uses 3-fold cross-validation inside the train set. The test set is used only for
evaluation.

## Metrics

Measured on the test set.

| Metric | Value  |
| ------ | ------ |
| AUC    | 0.7576 |
| KS     | 0.3799 |
| Gini   | 0.5152 |
| Brier  | 0.0677 |

AUC, KS and Gini measure how well the model ranks applicants. The Brier score is the mean squared
error of the calibrated probabilities, so lower is better. Predicting the test default rate (8.07%)
for everyone would score 0.0742.

These come from a single split, with no confidence intervals.

### Reliability

Test applicants are sorted by predicted probability and cut into 10 bins of equal size. The full
table, with the range of each bin, is written to `models/calibration.json`.

| Bin | Rows  | Mean predicted | Observed |
| --- | ----- | -------------- | -------- |
| 1   | 6,151 | 1.37%          | 1.27%    |
| 2   | 6,151 | 2.17%          | 2.13%    |
| 3   | 6,151 | 2.92%          | 2.88%    |
| 4   | 6,150 | 3.78%          | 3.46%    |
| 5   | 6,150 | 4.89%          | 4.39%    |
| 6   | 6,150 | 6.33%          | 6.54%    |
| 7   | 6,150 | 8.08%          | 7.74%    |
| 8   | 6,150 | 10.41%         | 10.07%   |
| 9   | 6,150 | 14.57%         | 14.86%   |
| 10  | 6,150 | 26.01%         | 27.40%   |

Predicted and observed rates are within 0.5 percentage points in the first nine bins. In the
highest-risk bin the model predicts 1.4 points less than observed.

## Reproducing

```sh
uv run creditrag model train
```

This writes `model.joblib`, `metrics.json` and `calibration.json` to `models/`, which is
not versioned. Load `model.joblib` only from a source you trust: loading a joblib file can run
arbitrary code.

## Limitations

- **Public dataset.** The data comes from a Kaggle competition. It describes Home Credit's
  applicants and may not transfer to other lenders, products, countries or periods.
- **No temporal split.** The data has no application date, so there is no out-of-time validation.
  Performance on future applications may be worse than reported, and drift is not measured.
- **No fairness audit.** The features include protected or sensitive attributes, such as age
  (`DAYS_BIRTH`) and family status (`NAME_FAMILY_STATUS`), and others may act as proxies for them
  or for gender, among them `NAME_INCOME_TYPE`, `NAME_HOUSING_TYPE` and `DAYS_EMPLOYED`.
  Performance and predictions have not been compared across groups.
- **Calibration is checked only overall.** It is measured on one random split, not per group or
  over time. Some applicants get a predicted probability of exactly 0, which understates their
  risk.
- **`DAYS_EMPLOYED` has a special value.** The dataset uses 365243 for unemployed and retired
  applicants: 55,374 of the 307,511 rows of `application_train.csv` (18.0%). The model treats that
  value as an ordinary number, so it reads as about 1,000 years of employment. Its reason text is
  therefore the neutral "another item of application data" and not a statement about employment.
  Handling the value and retraining is a follow-up.
- **No tuning.** LightGBM runs with its default hyperparameters.
- **Approved applicants only.** `TARGET` records repayment, which exists only for loans that were
  granted. The model has not been assessed on applicants who would have been rejected.
