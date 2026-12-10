# 1. Use the Home Credit application table

Date: 2026-12-09

Status: Accepted

## Context

The project needs credit application data with an observed repayment outcome. Real lending data
is rarely public, because it is personal and commercially sensitive.

The [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)
competition on Kaggle publishes `application_train.csv`: one row per loan application
(307,511 rows, 122 columns) with a binary `TARGET`, where 1 means the client had payment
difficulties.

## Decision

1. Use Home Credit's `application_train.csv` as the dataset, because:
   - it is real consumer-lending data with an outcome label;
   - it mixes numeric and categorical features and has substantial missing values;
   - it has the class imbalance typical of default prediction;
   - it is large enough for meaningful evaluation and small enough to process on one machine.
2. Do not use a temporal (out-of-time) split. The table has no application date or other
   absolute timestamp. `DAYS_*` columns are offsets relative to each application, so they cannot
   order applications against each other. Evaluation will use random splits stratified on
   `TARGET`, with a fixed seed.
3. Do not version the raw file. It is expected at `data/raw/application_train.csv`, which is
   ignored by git:
   - at about 166 MB it exceeds GitHub's 100 MB per-file limit;
   - it is obtained under the Kaggle competition rules, which restrict redistribution;
   - it holds applicant-level records, which should not be copied into repository history.

## Consequences

- Each developer downloads the file from Kaggle, after accepting the competition rules, and
  places it in `data/raw/`.
- `creditrag data check` verifies that the local copy matches the expected schema. It does not
  verify that it is the exact original file.
- Tests and CI use only the synthetic `tests/fixtures/application_sample.csv`. It shares the
  column names and types, but its values are random, so it says nothing about model quality.
- Random splits cannot measure drift over time. Reported performance may be optimistic compared
  with performance on future applications, and must not be presented as out-of-time validation.
- Results describe Home Credit's applicant population and may not transfer to other lenders.
