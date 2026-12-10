# credit-risk-rag

Retrieval-augmented generation for credit risk. This is a project skeleton.

## Requirements

- [uv](https://docs.astral.sh/uv/)
- GNU make

## Getting started

```sh
make install   # create the environment and install the pre-commit hook
make check     # lint, type-check and test
uv run creditrag --version
```

## Configuration

Settings are read from `CREDITRAG_*` environment variables or a local `.env` file.
See `.env.example`.

## Data

Download `application_train.csv` from the
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)
competition into `data/raw/`, then validate it:

```sh
uv run creditrag data check             # or: --path path/to/file.csv
```

See [ADR 0001](docs/adr/0001-home-credit-dataset.md).

## Model

Train, calibrate and evaluate the default-probability model on the same file:

```sh
uv run creditrag model train            # or: --path path/to/file.csv
```

The model, its test metrics and a reliability table are written to `models/`. On the full dataset,
with the default seed, the test metrics are:

| AUC    | KS     | Gini   | Brier  |
| ------ | ------ | ------ | ------ |
| 0.7576 | 0.3799 | 0.5152 | 0.0677 |

Gender is not a model input. See the [model card](docs/model-card.md) for details and limitations.
