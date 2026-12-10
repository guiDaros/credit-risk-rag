# credit-risk-rag

Retrieval-augmented generation for credit risk.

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

## Explanations

Show one applicant's calibrated probability of default and the five features that moved their score
the most:

```sh
uv run creditrag explain --sk-id-curr 100002    # or add: --path path/to/file.csv
```

The SHAP values explain the raw LightGBM score (log-odds), not the calibrated probability. The model
holds one booster per calibration fold, so the base value and SHAP values are averages over the three:
together they add up to the mean raw score. The calibrated probability is computed by calibrating
each booster separately, so it cannot be derived from that mean.

## Policy questions

Ask questions about the policy documents in [data/docs](data/docs). They are **fictional**, written
for this project, and are not connected to the model above.

### How to run

Answers come from a model that runs on your machine, so no API key is needed.

1. Install [Ollama](https://ollama.com/download) and make sure it is running.
2. Pull the model (about 2.8 GB):

   ```sh
   ollama pull hf.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF:Q4_K_M
   ```

3. Build the index and ask:

   ```sh
   uv run creditrag rag index                                      # builds models/rag/
   uv run creditrag rag ask "How recent must the latest payslip be?"
   ```

The first `rag index` also downloads the `intfloat/multilingual-e5-small` embedding model from
Hugging Face, and so does the first `make check`. Run `rag index` again after changing a document.
Without a GPU, an answer can take some tens of seconds.

The answer cites chunk ids such as `[policy-02#2]`; a reply that cites none of the retrieved chunks
is replaced by `insufficient evidence`. A citation shows which excerpt the model points to, not that
the excerpt supports the statement, so check it.

### Settings

| Variable                    | Default                                              |
| --------------------------- | ---------------------------------------------------- |
| `CREDITRAG_LLM_PROVIDER`    | `ollama` (or `anthropic`)                            |
| `CREDITRAG_OLLAMA_URL`      | `http://localhost:11434`                             |
| `CREDITRAG_OLLAMA_MODEL`    | `hf.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF:Q4_K_M` |
| `CREDITRAG_OLLAMA_TIMEOUT`  | `300` (seconds)                                      |
| `CREDITRAG_ANTHROPIC_MODEL` | `claude-opus-5-5`                                    |

To use the paid Anthropic API instead, set `CREDITRAG_LLM_PROVIDER=anthropic` and
`CREDITRAG_ANTHROPIC_API_KEY`, in the environment or in `.env`. Your question and the retrieved
excerpts are then sent to Anthropic. See [ADR 0004](docs/adr/0004-rag-stack.md).
