# credit-risk-rag

A portfolio project that scores a loan applicant's default risk, explains the score, and ties the
explanation to a written credit policy with citations.

## Problem

A credit score on its own does not help the person who has to act on it. They need to know how likely
a default is, which inputs moved the score, and what the lender's policy says to do with it. This
project puts the three together:

- a LightGBM model, calibrated so that its output reads as a probability of default;
- SHAP values that name the factors behind each score;
- retrieval over policy documents, and a language model that quotes or cites them.

**The model does not choose reasons.** Code takes the reasons for a score from the top SHAP
factors and gives each a fixed plain-language label. The language model may only copy those
labels and quote the retrieved policy, and its reply is checked line by line.

The model is trained on a public dataset and the policy is **fictional**. Nothing here is fit for
decisions about real applicants.

## Architecture

```mermaid
flowchart LR
    subgraph build["Build, run once"]
        csv[("application_train.csv")] -->|model train| model[("models/model.joblib")]
        docs[("data/docs")] -->|rag index| index[("models/rag/ FAISS")]
    end

    client([Client]) -->|POST /explain| api["FastAPI"]
    api -->|features| model
    model -->|probability + SHAP factors| api
    api -->|top factors| reasons["reasons: labels from a lookup table"]
    api -->|fixed query| index
    index -->|4 chunks| llm["Ollama (or Anthropic API)"]
    reasons -->|labels, directions, probability| llm
    llm -->|reply| check{"every line a label or a quote?"}
    check -->|yes| answer["explanation + citations"]
    check -->|no| refuse["insufficient evidence"]
    reasons --> response["response, with or without explanation"]
```

`creditrag rag ask` uses the same retrieval and language model, with your question in place of the
applicant. It writes free text, and only checks that the reply cites a retrieved chunk. Design decisions are recorded in [docs/adr](docs/adr), and the model is
described in the [model card](docs/model-card.md).

## How to run

### Requirements

- [uv](https://docs.astral.sh/uv/) and GNU make
- [Ollama](https://ollama.com/download), running, for anything that uses the language model
- `application_train.csv` from the
  [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)
  competition, in `data/raw/`
- Docker, only for the container

### Set up, with make

```sh
make install   # create the environment and install the pre-commit hook
make check     # lint, type-check and test

ollama pull hf.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF:Q4_K_M   # about 2.8 GB
uv run creditrag data check      # validate the dataset
uv run creditrag model train     # writes models/
uv run creditrag rag index       # writes models/rag/
uv run creditrag serve           # http://127.0.0.1:8000
```

The first `rag index` also downloads the `intfloat/multilingual-e5-small` embedding model from
Hugging Face, and so does the first `make check`.

### Serve with Docker Compose

The image holds only the API. It reads the model and the index from `models/`, mounted read-only, so
run `model train` and `rag index` first. Ollama stays on the host.

```sh
docker compose up --build -d
curl http://127.0.0.1:8000/health
docker compose down
```

- The port is published to this machine only. Set `CREDITRAG_PORT` if 8000 is taken.
- The container downloads the embedding model on its first start and keeps it in a named volume.
- On Linux, Ollama listens on `127.0.0.1` by default, which a container cannot reach. Start it with
  `OLLAMA_HOST` set to an address the container can reach, and keep that port closed to your network.
- Compose passes `CREDITRAG_LLM_PROVIDER` and `CREDITRAG_ANTHROPIC_API_KEY` through from your
  environment or `.env`. Other settings keep their defaults.

### Commands

```sh
uv run creditrag explain --sk-id-curr 100002                    # one applicant's score and factors
uv run creditrag rag ask "How recent must the latest payslip be?"
uv run creditrag eval rag                                       # evaluate retrieval and citations
```

`data check`, `model train` and `explain` accept `--path` for another CSV file. Run `rag index` again
after changing a policy document. Without a GPU, each answer can take some tens of seconds.

### HTTP API

`GET /health` returns `{"status": "ok"}`. `POST /explain` takes a JSON object of feature values,
named as in `application_train.csv`:

```sh
curl -X POST http://127.0.0.1:8000/explain \
  -H 'Content-Type: application/json' \
  -d '{"EXT_SOURCE_2": 0.15, "EXT_SOURCE_3": 0.2, "AMT_CREDIT": 450000, "AMT_ANNUITY": 25000, "AMT_INCOME_TOTAL": 135000, "NAME_CONTRACT_TYPE": "Cash loans"}'
```

The reply has:

- `probability`: the calibrated probability of default.
- `top_factors`: up to five features by column name, with their SHAP values. A protected feature
  has `flag` set to "protected: not used as a reason"; otherwise `flag` is `null`.
- `reasons`: the same factors in the same order without the protected ones, each with a
  plain-language `label` and a `direction`. It can therefore hold fewer than five. Built by code,
  so it is there even when the explanation is withheld. A factor that lowers risk is listed too,
  so filter on `direction` before using these as reasons to decline.
- `explanation`: lines that copy a reason or quote the policy, or `insufficient evidence`.
- `citations`: id, title, heading and text of each quoted chunk.

The labels are in [labels.py](src/creditrag/explain/labels.py). They were written by hand from the
column names, for features that often reach the top five. Other unprotected features read
"another item of application data".

### Features never given as reasons

| Column               | Meaning        |
| -------------------- | -------------- |
| `DAYS_BIRTH`         | Age            |
| `NAME_FAMILY_STATUS` | Family status  |
| `CNT_CHILDREN`       | Children       |
| `CNT_FAM_MEMBERS`    | Family members |

Age and family status are protected characteristics in many jurisdictions, and the fictional
policy says that protected characteristics are never given as reasons. The model still uses these
columns, so they still move the probability and appear in `top_factors`. The explanation is also
withheld if the language model's reply names age or family status, even inside a policy quote.



- A feature that is left out or `null` is treated as missing. Sending only a few features, as above,
  gives a score for a mostly empty application.
- An unknown feature, a non-numeric value for a numeric feature or a category the model was not
  trained with is rejected with status 422. `CODE_GENDER` is not a feature, so it is rejected too.
- SHAP values are in log-odds of the raw LightGBM score, not of the calibrated probability. They are
  averaged over the three calibration folds.
- The language model gets the probability and the factor labels and directions, not the column
  names or the values you sent.
- The explanation is withheld if any line is not an exact reason or a whole-sentence quote from a
  retrieved chunk. With the default model this happened for 4 of 10 applicants tried on
  2026-12-10.
- If the language model cannot be reached, the status is 503.
- There is no authentication.

### Settings

Settings are read from `CREDITRAG_*` environment variables or a local `.env` file; see
`.env.example`.

| Variable                    | Default                                              |
| --------------------------- | ---------------------------------------------------- |
| `CREDITRAG_LLM_PROVIDER`    | `ollama` (or `anthropic`)                            |
| `CREDITRAG_OLLAMA_URL`      | `http://localhost:11434`                             |
| `CREDITRAG_OLLAMA_MODEL`    | `hf.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF:Q4_K_M` |
| `CREDITRAG_OLLAMA_TIMEOUT`  | `300` (seconds)                                      |
| `CREDITRAG_ANTHROPIC_MODEL` | `claude-opus-5-5`                                    |

To use the paid Anthropic API, set `CREDITRAG_LLM_PROVIDER=anthropic` and
`CREDITRAG_ANTHROPIC_API_KEY`. The question and the retrieved excerpts are then sent to Anthropic.
See [ADR 0004](docs/adr/0004-rag-stack.md).

## Results

### Default model

From `models/metrics.json`: full dataset, seed 42, on a 20% test split (61,503 applications).

| AUC    | KS     | Gini   | Brier  |
| ------ | ------ | ------ | ------ |
| 0.7576 | 0.3799 | 0.5152 | 0.0677 |

Gender is not a model input.

### Retrieval and citations

From `creditrag eval rag` on 2026-12-10, with the default local model, 23 chunks and the 30 questions
in [data/eval/questions.jsonl](data/eval/questions.jsonl).

| Metric                             | Value          |
| ---------------------------------- | -------------- |
| recall@3                           | 96.7% (29/30)  |
| Citation validity                  | 100.0% (28/28) |
| Replies with at least one citation | 28/30          |

- **recall@3**: the expected chunk is among the first three retrieved.
- **Citation validity**: of the ids such as `[policy-02#2]` that the model wrote, the share that
  exist in the corpus. It is measured before invalid ids are removed from the answer.
- A reply without a citation is shown to the user as `insufficient evidence`. Every question here can
  be answered from the policy.

The questions are a **draft awaiting human review**. They were written with an AI assistant from the
same documents they test, so they are likely easier than real ones. The reference answers are for the
reviewer: **answer correctness is not measured**.

## Limitations

- **Public dataset.** The model learns from a Kaggle competition's data about Home Credit's
  applicants. It may not transfer to other lenders, products, countries or periods, and there is no
  out-of-time validation.
- **Fictional policy.** The documents were written for this project. They are not connected to the
  model's data, and they are not legal or regulatory guidance.
- **No fairness audit.** Gender is left out, but age and family status are inputs, other features may
  act as proxies, and nothing has been compared across groups.
- **No production deploy.** There is no authentication, rate limiting, monitoring or drift detection,
  and the project has only been run locally.
- **Citations are not proof.** In `rag ask`, a valid citation shows which excerpt the model points
  to, not that the excerpt supports the statement. In `/explain`, quotes are exact, but the model
  chooses them and they may not be the ones that apply to the applicant.
- **Age and family status still affect the score.** Leaving them out of the reasons changes what is
  said, not what the model does, and the reasons may then omit a factor that mattered. Other
  columns, such as `NAME_INCOME_TYPE`, `NAME_HOUSING_TYPE` and `DAYS_EMPLOYED`, may act as proxies
  and are not excluded.

See the [model card](docs/model-card.md) for more on the model.
