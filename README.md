# credit-risk-rag

A portfolio project that scores a loan applicant's default risk, explains the score, and ties the
explanation to a written credit policy with citations.

## Problem

A credit score on its own does not help the person who has to act on it. They need to know how likely
a default is, which inputs moved the score, and what the lender's policy says to do with it. This
project puts the three together:

- a LightGBM model, calibrated so that its output reads as a probability of default;
- SHAP values that name the factors behind each score;
- policy documents that a language model answers questions about, with citations, and quotes
  decision rules from.

**The model does not choose reasons.** Code takes the reasons for a score from the top SHAP
factors and gives each a fixed plain-language label. The language model may only copy those
labels and quote the retrieved policy, and its reply is checked line by line.

The model is trained on a public dataset and the policy is **fictional**. Nothing here is fit for
decisions about real applicants.

## Results

- The default model reaches AUC 0.7576 and KS 0.3799 on a 20% test split of the full dataset.
- Retrieval finds every expected chunk in the top three for 55 of 60 questions, and every citation id is valid. The official held-out result is 7 of 10 (heldout-v2).
- Answer correctness is not measured yet. The details are below, under [Results in detail](#results-in-detail).

## Architecture

```mermaid
flowchart LR
    subgraph build["Build, run once"]
        csv[("application_train.csv")] -->|model train| model[("models/model.joblib")]
        docs[("data/docs")] -->|rag index| index[("models/rag/ FAISS + chunks")]
    end

    client([Client]) -->|POST /explain| api["FastAPI"]
    api -->|features| model
    model -->|probability + SHAP factors| api
    api -->|top factors| reasons["reasons: labels from a lookup table"]
    index -->|2 mapped rule chunks| llm["Ollama (or Anthropic API)"]
    reasons -->|labels, directions, probability| llm
    llm -->|reply| check{"every line a label or a quote?"}
    check -->|yes| answer["explanation + citations"]
    check -->|no| refuse["insufficient evidence"]
    reasons --> response["response, with or without explanation"]
```

`creditrag rag ask` is separate: it searches the index for your question, by meaning and by shared
words, and sends the four best chunks to the language model. It writes free text, and only checks
that the reply cites one of them. Design decisions are recorded in [docs/adr](docs/adr), and the
model is described in the [model card](docs/model-card.md).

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

### Without make

```sh
uv sync && uv run pre-commit install                    # install
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest   # check
uv run creditrag model train                            # train
uv run creditrag rag index                              # index
uv run creditrag serve                                  # serve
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
- The API embeds nothing, so the container downloads no model.
- On Linux, Ollama listens on `127.0.0.1` by default, which a container cannot reach. Start it with
  `OLLAMA_HOST` set to an address the container can reach, and keep that port closed to your network.
- Compose passes `CREDITRAG_LLM_PROVIDER` and `CREDITRAG_ANTHROPIC_API_KEY` through from your
  environment or `.env`. Other settings keep their defaults.

### Commands

```sh
uv run creditrag explain --sk-id-curr 100002                    # one applicant's score and factors
uv run creditrag rag ask "How recent must the latest payslip be?"
uv run creditrag eval rag                                       # evaluate retrieval and citations
uv run creditrag eval rag --review data/eval/review.csv         # and save the answers to mark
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
  plain-language `label`, a `direction` and `specific`, which is `false` for a label that does not
  say what to look at: the external scores, "the type of loan", the social circle, the document
  flags, the region rating and "another item of application data". It can therefore hold fewer than five. Built by code,
  so it is there even when the explanation is withheld. A factor that lowers risk is listed too,
  so filter on `direction` before using these as reasons to decline.
- `explanation`: lines that copy a reason or quote the policy, or `insufficient evidence`.
- `needs_human_review` and `review_note`: `true`, with a note, when the probability is above the
  policy's 20% decline cut-off and no reason is usable. A usable reason raises the risk and is
  `specific`, because the policy says reasons are specific. A decline that is explained only by an
  external score, the loan type, the social circle, a document flag or the region rating therefore
  needs review.
- `citations`: id, title, heading and text of each quoted chunk.

The labels are in [labels.py](src/creditrag/explain/labels.py). They were written by hand from the
column names, for features that often reach the top five. Other unprotected features read
"another item of application data".

- A feature that is left out or `null` is treated as missing. Sending only a few features, as above,
  gives a score for a mostly empty application.
- An unknown feature, a non-numeric value for a numeric feature or a category the model was not
  trained with is rejected with status 422. `CODE_GENDER` is not a feature, so it is rejected too.
- SHAP values are in log-odds of the raw LightGBM score, not of the calibrated probability. They are
  averaged over the three calibration folds.
- The language model gets the probability and the factor labels and directions, not the column
  names or the values you sent.
- `/explain` does not search the policy. It gives the model only the chunks of two decision-level
  rules, mapped by id in `DECISION_RULES`: the score cut-offs (`policy-05#2`) and, for a decline,
  the content of the notice (`policy-04#2`). No quote is tied to a factor. The factors come first
  in the text and the quotes follow under "Decision rules:".
- The explanation is withheld if any line is not an exact reason or a whole-sentence quote from
  those chunks. With the default model, the explanation kept its text for 9 of 10 applicants tried
  on 2026-12-10.
- If the language model cannot be reached, the status is 503.
- There is no authentication.

#### Example response

The reply to the request above, as the server returned it on 2026-12-18 with the default model. No fields were removed.

```json
{
  "probability": 0.3267560664112388,
  "top_factors": [
    {
      "feature": "EXT_SOURCE_3",
      "shap_value": 0.7951288274485565,
      "direction": "raises risk",
      "flag": null
    },
    {
      "feature": "EXT_SOURCE_2",
      "shap_value": 0.5790662104850592,
      "direction": "raises risk",
      "flag": null
    },
    {
      "feature": "DAYS_ID_PUBLISH",
      "shap_value": 0.30717911820387167,
      "direction": "raises risk",
      "flag": null
    },
    {
      "feature": "DAYS_REGISTRATION",
      "shap_value": 0.19927461117061304,
      "direction": "raises risk",
      "flag": null
    },
    {
      "feature": "EXT_SOURCE_1",
      "shap_value": 0.13137306892527414,
      "direction": "raises risk",
      "flag": null
    }
  ],
  "reasons": [
    {
      "label": "a score from an external source (source 3)",
      "direction": "raises risk",
      "specific": false
    },
    {
      "label": "a score from an external source (source 2)",
      "direction": "raises risk",
      "specific": false
    },
    {
      "label": "the time since the applicant's identity document was changed",
      "direction": "raises risk",
      "specific": true
    },
    {
      "label": "the time since the applicant changed their registration",
      "direction": "raises risk",
      "specific": true
    },
    {
      "label": "a score from an external source (source 1)",
      "direction": "raises risk",
      "specific": false
    }
  ],
  "explanation": "Factor: a score from an external source (source 3) (raises risk)\nFactor: a score from an external source (source 2) (raises risk)\nFactor: the time since the applicant's identity document was changed (raises risk)\nFactor: the time since the applicant changed their registration (raises risk)\nFactor: a score from an external source (source 1) (raises risk)\nDecision rules:\nPolicy [policy-05#2]: \"A calibrated probability of default below 10% can be approved automatically if all other rules are met. Above 20% the application is declined. The cut-offs are reviewed every quarter by the credit committee.\"",
  "needs_human_review": false,
  "review_note": null,
  "citations": [
    {
      "id": "policy-05#2",
      "title": "Manual Review Policy (FICTIONAL)",
      "heading": "Score cut-offs",
      "text": "A calibrated probability of default below 10% can be approved automatically if all other rules are\nmet. Above 20% the application is declined. The cut-offs are reviewed every quarter by the credit\ncommittee."
    }
  ]
}
```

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

## Results in detail

### Default model

From `models/metrics.json`: full dataset, seed 42, on a 20% test split (61,503 applications).

| AUC    | KS     | Gini   | Brier  |
| ------ | ------ | ------ | ------ |
| 0.7576 | 0.3799 | 0.5152 | 0.0677 |

Gender is not a model input.

### Retrieval and citations

From `creditrag eval rag` on 2026-12-18, with the default local model, 23 chunks and the 60 questions
in [data/eval/questions.jsonl](data/eval/questions.jsonl). Every question is marked
"draft - needs human review".

| Metric                             | Result |
| ---------------------------------- | ------ |
| recall@3 (overall)                 | 55/60  |
| Citation validity                  | 71/71  |
| Replies with at least one citation | 59/60  |

Citation validity by group was not reported for this run; only the overall 71/71 is.

recall@3 by group:

| Group        | Questions | recall@3 | Used to choose the retrieval                            |
| ------------ | --------- | -------- | ------------------------------------------------------- |
| `original`   | q01–q30   | 30/30    | yes                                                     |
| `harder`     | q31–q40   | 9/10     | yes                                                     |
| `held-out`   | q41–q50   | 9/10     | seen during tuning, so not the official number          |
| `heldout-v2` | h01–h10   | 7/10     | **no**: the official clean number                       |

- **Tuning set and held-out sets.** Adding BM25 word matching was chosen by comparing options on
  q01–q40: q01–q30 are simple questions and q31–q40 have two parts or need two chunks. Their numbers
  are optimistic. q41–q50 were written afterwards, but they were seen during tuning, so they are
  not a clean test either. Only `heldout-v2` (h01–h10) was written and run without changing anything
  to suit it, and it has the same author and source documents as the rest.
- **recall@3**: a question passes only if every expected chunk is among the first three retrieved.
  A question with two expected chunks fails if either is missing. `rag ask` sends four chunks to the
  model.
- **Citation validity**: of the ids such as `[policy-02#2]` that the model wrote, the share that
  exist in the corpus. It is measured before invalid ids are removed from the answer.
- A reply without a citation is shown to the user as `insufficient evidence`. Every question here can
  be answered from the policy. The one refused is q04, about "selling a car". The policy rule covers
  "the sale of an asset", and the model applies it when that chunk comes first, but not when another
  chunk is ranked above it, as here.

Questions whose expected chunks were not all in the top three (run of 2026-12-18):

- **`heldout-v2`: h03, h06 and h08.** The main chunk was found in each; the second expected chunk
  was not.
  - h03 (counter-offer and longer term): missing `policy-03#2`.
  - h06 (age as a reason in a decline notice): missing `policy-04#2`.
  - h08 (debt-to-income ratio with a card balance): missing `policy-03#2`.
- **`held-out`: q50** ("What does an applicant hand over to prove who they are and where they
  live?"). Both chunks were missed: expected `policy-02#1` and `policy-02#4`, retrieved
  `policy-01#1`, `policy-02#3` and `policy-04#4`.
- **`harder`: q34** (credit card balance in the DTI ratio, and the decline threshold). Expected
  `policy-03#3` and `policy-03#2`; `policy-03#3`, the card rule, was missing, and `policy-03#2`
  was found.

A cited answer can still be wrong. On q50, the model offered a bank account as proof of both, citing
the eligibility rules.

**Literal lookups.** q41–q47 are lookups: one chunk, and the reference answer is a phrase that
chunk contains, with the question sharing its words (q41 "bank account", q43 "rent and utility
bills", q45 "recent arrears", q46 "15 business days"). Only q48 (two chunks), q49 (two chunks) and
q50 (two chunks) need more, and q50 was the one missed. So the held-out 9/10 mostly measures easy
lookups. Reference answers and questions were not changed after the run.

The questions are a **draft awaiting human review**. They were written with an AI assistant from the
same documents they test, so they are likely easier than real ones. **Answer correctness is not
measured by a person yet**: the `correct` column (0 or 1) of [data/eval/review.csv](data/eval/review.csv)
is an assistant pre-review of 50 answers, not a human review, and it should be checked before it is
quoted. The 10 `heldout-v2` answers are not in that file.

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
  to, not that the excerpt supports the statement. In `/explain`, quotes are exact.
- **Age and family status still affect the score.** Leaving them out of the reasons changes what is
  said, not what the model does, and the reasons may then omit a factor that mattered.
- **Possible proxies are not excluded.** `NAME_INCOME_TYPE` (it has values such as pensioner and
  maternity leave), `NAME_HOUSING_TYPE` (such as living with parents) and `DAYS_EMPLOYED` (which
  tends to grow with age) may carry age or family information. None of the three has a label, so
  when one of them is a reason it appears only as "another item of application data". They still
  move the score. Whether they act as proxies has not been measured.
- **`DAYS_EMPLOYED` has a special value.** The dataset uses 365243 for unemployed and retired
  applicants: 55,374 of the 307,511 rows of `application_train.csv` (18.0%). The model treats that
  value as an ordinary number, so it reads as about 1,000 years of employment. Its reason text is
  therefore the neutral "another item of application data" and not a statement about employment.
  Handling the value and retraining is a follow-up.
- **The decision rules are quoted, not applied.** The model chooses which sentences of the two
  mapped chunks to quote. It may quote cut-offs that do not apply to the applicant, or leave out
  the notice rule on a decline.
- **No policy per factor.** The policy has no rule about most model factors, so `/explain` links
  none to them. Picking quotes by similarity to the reason labels was tried and rejected: the
  nearest sentence for an external score was "R03 recent arrears or default".

See the [model card](docs/model-card.md) for more on the model.

## License

The code is released under the [MIT License](LICENSE). The Nemotron language model has its own
license and is not in this repository; Ollama downloads it separately.
