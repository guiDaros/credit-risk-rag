# 4. RAG stack: e5-small embeddings, a flat FAISS index and a local model

Date: 2026-12-10

Status: Accepted

## Context

The project needs to answer questions about credit policy and show where each answer comes from. The
corpus is five short, fictional documents in `data/docs/`, about two dozen chunks.

## Decision

- **Chunking.** Split by section heading, then into pieces of at most 500 characters with a 50
  character overlap inside a section. Ids such as `policy-03#2` number the chunks of one document.
- **Embeddings.** `intfloat/multilingual-e5-small` through sentence-transformers, on CPU, with the
  `passage: ` and `query: ` prefixes the model was trained with. Vectors are normalized. The model is
  small, runs without an API and also handles questions in languages other than English.
- **Index.** FAISS `IndexFlatIP`, saved in `models/rag/`. Search is exact, and with unit vectors the
  inner product is cosine similarity. The four best chunks are sent to the language model.
- **Generation.** A local model through Ollama's HTTP API, called with httpx: by default NVIDIA
  Nemotron 3 Nano 4B (`Q4_K_M` GGUF), at temperature 0 and with thinking turned off. It sits behind
  an `LLMClient` protocol, so `AnthropicClient` (Claude, paid) can be selected with
  `CREDITRAG_LLM_PROVIDER=anthropic`, and tests use fakes.
- **Citations.** The model is told to cite chunk ids. If the reply cites none of the retrieved
  chunks, it is replaced by `insufficient evidence`. Ids that were not retrieved are removed.

### The model does not choose reasons

Added 2026-12-10, after a real `/explain` reply gave reasons that matched none of the applicant's
factors and attributed its own wording to the policy.

- **Rule.** Reasons come from code: the top SHAP factors, each with a hand-written label from
  `creditrag/explain/labels.py`. The language model never decides what the reasons are.
- **Protected features.** `DAYS_BIRTH`, `NAME_FAMILY_STATUS`, `CNT_CHILDREN` and `CNT_FAM_MEMBERS`
  are never reasons. They remain model inputs and are flagged in `top_factors`. A reply that names
  age or family status is rejected.
- **Check.** In `/explain` the model may only write factor lines copied from that list and policy
  lines that quote whole sentences of a retrieved chunk. Any other line replaces the text with
  `insufficient evidence`; the reasons are still returned.
- **Cost.** The text is stilted, and is often withheld: 4 of 10 applicants tried with the default
  model. The check does not make sure the quoted sentences are the relevant ones.
- **Scope.** `rag ask` still writes free text with the citation check described above.

### Why a local model rather than a paid API

- **Cost.** Questions are free, so the project can be run and demonstrated without an account or a
  bill.
- **Setup.** Anyone who clones the repository can run it without an API key.
- **Privacy.** The question and the excerpts are not sent to a third party. The documents here are
  fictional, but real credit questions can contain personal data.
- **Control.** The model is a file on disk and does not change unless it is pulled again.

The task suits a small model: it restates a few short excerpts and cites them.

No framework such as LangChain or LlamaIndex and no vector database: the pipeline is short enough
to read in full.

## Consequences

- A 4B model is much less capable than a large hosted one. It is more likely to miss a nuance,
  combine rules wrongly or fail to cite, in which case the answer is withheld.
- Users have to install Ollama and download about 2.8 GB. Without a GPU an answer takes some tens of
  seconds.
- The citation check is mechanical. It does not verify that a cited chunk supports the statement,
  or that every statement has a citation.
- There is no similarity threshold: unrelated questions still retrieve four chunks, and refusing
  them is left to the model and the citation check.
- On 2026-12-10, `creditrag eval rag` gave recall@3 of 96.7% (29/30) and citation validity of 100%
  (28/28), on 30 draft questions not yet reviewed by a person, with the default local model. Two
  replies had no citation. Answer correctness has not been measured.
- Chunk ids depend on position, so editing a document can change them. The index has to be rebuilt
  after any change to the documents or the embedding model.
- Tests use the real embedding model, which is downloaded on first use, also in CI. They do not call
  a language model, so a change of model is not tested.
- sentence-transformers brings in PyTorch, a large dependency. On Linux it is installed from the
  PyTorch CPU index to avoid the CUDA libraries.
- With the `anthropic` provider, the question and excerpts are sent to the Anthropic API, a request
  declined by Claude's safety classifiers is retried on a fallback model, and replies are not
  deterministic.
