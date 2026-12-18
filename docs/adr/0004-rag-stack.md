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
  inner product is cosine similarity.
- **Ranking.** The embedding ranking is merged with a BM25 word ranking by reciprocal rank fusion,
  and `rag ask` sends the four best chunks to the language model. Added 2026-12-10: with embeddings alone,
  the chunk that answers one question was ranked 11th of 23, because the relevant sentence was a
  small part of it. **BM25 was chosen on the tuning set** (q01–q40 of the eval questions), by
  comparing options on it.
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
- **Decision rules only.** `/explain` does not search the policy. A mapping in
  `creditrag/explain/narrative.py` gives the chunk of each decision-level rule: the cut-offs
  (`policy-05#2`) and, for a decline, the notice (`policy-04#2`). The server refuses to start if
  a chunk is not where the mapping says. No quote is tied to a factor.
- **Check.** The model may only write factor lines copied from the reasons and policy lines that
  quote whole sentences of those chunks. Any other line replaces the text with
  `insufficient evidence`; the reasons are still returned. Code puts the factors first and the
  quotes after them.
- **No reason to give.** A decline (probability above 20%) with no usable reason sets
  `needs_human_review`. A usable reason raises the risk and is `specific`, a flag on each label in
  `labels.py`, because the policy says reasons are specific. It is false for the external scores,
  "the type of loan" and the social circle labels, so a decline explained only by those needs a
  person.
- **Cost.** The text is stilted, and is sometimes withheld: it was kept for 9 of 10 applicants
  tried with the default model. The model may quote cut-offs that do not apply, or leave out the
  notice rule.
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
- On 2026-12-18, `creditrag eval rag` gave, on the 60 questions, overall recall@3 of 55/60, citation
  validity of 71/71 and a reply with a citation for 59/60. recall@3 counts a question only if every
  expected chunk is among the top three retrieved. By group: `original` (q01–q30) 30/30, `harder`
  (q31–q40) 9/10, `held-out` (q41–q50) 9/10 and `heldout-v2` (h01–h10) 7/10. q01–q40 were used to
  choose the ranking method, and `held-out` was seen during tuning, so its 9/10 is not the official
  number. `heldout-v2` is the official clean number. Its three misses are h03 (missing
  `policy-03#2`), h06 (missing `policy-04#2`) and h08 (missing `policy-03#2`); the main chunk was
  found in each. The other misses are q50 (identity and address; expected `policy-02#1` and
  `policy-02#4`, neither retrieved) and q34 (credit card balance in DTI; `policy-03#3` was not
  retrieved). q41–q47 are literal lookups of one chunk, so the `held-out` 9/10 is mostly easy
  questions. The default local model was used, every question is marked "draft - needs human
  review", and answer correctness has not been measured.
- Chunk ids depend on position, so editing a document can change them. The index has to be rebuilt
  after any change to the documents or the embedding model.
- Tests use the real embedding model, which is downloaded on first use, also in CI. They do not call
  a language model, so a change of model is not tested.
- sentence-transformers brings in PyTorch, a large dependency. On Linux it is installed from the
  PyTorch CPU index to avoid the CUDA libraries.
- With the `anthropic` provider, the question and excerpts are sent to the Anthropic API, a request
  declined by Claude's safety classifiers is retried on a fallback model, and replies are not
  deterministic.
