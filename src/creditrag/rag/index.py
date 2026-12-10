"""Embed chunks and search them by meaning (FAISS) and by words (BM25)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, TypeAdapter

from creditrag.rag.bm25 import BM25
from creditrag.rag.chunking import Chunk, load_chunks

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
INDEX_FILENAME = "index.faiss"
CHUNKS_FILENAME = "chunks.json"
TOP_K = 4
# Reciprocal rank fusion: the usual constant, which keeps one first place from dominating.
RRF_CONSTANT = 60

Vectors = npt.NDArray[np.float32]

_CHUNKS = TypeAdapter(list[Chunk])


class RagError(Exception):
    """The documents or the index are not available."""


class Embedder(Protocol):
    def embed_passages(self, texts: Sequence[str]) -> Vectors: ...

    def embed_query(self, text: str) -> Vectors: ...


class E5Embedder:
    """multilingual-e5-small, which expects a "passage: " or "query: " prefix on its input."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        # Imported here because it loads torch, which other commands do not need.
        from sentence_transformers import SentenceTransformer
        from transformers.utils import logging as transformers_logging

        # The progress bar would break up the JSON log lines on stderr.
        transformers_logging.disable_progress_bar()  # type: ignore[no-untyped-call]
        self._model = SentenceTransformer(model_name, device="cpu")

    def embed_passages(self, texts: Sequence[str]) -> Vectors:
        return self._encode([f"passage: {text}" for text in texts])

    def embed_query(self, text: str) -> Vectors:
        return self._encode([f"query: {text}"])

    def _encode(self, texts: list[str]) -> Vectors:
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class Hit(BaseModel):
    chunk: Chunk
    score: float


class VectorIndex:
    """Chunks and their vectors. Vectors are unit length, so inner product is cosine similarity."""

    def __init__(self, chunks: list[Chunk], index: faiss.Index) -> None:
        if index.ntotal != len(chunks):
            raise RagError(f"index has {index.ntotal} vectors for {len(chunks)} chunks")
        self.chunks = chunks
        self._index = index
        self._words = BM25([f"{c.title} {c.heading} {c.text}" for c in chunks])

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "VectorIndex":
        vectors = embedder.embed_passages(
            [f"{chunk.title} - {chunk.heading}\n{chunk.text}" for chunk in chunks]
        )
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(chunks, index)

    def search(self, query: str, embedder: Embedder, k: int = TOP_K) -> list[Hit]:
        """Return the `k` best chunks, best first.

        The ranking by embedding similarity and the ranking by shared words are merged by
        reciprocal rank fusion. A hit's score is the fused one, not a cosine similarity.
        """
        _, positions = self._index.search(embedder.embed_query(query), len(self.chunks))
        scores = {
            int(position): 1 / (RRF_CONSTANT + rank)
            for rank, position in enumerate(positions[0], 1)
        }
        words = self._words.scores(query)
        matching = sorted(
            (i for i, score in enumerate(words) if score > 0), key=lambda i: -words[i]
        )
        for rank, position in enumerate(matching, 1):
            scores[position] += 1 / (RRF_CONSTANT + rank)
        best = sorted(scores, key=lambda i: -scores[i])[:k]
        return [Hit(chunk=self.chunks[i], score=scores[i]) for i in best]

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(index_dir / INDEX_FILENAME))
        (index_dir / CHUNKS_FILENAME).write_bytes(_CHUNKS.dump_json(self.chunks, indent=2))

    @classmethod
    def load(cls, index_dir: Path) -> "VectorIndex":
        index_path = index_dir / INDEX_FILENAME
        chunks_path = index_dir / CHUNKS_FILENAME
        if not (index_path.is_file() and chunks_path.is_file()):
            raise RagError(f"index not found in {index_dir} (run `creditrag rag index` first)")
        chunks = _CHUNKS.validate_json(chunks_path.read_bytes())
        return cls(chunks, faiss.read_index(str(index_path)))


def build_index(docs_dir: Path, index_dir: Path, embedder: Embedder) -> list[Chunk]:
    """Chunk and embed the documents, save the index and return the chunks."""
    chunks = load_chunks(docs_dir)
    if not chunks:
        raise RagError(f"no policy documents found in {docs_dir}")
    VectorIndex.build(chunks, embedder).save(index_dir)
    return chunks
