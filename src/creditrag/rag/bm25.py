"""Okapi BM25 word matching, to rank alongside the embeddings."""

import math
import re
from collections import Counter
from collections.abc import Sequence

_WORD = re.compile(r"[a-z0-9]+")
K1 = 1.2
B = 0.75


def _words(text: str) -> list[str]:
    # Dropping a final "s" is a crude way to match singular and plural.
    return [word.rstrip("s") for word in _WORD.findall(text.lower())]


class BM25:
    def __init__(self, documents: Sequence[str]) -> None:
        self._documents = [Counter(_words(document)) for document in documents]
        self._lengths = [sum(counts.values()) for counts in self._documents]
        self._average = sum(self._lengths) / max(len(self._lengths), 1)
        self._frequency = Counter(word for counts in self._documents for word in counts)

    def scores(self, query: str) -> list[float]:
        """Return the score of every document. A document sharing no word with the query gets 0."""
        total = len(self._documents)
        words = set(_words(query))
        scores = []
        for counts, length in zip(self._documents, self._lengths, strict=True):
            norm = K1 * (1 - B + B * length / self._average) if self._average else K1
            scores.append(
                sum(
                    math.log(
                        1 + (total - self._frequency[word] + 0.5) / (self._frequency[word] + 0.5)
                    )
                    * counts[word]
                    * (K1 + 1)
                    / (counts[word] + norm)
                    for word in words
                    if word in counts
                )
            )
        return scores
