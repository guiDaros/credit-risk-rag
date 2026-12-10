"""Split policy documents into chunks that can be cited by id."""

import re
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel

MAX_CHARS = 500
OVERLAP_CHARS = 50

_DOC_ID = re.compile(r"policy-\d+")
_TITLE = re.compile(r"^# +(.+?) *$", re.MULTILINE)
_SECTION_HEADING = re.compile(r"^#{2,6} +(.+?) *$", re.MULTILINE)


class Chunk(BaseModel):
    id: str
    title: str
    heading: str
    text: str


def split_text(
    text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP_CHARS
) -> Iterator[str]:
    """Yield pieces of at most `max_chars`, each repeating the last `overlap` of the one before.

    Pieces end at whitespace where there is any, so words are not cut at the end of a piece.
    """
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be at least 0 and smaller than max_chars")
    start = 0
    while len(text) - start > max_chars:
        limit = start + max_chars
        # A cut at or before start + overlap would not move the next piece forward.
        cut = max(text.rfind(space, start + overlap + 1, limit + 1) for space in " \n")
        if cut == -1:
            cut = limit
        yield text[start:cut]
        start = cut - overlap
    yield text[start:]


def chunk_document(doc_id: str, markdown: str) -> list[Chunk]:
    """Split a document by section heading, then by length.

    Text before the first section (the title and the notice) is not indexed. Chunks are numbered
    from 1 across the whole document and never span two sections.
    """
    title_match = _TITLE.search(markdown)
    title = title_match.group(1) if title_match else doc_id
    # With one capturing group, split returns [preamble, heading, body, heading, body, ...].
    parts = _SECTION_HEADING.split(markdown)
    chunks: list[Chunk] = []
    for heading, body in zip(parts[1::2], parts[2::2], strict=True):
        if not body.strip():
            continue
        for text in split_text(body.strip()):
            chunk_id = f"{doc_id}#{len(chunks) + 1}"
            chunks.append(Chunk(id=chunk_id, title=title, heading=heading, text=text))
    return chunks


def load_chunks(docs_dir: Path) -> list[Chunk]:
    """Chunk every `policy-NN*.md` file in `docs_dir`."""
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for path in sorted(docs_dir.glob("*.md")):
        match = _DOC_ID.match(path.name)
        if not match:
            continue
        doc_id = match.group()
        if doc_id in seen:
            raise ValueError(f"two documents have the id {doc_id} in {docs_dir}")
        seen.add(doc_id)
        chunks.extend(chunk_document(doc_id, path.read_text(encoding="utf-8")))
    return chunks
