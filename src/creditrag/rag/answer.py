"""Answer a question from retrieved chunks, and refuse answers that cite none of them."""

import re
from collections.abc import Collection

from pydantic import BaseModel

from creditrag.rag.index import Hit
from creditrag.rag.llm import LLMClient

INSUFFICIENT_EVIDENCE = "insufficient evidence"

SYSTEM_PROMPT = f"""You answer questions about a lender's credit policy.

Use only the policy excerpts in the user message. After each statement, cite the id of the excerpt
that supports it in square brackets, for example [policy-03#2]. Cite only ids that appear in the
excerpts. If the excerpts do not answer the question, reply with exactly: {INSUFFICIENT_EVIDENCE}"""

_BRACKETS = re.compile(r"\[([^\[\]]*)\]")
_CHUNK_ID = re.compile(r"policy-\d+#\d+")


class Answer(BaseModel):
    """`citations` is empty exactly when `text` is the insufficient-evidence message."""

    text: str
    citations: list[str]


def _ids_in(bracket_content: str) -> list[str]:
    parts = (part.strip() for part in re.split(r"[,;]", bracket_content))
    return [part for part in parts if _CHUNK_ID.fullmatch(part)]


def parse_citations(text: str) -> list[str]:
    """Return the chunk ids cited in square brackets, in order of first appearance."""
    found = (chunk_id for match in _BRACKETS.finditer(text) for chunk_id in _ids_in(match.group(1)))
    return list(dict.fromkeys(found))


def _remove_unknown_citations(text: str, known: Collection[str]) -> str:
    def rewrite(match: re.Match[str]) -> str:
        ids = _ids_in(match.group(1))
        if not ids:
            return match.group()
        kept = [chunk_id for chunk_id in ids if chunk_id in known]
        return f"[{', '.join(kept)}]" if kept else ""

    return _BRACKETS.sub(rewrite, text)


def build_prompt(question: str, hits: list[Hit]) -> str:
    excerpts = "\n\n".join(
        f'<excerpt id="{hit.chunk.id}" section="{hit.chunk.title} - {hit.chunk.heading}">\n'
        f"{hit.chunk.text}\n</excerpt>"
        for hit in hits
    )
    return f"{excerpts}\n\nQuestion: {question}"


def answer_question(question: str, hits: list[Hit], llm: LLMClient) -> Answer:
    """Ask the model about the retrieved chunks.

    A citation is valid if it names one of those chunks. A reply without a valid citation is
    replaced by "insufficient evidence", and invalid ids are removed from a reply that has one.
    This checks that the ids exist, not that the chunks support what the reply says.
    """
    return check_reply(llm.complete(SYSTEM_PROMPT, build_prompt(question, hits)), hits)


def check_reply(reply: str, hits: list[Hit]) -> Answer:
    """Apply the citation rule of `answer_question` to a reply."""
    reply = reply.strip()
    retrieved = {hit.chunk.id for hit in hits}
    citations = [chunk_id for chunk_id in parse_citations(reply) if chunk_id in retrieved]
    if not citations:
        return Answer(text=INSUFFICIENT_EVIDENCE, citations=[])
    return Answer(text=_remove_unknown_citations(reply, retrieved), citations=citations)
