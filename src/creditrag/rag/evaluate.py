"""Evaluate retrieval and citations on a fixed set of questions."""

from pathlib import Path

from pydantic import BaseModel, ValidationError

from creditrag.rag.answer import SYSTEM_PROMPT, build_prompt, parse_citations
from creditrag.rag.index import Embedder, RagError, VectorIndex
from creditrag.rag.llm import LLMClient

RECALL_K = 3


class Question(BaseModel):
    id: str
    question: str
    reference_answer: str
    expected_chunk_id: str
    status: str


class QuestionResult(BaseModel):
    id: str
    question: str
    expected_chunk_id: str
    retrieved: list[str]
    citations: list[str]

    @property
    def found(self) -> bool:
        return self.expected_chunk_id in self.retrieved[:RECALL_K]


class EvalReport(BaseModel):
    """Rates are fractions. `citation_validity` is None when no reply had a citation."""

    questions: int
    recall_at_3: float
    citations: int
    valid_citations: int
    citation_validity: float | None
    replies_with_citations: int
    results: list[QuestionResult]


def load_questions(path: Path) -> list[Question]:
    """Read one question per line. Raises RagError if the file is missing, invalid or empty."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        questions = [Question.model_validate_json(line) for line in lines if line.strip()]
    except (OSError, UnicodeDecodeError, ValidationError) as exc:
        raise RagError(f"could not read the questions in {path}: {exc}") from exc
    if not questions:
        raise RagError(f"no questions in {path}")
    return questions


def evaluate(
    questions: list[Question], index: VectorIndex, embedder: Embedder, llm: LLMClient
) -> EvalReport:
    """Retrieve and answer every question as `rag ask` does, and measure the result.

    Citations are read from the raw replies, before `answer_question` would drop invalid ids. A
    citation is valid if its chunk exists anywhere in the corpus, retrieved or not.
    """
    corpus = {chunk.id for chunk in index.chunks}
    unknown = sorted({item.expected_chunk_id for item in questions} - corpus)
    if unknown:
        raise RagError(f"expected chunks are not in the index: {', '.join(unknown)}")
    results = []
    for item in questions:
        hits = index.search(item.question, embedder)
        reply = llm.complete(SYSTEM_PROMPT, build_prompt(item.question, hits))
        results.append(
            QuestionResult(
                id=item.id,
                question=item.question,
                expected_chunk_id=item.expected_chunk_id,
                retrieved=[hit.chunk.id for hit in hits],
                citations=parse_citations(reply),
            )
        )
    citations = [chunk_id for result in results for chunk_id in result.citations]
    valid = sum(chunk_id in corpus for chunk_id in citations)
    return EvalReport(
        questions=len(results),
        recall_at_3=sum(result.found for result in results) / len(results),
        citations=len(citations),
        valid_citations=valid,
        citation_validity=valid / len(citations) if citations else None,
        replies_with_citations=sum(bool(result.citations) for result in results),
        results=results,
    )


def format_report(report: EvalReport) -> str:
    found = sum(result.found for result in report.results)
    validity = "n/a" if report.citation_validity is None else f"{report.citation_validity:.1%}"
    lines = [
        f"questions:              {report.questions}",
        f"recall@{RECALL_K}:               {report.recall_at_3:.1%} ({found}/{report.questions})",
        f"citation validity:      {validity} ({report.valid_citations}/{report.citations})",
        f"replies with citations: {report.replies_with_citations}/{report.questions}",
    ]
    misses = [result for result in report.results if not result.found]
    if misses:
        lines.append(f"\nExpected chunk not in the top {RECALL_K}:")
        lines += [
            f"  {result.id}: expected {result.expected_chunk_id}, "
            f"got {', '.join(result.retrieved[:RECALL_K])}"
            for result in misses
        ]
    uncited = [result for result in report.results if not result.citations]
    if uncited:
        lines.append("\nQuestions with no citation:")
        lines += [f"  {result.id}: {result.question}" for result in uncited]
    return "\n".join(lines)
