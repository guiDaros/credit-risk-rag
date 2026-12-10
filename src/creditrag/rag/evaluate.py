"""Evaluate retrieval and citations on a fixed set of questions."""

import csv
from pathlib import Path

from pydantic import BaseModel, ValidationError

from creditrag.rag.answer import SYSTEM_PROMPT, build_prompt, check_reply, parse_citations
from creditrag.rag.index import Embedder, RagError, VectorIndex
from creditrag.rag.llm import LLMClient

RECALL_K = 3
REVIEW_COLUMNS = ("id", "question", "reference_answer", "model_answer", "citations", "correct")


class Question(BaseModel):
    id: str
    question: str
    reference_answer: str
    expected_chunk_id: str
    # Further chunks the answer needs, for questions that span two.
    additional_chunk_ids: list[str] = []
    status: str
    # Questions are reported by group as well as together.
    group: str = "all"


class QuestionResult(BaseModel):
    id: str
    group: str
    question: str
    reference_answer: str
    expected_chunk_ids: list[str]
    retrieved: list[str]
    citations: list[str]
    # What `rag ask` would show.
    answer: str

    @property
    def found(self) -> bool:
        return set(self.expected_chunk_ids) <= set(self.retrieved[:RECALL_K])


class EvalReport(BaseModel):
    """Rates are fractions. `citation_validity` is None when no reply had a citation."""

    questions: int
    recall_at_3: float
    citations: int
    valid_citations: int
    citation_validity: float | None
    replies_with_citations: int
    results: list[QuestionResult]
    # Ids of every chunk, to tell valid citations from invented ones.
    corpus: set[str]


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
    expected = {
        chunk_id
        for item in questions
        for chunk_id in [item.expected_chunk_id, *item.additional_chunk_ids]
    }
    unknown = sorted(expected - corpus)
    if unknown:
        raise RagError(f"expected chunks are not in the index: {', '.join(unknown)}")
    results = []
    for item in questions:
        hits = index.search(item.question, embedder)
        reply = llm.complete(SYSTEM_PROMPT, build_prompt(item.question, hits))
        results.append(
            QuestionResult(
                id=item.id,
                group=item.group,
                question=item.question,
                reference_answer=item.reference_answer,
                expected_chunk_ids=[item.expected_chunk_id, *item.additional_chunk_ids],
                retrieved=[hit.chunk.id for hit in hits],
                citations=parse_citations(reply),
                answer=check_reply(reply, hits).text,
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
        corpus=corpus,
    )


def write_review(report: EvalReport, path: Path) -> None:
    """Write the answers for a person to mark. The `correct` column is left empty.

    Raises RagError rather than overwrite a file that already has marks in it.
    """
    try:
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as file:
                if any((row.get("correct") or "").strip() for row in csv.DictReader(file)):
                    raise RagError(f"{path} already has marks in its correct column")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(REVIEW_COLUMNS)
            for result in report.results:
                writer.writerow(
                    [
                        result.id,
                        result.question,
                        result.reference_answer,
                        result.answer,
                        " ".join(result.citations),
                        "",
                    ]
                )
    except OSError as exc:
        raise RagError(f"could not write {path}: {exc}") from exc


def format_report(report: EvalReport) -> str:
    found = sum(result.found for result in report.results)
    validity = "n/a" if report.citation_validity is None else f"{report.citation_validity:.1%}"
    lines = [
        f"questions:              {report.questions}",
        f"recall@{RECALL_K}:               {report.recall_at_3:.1%} ({found}/{report.questions})",
        f"citation validity:      {validity} ({report.valid_citations}/{report.citations})",
        f"replies with citations: {report.replies_with_citations}/{report.questions}",
    ]
    groups = list(dict.fromkeys(result.group for result in report.results))
    if len(groups) > 1:
        lines.append(f"\n{'group':10} {f'recall@{RECALL_K}':>9} {'citations':>10} {'cited':>6}")
        for group in groups:
            members = [result for result in report.results if result.group == group]
            hits = sum(result.found for result in members)
            written = [chunk_id for result in members for chunk_id in result.citations]
            ok = sum(chunk_id in report.corpus for chunk_id in written)
            cited = sum(bool(result.citations) for result in members)
            lines.append(
                f"{group:10} {f'{hits}/{len(members)}':>9} {f'{ok}/{len(written)}':>10} "
                f"{f'{cited}/{len(members)}':>6}"
            )
    misses = [result for result in report.results if not result.found]
    if misses:
        lines.append(f"\nExpected chunk not in the top {RECALL_K}:")
        lines += [
            f"  {result.id}: expected {', '.join(result.expected_chunk_ids)}, "
            f"got {', '.join(result.retrieved[:RECALL_K])}"
            for result in misses
        ]
    uncited = [result for result in report.results if not result.citations]
    if uncited:
        lines.append("\nQuestions with no citation:")
        lines += [f"  {result.id}: {result.question}" for result in uncited]
    return "\n".join(lines)
