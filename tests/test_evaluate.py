from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from creditrag.rag.chunking import Chunk, load_chunks
from creditrag.rag.evaluate import (
    Question,
    evaluate,
    format_report,
    load_questions,
    write_review,
)
from creditrag.rag.index import RagError, VectorIndex, Vectors
from creditrag.rag.llm import FakeLLM

DATA_DIR = Path(__file__).parents[1] / "data"


class RankedEmbedder:
    """Every query ranks the passages in the order they were indexed."""

    def embed_passages(self, texts: Sequence[str]) -> Vectors:
        return np.array([[1.0 - 0.1 * i] for i in range(len(texts))], dtype=np.float32)

    def embed_query(self, text: str) -> Vectors:
        return np.ones((1, 1), dtype=np.float32)


def question(expected: str) -> Question:
    return Question(
        id="q", question="?", reference_answer="A.", expected_chunk_id=expected, status="draft"
    )


def index() -> VectorIndex:
    chunks = [
        Chunk(id=f"policy-01#{number}", title="T", heading="H", text="Body.")
        for number in range(1, 7)
    ]
    return VectorIndex.build(chunks, RankedEmbedder())


def test_questions_file_matches_the_corpus() -> None:
    questions = load_questions(DATA_DIR / "eval" / "questions.jsonl")
    corpus = {chunk.id for chunk in load_chunks(DATA_DIR / "docs")}

    assert [item.group for item in questions] == (
        ["original"] * 30 + ["harder"] * 10 + ["held-out"] * 10 + ["heldout-v2"] * 10
    )
    assert len({item.id for item in questions}) == 60
    assert all(item.status.startswith("draft") for item in questions)
    for item in questions:
        assert {item.expected_chunk_id, *item.additional_chunk_ids} <= corpus, item.id


def test_evaluate_counts_recall_and_citations_from_the_raw_reply() -> None:
    # policy-01#6 exists but is not retrieved; policy-09#1 does not exist.
    llm = FakeLLM("A [policy-01#1, policy-01#6]. B [policy-09#1].")

    report = evaluate(
        [question("policy-01#3"), question("policy-01#4")], index(), RankedEmbedder(), llm
    )

    assert report.recall_at_3 == 0.5
    assert (report.valid_citations, report.citations) == (4, 6)
    assert report.citation_validity == pytest.approx(2 / 3)
    assert report.replies_with_citations == 2
    assert "expected policy-01#4" in format_report(report)


def test_evaluate_without_citations_has_no_validity() -> None:
    report = evaluate([question("policy-01#1")], index(), RankedEmbedder(), FakeLLM("No."))

    assert report.citation_validity is None
    assert "n/a (0/0)" in format_report(report)


def test_report_lists_the_questions_with_no_citation() -> None:
    questions = [
        question("policy-01#1").model_copy(update={"id": "q01", "question": "First?"}),
        question("policy-01#1").model_copy(update={"id": "q02", "question": "Second?"}),
    ]

    class OneCitationLLM(FakeLLM):
        def complete(self, system: str, prompt: str) -> str:
            return "A [policy-01#1]." if "First?" in prompt else "No."

    report = evaluate(questions, index(), RankedEmbedder(), OneCitationLLM(""))

    assert format_report(report).endswith("Questions with no citation:\n  q02: Second?")


def test_report_breaks_the_numbers_down_by_group() -> None:
    questions = [
        question("policy-01#1").model_copy(update={"group": "tuning"}),
        question("policy-01#4").model_copy(update={"group": "held-out"}),
    ]
    llm = FakeLLM("A [policy-01#1][policy-09#1].")

    report = format_report(evaluate(questions, index(), RankedEmbedder(), llm))

    rows = [line.split() for line in report.splitlines()]
    assert ["tuning", "1/1", "1/2", "1/1"] in rows
    assert ["held-out", "0/1", "1/2", "1/1"] in rows


def test_recall_needs_every_expected_chunk() -> None:
    both = question("policy-01#1").model_copy(update={"additional_chunk_ids": ["policy-01#4"]})

    report = evaluate([both], index(), RankedEmbedder(), FakeLLM("A [policy-01#1]."))

    assert report.recall_at_3 == 0.0


def test_review_file_has_empty_marks_and_keeps_filled_ones(tmp_path: Path) -> None:
    report = evaluate(
        [question("policy-01#1")], index(), RankedEmbedder(), FakeLLM("A [policy-01#1].")
    )
    path = tmp_path / "review.csv"

    write_review(report, path)
    write_review(report, path)

    assert path.read_text(encoding="utf-8").splitlines() == [
        "id,question,reference_answer,model_answer,citations,correct",
        "q,?,A.,A [policy-01#1].,policy-01#1,",
    ]
    marked = path.read_text(encoding="utf-8").replace("policy-01#1,\n", "policy-01#1,1\n")
    path.write_text(marked, encoding="utf-8")
    with pytest.raises(RagError, match="already has marks"):
        write_review(report, path)


def test_evaluate_rejects_an_expected_chunk_that_is_not_indexed() -> None:
    llm = FakeLLM("A.")

    with pytest.raises(RagError, match="policy-09#1"):
        evaluate([question("policy-09#1")], index(), RankedEmbedder(), llm)
    assert llm.calls == []


@pytest.mark.parametrize("content", ["", "not json\n", '{"id": "q01"}\n'])
def test_load_questions_rejects_a_bad_file(tmp_path: Path, content: str) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(RagError):
        load_questions(path)
