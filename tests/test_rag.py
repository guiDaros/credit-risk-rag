import json
from itertools import pairwise
from pathlib import Path

import httpx
import pytest

from creditrag.cli import main
from creditrag.config import Settings
from creditrag.rag.answer import INSUFFICIENT_EVIDENCE, answer_question, parse_citations
from creditrag.rag.bm25 import BM25
from creditrag.rag.chunking import Chunk, chunk_document, load_chunks, split_text
from creditrag.rag.index import E5Embedder, Hit, VectorIndex, build_index
from creditrag.rag.llm import FakeLLM, LLMError, OllamaClient, create_llm

DOCS_DIR = Path(__file__).parents[1] / "data" / "docs"


@pytest.fixture(scope="module")
def embedder() -> E5Embedder:
    # The real model, downloaded on first use: a fake one could not show that retrieval works.
    return E5Embedder()


@pytest.fixture
def default_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # No LLM variables, and an empty working directory so that no .env file is read.
    monkeypatch.chdir(tmp_path)
    for name in (
        "LLM_PROVIDER",
        "OLLAMA_URL",
        "OLLAMA_MODEL",
        "OLLAMA_TIMEOUT",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_MODEL",
        "MODEL_DIR",
    ):
        monkeypatch.delenv(f"CREDITRAG_{name}", raising=False)


def ollama(transport: httpx.MockTransport) -> OllamaClient:
    return OllamaClient("http://ollama.test:1234", "some-model", 7, transport=transport)


def hit(chunk_id: str) -> Hit:
    return Hit(chunk=Chunk(id=chunk_id, title="T", heading="H", text="Body."), score=1.0)


def test_split_text_limits_length_and_overlaps() -> None:
    text = " ".join(f"word{number:03d}" for number in range(200))

    pieces = list(split_text(text))

    assert len(pieces) > 1
    assert all(len(piece) <= 500 for piece in pieces)
    assert all(left[-50:] == right[:50] for left, right in pairwise(pieces))
    assert pieces[0] + "".join(piece[50:] for piece in pieces[1:]) == text


def test_split_text_without_whitespace() -> None:
    assert [len(piece) for piece in split_text("x" * 1000)] == [500, 500, 100]


def test_chunk_document_splits_by_heading() -> None:
    markdown = "# Title\n\nNotice.\n\n## One\n\nFirst.\n\n## Empty\n\n## Two\n\nSecond.\n"

    chunks = chunk_document("policy-09", markdown)

    assert [(chunk.id, chunk.heading, chunk.text) for chunk in chunks] == [
        ("policy-09#1", "One", "First."),
        ("policy-09#2", "Two", "Second."),
    ]
    assert {chunk.title for chunk in chunks} == {"Title"}


def test_corpus_is_marked_fictional_and_chunked() -> None:
    documents = sorted(DOCS_DIR.glob("*.md"))
    chunks = load_chunks(DOCS_DIR)

    assert len(documents) == 5
    for document in documents:
        header = document.read_text(encoding="utf-8").split("\n## ")[0]
        assert "FICTIONAL" in header
    assert {chunk.id.split("#")[0] for chunk in chunks} == {f"policy-0{n}" for n in range(1, 6)}
    assert len({chunk.id for chunk in chunks}) == len(chunks)


def test_retrieves_known_question_from_saved_index(tmp_path: Path, embedder: E5Embedder) -> None:
    build_index(DOCS_DIR, tmp_path, embedder)

    hits = VectorIndex.load(tmp_path).search("How recent must the latest payslip be?", embedder)

    assert len(hits) == 4
    assert (hits[0].chunk.id.split("#")[0], hits[0].chunk.heading) == (
        "policy-02",
        "Proof of income for employees",
    )
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    # First by meaning and first by words is the highest fused score there is.
    assert hits[0].score <= 2 / 61 + 1e-9


def test_word_matching_finds_a_sentence_the_embedding_ranks_low(embedder: E5Embedder) -> None:
    index = VectorIndex.build(load_chunks(DOCS_DIR), embedder)

    hits = index.search("Is it enough to tell an applicant that their score was low?", embedder)

    assert "policy-04#2" in [h.chunk.id for h in hits[:3]]


def test_bm25_scores_only_shared_words() -> None:
    scores = BM25(["Low scores are explained.", "Bank statements."]).scores("a low score")

    assert scores[0] > 0
    assert scores[1] == 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A [policy-03#2].", ["policy-03#2"]),
        ("A [policy-03#2][policy-01#1].", ["policy-03#2", "policy-01#1"]),
        ("A [policy-03#2, policy-01#1; policy-03#2].", ["policy-03#2", "policy-01#1"]),
        ("A [1], [policy-03], (policy-03#2) and policy-03#2.", []),
    ],
)
def test_parse_citations(text: str, expected: list[str]) -> None:
    assert parse_citations(text) == expected


@pytest.mark.parametrize(
    "reply",
    [
        "Above 45% is declined.",
        "Above 45% is declined [policy-99#1].",
        # In the corpus, but not among the retrieved chunks.
        "Above 45% is declined [policy-01#1].",
        "",
        INSUFFICIENT_EVIDENCE,
    ],
)
def test_reply_without_valid_citation_is_withheld(reply: str) -> None:
    answer = answer_question("When?", [hit("policy-03#2")], FakeLLM(reply))

    assert answer.text == INSUFFICIENT_EVIDENCE
    assert answer.citations == []


def test_cited_reply_is_returned_without_unknown_ids() -> None:
    llm = FakeLLM("Declined [policy-03#2, policy-99#1]. Reviewed [policy-98#4]. See [1].")

    answer = answer_question("When?", [hit("policy-03#2")], llm)

    assert answer.text == "Declined [policy-03#2]. Reviewed . See [1]."
    assert answer.citations == ["policy-03#2"]
    [(_, prompt)] = llm.calls
    assert "policy-03#2" in prompt
    assert "Question: When?" in prompt


def test_ollama_client_sends_chat_request() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        message = {"role": "assistant", "content": "Yes [policy-01#1].", "thinking": "Hmm."}
        return httpx.Response(200, json={"message": message, "done": True, "done_reason": "stop"})

    reply = ollama(httpx.MockTransport(respond)).complete("Rules.", "Question?")

    assert reply == "Yes [policy-01#1]."
    [request] = requests
    assert request.method == "POST"
    assert str(request.url) == "http://ollama.test:1234/api/chat"
    assert request.extensions["timeout"]["read"] == 7
    assert json.loads(request.content) == {
        "model": "some-model",
        "messages": [
            {"role": "system", "content": "Rules."},
            {"role": "user", "content": "Question?"},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
    }


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(404, json={"error": "model not found"}), "HTTP 404.*model not found"),
        (httpx.Response(200, text="not json"), "unexpected reply"),
        (httpx.Response(200, json={"done_reason": "stop"}), "unexpected reply"),
        (
            httpx.Response(200, json={"message": {"content": "A"}, "done_reason": "length"}),
            "done reason: length",
        ),
    ],
)
def test_ollama_client_rejects_bad_replies(response: httpx.Response, error: str) -> None:
    client = ollama(httpx.MockTransport(lambda request: response))

    with pytest.raises(LLMError, match=error):
        client.complete("Rules.", "Question?")


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (httpx.ConnectError("refused"), "could not reach Ollama at http://ollama.test:1234"),
        (httpx.ReadTimeout("slow"), "did not reply within 7 seconds"),
    ],
)
def test_ollama_client_reports_transport_errors(failure: Exception, error: str) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise failure

    with pytest.raises(LLMError, match=error):
        ollama(httpx.MockTransport(fail)).complete("Rules.", "Question?")


def test_ollama_reply_without_citation_is_withheld() -> None:
    body = {"message": {"content": "Above 45% is declined."}, "done_reason": "stop"}
    client = ollama(httpx.MockTransport(lambda request: httpx.Response(200, json=body)))

    answer = answer_question("When?", [hit("policy-03#2")], client)

    assert answer.text == INSUFFICIENT_EVIDENCE


@pytest.mark.usefixtures("default_settings")
def test_default_provider_is_ollama_and_needs_no_key() -> None:
    assert isinstance(create_llm(Settings()), OllamaClient)


@pytest.mark.usefixtures("default_settings")
def test_ask_with_anthropic_provider_needs_a_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    embedder: E5Embedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("CREDITRAG_LLM_PROVIDER", "anthropic")
    build_index(DOCS_DIR, tmp_path / "models" / "rag", embedder)

    with pytest.raises(SystemExit) as excinfo:
        main(["rag", "ask", "anything"])

    assert excinfo.value.code == 1
    assert "CREDITRAG_ANTHROPIC_API_KEY is not set" in capsys.readouterr().err
