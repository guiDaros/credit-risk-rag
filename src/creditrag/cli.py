"""Command-line interface."""

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import structlog
import uvicorn

from creditrag.api import load_app
from creditrag.config import Settings
from creditrag.data import DataCheckError, check_applications
from creditrag.explain import ExplainError, explain_applicant, format_explanation
from creditrag.logging import configure_logging
from creditrag.model import train_model
from creditrag.rag.answer import answer_question
from creditrag.rag.evaluate import evaluate, format_report, load_questions, write_review
from creditrag.rag.index import E5Embedder, RagError, VectorIndex, build_index
from creditrag.rag.llm import LLMError, create_llm


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="creditrag")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {version('credit-risk-rag')}",
    )
    commands = parser.add_subparsers()

    data = commands.add_parser("data", help="work with the dataset")
    data_commands = data.add_subparsers(required=True, metavar="COMMAND")
    check = data_commands.add_parser("check", help="validate and summarize the application table")
    check.add_argument(
        "--path",
        type=Path,
        help="CSV file to check (default: <data_dir>/raw/application_train.csv)",
    )
    check.set_defaults(handler=run_data_check)

    model = commands.add_parser("model", help="work with the default-probability model")
    model_commands = model.add_subparsers(required=True, metavar="COMMAND")
    train = model_commands.add_parser("train", help="train, calibrate and evaluate the model")
    train.add_argument(
        "--path",
        type=Path,
        help="CSV file to train on (default: <data_dir>/raw/application_train.csv)",
    )
    train.set_defaults(handler=run_model_train)

    explain = commands.add_parser("explain", help="explain the score of one applicant")
    explain.add_argument("--sk-id-curr", type=int, required=True, help="applicant to explain")
    explain.add_argument(
        "--path",
        type=Path,
        help="CSV file with the applicant (default: <data_dir>/raw/application_train.csv)",
    )
    explain.set_defaults(handler=run_explain)

    rag = commands.add_parser("rag", help="ask questions about the policy documents")
    rag_commands = rag.add_subparsers(required=True, metavar="COMMAND")
    index = rag_commands.add_parser("index", help="index the documents in <data_dir>/docs")
    index.set_defaults(handler=run_rag_index)
    ask = rag_commands.add_parser("ask", help="answer a question, citing the documents")
    ask.add_argument("question", help="question about the policies")
    ask.set_defaults(handler=run_rag_ask)

    evaluation = commands.add_parser("eval", help="evaluate parts of the project")
    eval_commands = evaluation.add_subparsers(required=True, metavar="COMMAND")
    eval_rag = eval_commands.add_parser("rag", help="measure retrieval and citations")
    eval_rag.add_argument(
        "--path",
        type=Path,
        help="questions file (default: <data_dir>/eval/questions.jsonl)",
    )
    eval_rag.add_argument(
        "--review", type=Path, help="also write the answers to this CSV file, to be marked"
    )
    eval_rag.set_defaults(handler=run_eval_rag)

    serve = commands.add_parser("serve", help="serve the HTTP API")
    serve.add_argument("--host", default="127.0.0.1", help="address to bind (default: %(default)s)")
    serve.add_argument("--port", type=int, default=8000, help="port (default: %(default)s)")
    serve.set_defaults(handler=run_serve)

    return parser


def run_data_check(args: argparse.Namespace) -> None:
    log = structlog.get_logger()
    path: Path = args.path or Settings().application_path
    try:
        summary = check_applications(path)
    except DataCheckError as exc:
        log.error("data_check_failed", path=str(path), error=str(exc))
        raise SystemExit(1) from exc
    log.info("data_check_passed", path=str(path), **asdict(summary))


def run_model_train(args: argparse.Namespace) -> None:
    log = structlog.get_logger()
    settings = Settings()
    path: Path = args.path or settings.application_path
    try:
        metrics = train_model(path, settings.model_dir, settings.random_state)
    except DataCheckError as exc:
        log.error("model_train_failed", path=str(path), error=str(exc))
        raise SystemExit(1) from exc
    log.info(
        "model_train_passed",
        path=str(path),
        model_dir=str(settings.model_dir),
        random_state=settings.random_state,
        **asdict(metrics),
    )


def run_explain(args: argparse.Namespace) -> None:
    log = structlog.get_logger()
    settings = Settings()
    path: Path = args.path or settings.application_path
    try:
        explanation = explain_applicant(path, settings.model_dir, args.sk_id_curr)
    except (DataCheckError, ExplainError) as exc:
        log.error("explain_failed", path=str(path), error=str(exc))
        raise SystemExit(1) from exc
    print(format_explanation(args.sk_id_curr, explanation))


def run_rag_index(args: argparse.Namespace) -> None:
    log = structlog.get_logger()
    settings = Settings()
    try:
        chunks = build_index(settings.docs_dir, settings.index_dir, E5Embedder())
    except RagError as exc:
        log.error("rag_index_failed", error=str(exc))
        raise SystemExit(1) from exc
    log.info("rag_index_passed", chunks=len(chunks), index_dir=str(settings.index_dir))


def run_rag_ask(args: argparse.Namespace) -> None:
    log = structlog.get_logger()
    settings = Settings()
    question: str = args.question
    try:
        # The index and the settings are checked first: loading the embedding model takes seconds.
        index = VectorIndex.load(settings.index_dir)
        llm = create_llm(settings)
        hits = index.search(question, E5Embedder())
        answer = answer_question(question, hits, llm)
    except (RagError, LLMError) as exc:
        log.error("rag_ask_failed", error=str(exc))
        raise SystemExit(1) from exc
    print(answer.text)
    if answer.citations:
        print("\nSources:")
        for hit in hits:
            if hit.chunk.id in answer.citations:
                print(f"  [{hit.chunk.id}] {hit.chunk.title} - {hit.chunk.heading}")


def run_eval_rag(args: argparse.Namespace) -> None:
    log = structlog.get_logger()
    settings = Settings()
    path: Path = args.path or settings.questions_path
    try:
        questions = load_questions(path)
        index = VectorIndex.load(settings.index_dir)
        llm = create_llm(settings)
        report = evaluate(questions, index, E5Embedder(), llm)
        if args.review:
            write_review(report, args.review)
    except (RagError, LLMError) as exc:
        log.error("eval_rag_failed", error=str(exc))
        raise SystemExit(1) from exc
    print(format_report(report))


def run_serve(args: argparse.Namespace) -> None:
    log = structlog.get_logger()
    try:
        app = load_app(Settings())
    except (ExplainError, RagError, LLMError) as exc:
        log.error("serve_failed", error=str(exc))
        raise SystemExit(1) from exc
    uvicorn.run(app, host=args.host, port=args.port)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    configure_logging()
    if "handler" in args:
        args.handler(args)
