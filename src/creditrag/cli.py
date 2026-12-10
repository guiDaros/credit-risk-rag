"""Command-line interface."""

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import structlog

from creditrag.config import Settings
from creditrag.data import DataCheckError, check_applications
from creditrag.explain import ExplainError, explain_applicant, format_explanation
from creditrag.logging import configure_logging
from creditrag.model import train_model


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


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    configure_logging()
    if "handler" in args:
        args.handler(args)
