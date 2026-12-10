"""Command-line interface."""

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import structlog

from creditrag.config import Settings
from creditrag.data import DataCheckError, check_applications
from creditrag.logging import configure_logging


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


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    configure_logging()
    if "handler" in args:
        args.handler(args)
