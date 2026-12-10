"""Command-line interface."""

import argparse
from collections.abc import Sequence
from importlib.metadata import version


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="creditrag")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {version('credit-risk-rag')}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    build_parser().parse_args(argv)
