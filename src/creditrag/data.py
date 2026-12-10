"""Load and validate the Home Credit application table."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"
REQUIRED_COLUMNS = (
    ID_COLUMN,
    TARGET_COLUMN,
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "DAYS_BIRTH",
    "CODE_GENDER",
    "NAME_CONTRACT_TYPE",
)


class DataCheckError(Exception):
    """The data file is missing, unreadable or does not match the expected schema."""


@dataclass(frozen=True)
class DataSummary:
    rows: int
    default_rate: float
    top_missing: dict[str, float]


def load_applications(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise DataCheckError(f"data file not found: {path}")
    try:
        # low_memory=False infers each column's type from the whole file, not per chunk.
        return pd.read_csv(path, low_memory=False)
    except (OSError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise DataCheckError(f"cannot read {path} as CSV: {exc}") from exc


def validate_applications(frame: pd.DataFrame) -> None:
    """Raise DataCheckError listing every schema problem found."""
    problems: list[str] = []
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        problems.append(f"missing required columns: {', '.join(missing)}")
    if frame.empty:
        problems.append("file has no data rows")
    else:
        if ID_COLUMN in frame.columns:
            ids = frame[ID_COLUMN]
            if not pd.api.types.is_integer_dtype(ids):
                problems.append(f"{ID_COLUMN} must contain only integers, with no blanks")
            elif not ids.is_unique:
                problems.append(f"{ID_COLUMN} has {ids.duplicated().sum()} duplicated values")
        if TARGET_COLUMN in frame.columns:
            target = frame[TARGET_COLUMN]
            if not (pd.api.types.is_integer_dtype(target) and target.isin([0, 1]).all()):
                problems.append(f"{TARGET_COLUMN} must contain only 0 or 1, with no blanks")
    if problems:
        raise DataCheckError("invalid schema: " + "; ".join(problems))


def summarize_applications(frame: pd.DataFrame, top: int = 10) -> DataSummary:
    missing_rates = frame.isna().mean().sort_values(ascending=False, kind="stable").head(top)
    return DataSummary(
        rows=len(frame),
        default_rate=float(frame[TARGET_COLUMN].mean()),
        top_missing={str(column): float(rate) for column, rate in missing_rates.items()},
    )


def check_applications(path: Path) -> DataSummary:
    frame = load_applications(path)
    validate_applications(frame)
    return summarize_applications(frame)
