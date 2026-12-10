import json
from pathlib import Path

import pandas as pd
import pytest

from creditrag.cli import main
from creditrag.data import (
    REQUIRED_COLUMNS,
    DataCheckError,
    check_applications,
    load_applications,
    validate_applications,
)

FIXTURE = Path(__file__).parent / "fixtures" / "application_sample.csv"


@pytest.fixture(autouse=True)
def isolated_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # The default data path is relative, so this keeps tests away from the real dataset.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CREDITRAG_DATA_DIR", raising=False)


@pytest.fixture
def frame() -> pd.DataFrame:
    return load_applications(FIXTURE)


def read_log(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    record: dict[str, object] = json.loads(capsys.readouterr().err)
    return record


def test_fixture_passes() -> None:
    summary = check_applications(FIXTURE)

    assert summary.rows == 50
    assert summary.default_rate == pytest.approx(4 / 50)
    assert len(summary.top_missing) == 10
    rates = list(summary.top_missing.values())
    assert rates == sorted(rates, reverse=True)


def test_top_missing_values(tmp_path: Path, frame: pd.DataFrame) -> None:
    sample = frame[list(REQUIRED_COLUMNS)].head(4).copy()
    sample["HALF"] = [1.0, None, 1.0, None]
    sample["ALL"] = [None, None, None, None]
    path = tmp_path / "small.csv"
    sample.to_csv(path, index=False)

    summary = check_applications(path)

    assert list(summary.top_missing.items())[:2] == [("ALL", 1.0), ("HALF", 0.5)]


@pytest.mark.parametrize("column", REQUIRED_COLUMNS)
def test_missing_required_column(frame: pd.DataFrame, column: str) -> None:
    with pytest.raises(DataCheckError, match=f"missing required columns: {column}"):
        validate_applications(frame.drop(columns=column))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("SK_ID_CURR", 900002, "duplicated"),
        ("SK_ID_CURR", 1.5, "only integers"),
        ("SK_ID_CURR", None, "only integers"),
        ("SK_ID_CURR", "abc", "only integers"),
        ("TARGET", 2, "only 0 or 1"),
        ("TARGET", None, "only 0 or 1"),
        ("TARGET", "yes", "only 0 or 1"),
    ],
)
def test_invalid_values(frame: pd.DataFrame, column: str, value: object, message: str) -> None:
    values = frame[column].astype(object)
    values.iloc[0] = value
    frame[column] = values.infer_objects()

    with pytest.raises(DataCheckError, match=message):
        validate_applications(frame)


def test_no_rows(frame: pd.DataFrame) -> None:
    with pytest.raises(DataCheckError, match="no data rows"):
        validate_applications(frame.head(0))


def test_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.touch()

    with pytest.raises(DataCheckError, match="cannot read"):
        check_applications(path)


def test_cli_path_option(capsys: pytest.CaptureFixture[str]) -> None:
    main(["data", "check", "--path", str(FIXTURE)])

    record = read_log(capsys)
    assert record["event"] == "data_check_passed"
    assert record["rows"] == 50
    assert record["default_rate"] == pytest.approx(0.08)


def test_cli_path_from_config(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "custom" / "raw" / "application_train.csv"
    target.parent.mkdir(parents=True)
    target.write_bytes(FIXTURE.read_bytes())
    monkeypatch.setenv("CREDITRAG_DATA_DIR", str(tmp_path / "custom"))

    main(["data", "check"])

    assert read_log(capsys)["path"] == str(target)


def test_cli_missing_file(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["data", "check"])

    assert excinfo.value.code == 1
    record = read_log(capsys)
    assert record["event"] == "data_check_failed"
    assert "data file not found" in str(record["error"])
