from importlib.metadata import version

import pytest

from creditrag.cli import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])

    assert excinfo.value.code == 0
    assert capsys.readouterr().out == f"creditrag {version('credit-risk-rag')}\n"
