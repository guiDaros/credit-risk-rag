import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from creditrag.cli import main
from creditrag.data import load_applications
from creditrag.model import build_features, evaluate, reliability_table

FIXTURE = Path(__file__).parent / "fixtures" / "application_sample.csv"


@pytest.fixture(autouse=True)
def isolated_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Data and model paths are relative, so this keeps tests away from the real ones.
    monkeypatch.chdir(tmp_path)
    for name in ("DATA_DIR", "MODEL_DIR", "RANDOM_STATE"):
        monkeypatch.delenv(f"CREDITRAG_{name}", raising=False)


def test_build_features() -> None:
    frame = load_applications(FIXTURE)

    features = build_features(frame)

    excluded = ("SK_ID_CURR", "TARGET", "CODE_GENDER")
    assert list(features.columns) == [c for c in frame.columns if c not in excluded]
    assert isinstance(features["NAME_CONTRACT_TYPE"].dtype, pd.CategoricalDtype)
    assert all(
        isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_numeric_dtype(dtype)
        for dtype in features.dtypes
    )


def test_evaluate() -> None:
    metrics = evaluate(pd.Series([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8]))

    assert metrics.auc == pytest.approx(0.75)
    assert metrics.ks == pytest.approx(0.5)
    assert metrics.gini == pytest.approx(0.5)
    assert metrics.brier == pytest.approx(0.158125)


def test_reliability_table() -> None:
    probability = np.linspace(0.95, 0.0, 20)
    target = pd.Series([1] * 5 + [0] * 15)

    bins = reliability_table(target, probability)

    assert [row.count for row in bins] == [2] * 10
    assert bins[0].min_predicted == pytest.approx(0.0)
    assert bins[0].mean_predicted == pytest.approx(0.025)
    assert bins[0].observed_rate == 0.0
    assert bins[-1].max_predicted == pytest.approx(0.95)
    assert bins[-1].observed_rate == 1.0


def test_cli_train(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    main(["model", "train", "--path", str(FIXTURE)])

    record = json.loads(capsys.readouterr().err)
    metrics = json.loads((tmp_path / "models" / "metrics.json").read_text(encoding="utf-8"))
    assert record["event"] == "model_train_passed"
    assert set(metrics) == {"auc", "ks", "gini", "brier"}
    assert all(record[name] == value for name, value in metrics.items())

    calibration = tmp_path / "models" / "calibration.json"
    bins = json.loads(calibration.read_text(encoding="utf-8"))
    assert len(bins) == 10
    assert sum(row["count"] for row in bins) == 10

    model = joblib.load(tmp_path / "models" / "model.joblib")
    probability = model.predict_proba(build_features(load_applications(FIXTURE)))[:, 1]
    assert probability.shape == (50,)
    assert ((probability >= 0) & (probability <= 1)).all()


def test_cli_train_missing_file(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["model", "train"])

    assert excinfo.value.code == 1
    assert json.loads(capsys.readouterr().err)["event"] == "model_train_failed"
    assert not (tmp_path / "models").exists()
