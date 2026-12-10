import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV

from creditrag.cli import main
from creditrag.data import load_applications
from creditrag.explain import explain_customer, shap_values
from creditrag.model import build_features

FIXTURE = Path(__file__).parent / "fixtures" / "application_sample.csv"


@pytest.fixture(autouse=True)
def isolated_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Data and model paths are relative, so this keeps tests away from the real ones.
    monkeypatch.chdir(tmp_path)
    for name in ("DATA_DIR", "MODEL_DIR", "RANDOM_STATE"):
        monkeypatch.delenv(f"CREDITRAG_{name}", raising=False)


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    return build_features(load_applications(FIXTURE))


@pytest.fixture(scope="module")
def model(features: pd.DataFrame) -> CalibratedClassifierCV:
    # With the default min_child_samples=20 the trees cannot split 50 rows, so every SHAP value
    # would be zero and the tests would prove nothing.
    classifier = LGBMClassifier(min_child_samples=2, random_state=0, verbose=-1)
    model = CalibratedClassifierCV(classifier, method="isotonic", cv=3)
    model.fit(features, load_applications(FIXTURE)["TARGET"])
    return model


def raw_scores(model: CalibratedClassifierCV, rows: pd.DataFrame) -> np.ndarray:
    return np.mean(
        [
            fold.estimator.booster_.predict(rows, raw_score=True)
            for fold in model.calibrated_classifiers_
        ],
        axis=0,
    )


def test_additivity(model: CalibratedClassifierCV, features: pd.DataFrame) -> None:
    base_value, values = shap_values(model, features)

    assert values.shape == features.shape
    assert np.abs(values).max() > 0.1
    np.testing.assert_allclose(
        base_value + values.sum(axis=1), raw_scores(model, features), rtol=0, atol=1e-6
    )


def test_explain_customer(model: CalibratedClassifierCV, features: pd.DataFrame) -> None:
    row = features.iloc[[3]]
    base_value, values = shap_values(model, row)

    explanation = explain_customer(model, row)

    assert explanation.base_value == base_value
    assert explanation.calibrated_probability == model.predict_proba(row)[0, 1]
    top = explanation.top_features
    assert [abs(item.shap_value) for item in top] == sorted(np.abs(values[0]), reverse=True)[:5]
    for item in top:
        assert item.shap_value == values[0][features.columns.get_loc(item.feature)]
        assert item.direction == ("raises risk" if item.shap_value > 0 else "lowers risk")


def test_explain_customer_needs_one_row(
    model: CalibratedClassifierCV, features: pd.DataFrame
) -> None:
    with pytest.raises(ValueError, match="exactly one row"):
        explain_customer(model, features.iloc[:2])


def save(model: CalibratedClassifierCV, directory: Path) -> None:
    directory.mkdir()
    joblib.dump(model, directory / "model.joblib")


def test_cli_explain(
    model: CalibratedClassifierCV, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    save(model, tmp_path / "models")
    sk_id_curr = load_applications(FIXTURE)["SK_ID_CURR"].iloc[0]

    main(["explain", "--sk-id-curr", str(sk_id_curr), "--path", str(FIXTURE)])

    output = capsys.readouterr().out
    assert f"SK_ID_CURR {sk_id_curr}" in output
    assert "Calibrated probability of default: " in output
    assert "log-odds before calibration" in output
    assert output.count(" risk") == 5


@pytest.mark.parametrize(("has_model", "error"), [(False, "model not found"), (True, "not found")])
def test_cli_explain_fails(
    model: CalibratedClassifierCV,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    has_model: bool,
    error: str,
) -> None:
    if has_model:
        save(model, tmp_path / "models")

    with pytest.raises(SystemExit) as excinfo:
        main(["explain", "--sk-id-curr", "1", "--path", str(FIXTURE)])

    assert excinfo.value.code == 1
    record = json.loads(capsys.readouterr().err)
    assert record["event"] == "explain_failed"
    assert error in record["error"]
