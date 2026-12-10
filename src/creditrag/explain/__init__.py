"""Explain one applicant's score with SHAP values."""

import warnings
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
import shap
from pydantic import BaseModel
from sklearn.calibration import CalibratedClassifierCV

from creditrag.data import ID_COLUMN, load_applications, validate_applications
from creditrag.model import MODEL_FILENAME, build_features

TOP_FEATURES = 5


class ExplainError(Exception):
    """The model or the requested applicant is not available."""


class FeatureContribution(BaseModel):
    feature: str
    shap_value: float
    direction: Literal["raises risk", "lowers risk"]


class Explanation(BaseModel):
    """`base_value` and the SHAP values are in raw-score (log-odds) units, not probabilities."""

    calibrated_probability: float
    base_value: float
    top_features: list[FeatureContribution]


def shap_values(
    model: CalibratedClassifierCV, rows: pd.DataFrame
) -> tuple[float, npt.NDArray[np.float64]]:
    """Return the base value and the SHAP value of every feature in every row.

    The model holds one LightGBM booster per calibration fold. Both results are averaged over the
    boosters, so a row's base value plus its SHAP values is the mean of their raw scores.
    """
    base_values: list[float] = []
    values: list[npt.NDArray[np.float64]] = []
    for fold in model.calibrated_classifiers_:
        explainer = shap.TreeExplainer(fold.estimator.booster_)
        with warnings.catch_warnings():
            # shap warns that the output "has changed to a list of ndarray"; for a booster it is
            # a single array of positive-class values, which the additivity test checks.
            warnings.filterwarnings("ignore", message="LightGBM binary classifier with")
            values.append(np.asarray(explainer.shap_values(rows), dtype=np.float64))
        base_values.append(float(explainer.expected_value))
    return float(np.mean(base_values)), np.mean(values, axis=0)


def explain_customer(model: CalibratedClassifierCV, row: pd.DataFrame) -> Explanation:
    """Explain a one-row frame of features, as returned by `build_features`.

    Features that contribute nothing are left out, so there can be fewer than TOP_FEATURES.
    """
    if len(row) != 1:
        raise ValueError(f"expected exactly one row, got {len(row)}")
    base_value, values = shap_values(model, row)
    contributions = values[0]
    largest = np.argsort(-np.abs(contributions), kind="stable")[:TOP_FEATURES]
    return Explanation(
        calibrated_probability=float(model.predict_proba(row)[0, 1]),
        base_value=base_value,
        top_features=[
            FeatureContribution(
                feature=str(row.columns[index]),
                shap_value=float(contributions[index]),
                direction="raises risk" if contributions[index] > 0 else "lowers risk",
            )
            for index in largest
            if contributions[index] != 0
        ],
    )


def explain_applicant(data_path: Path, model_dir: Path, sk_id_curr: int) -> Explanation:
    """Load the saved model and explain the applicant with this SK_ID_CURR."""
    model_path = model_dir / MODEL_FILENAME
    if not model_path.is_file():
        raise ExplainError(f"model not found: {model_path} (run `creditrag model train` first)")
    frame = load_applications(data_path)
    validate_applications(frame)
    selected = frame[ID_COLUMN] == sk_id_curr
    if not selected.any():
        raise ExplainError(f"{ID_COLUMN} {sk_id_curr} not found in {data_path}")
    # Types are inferred from the whole table, as in training: a single row with a missing
    # category would otherwise be read as numeric.
    row = build_features(frame).loc[selected]
    return explain_customer(joblib.load(model_path), row)


def format_explanation(sk_id_curr: int, explanation: Explanation) -> str:
    width = max((len(item.feature) for item in explanation.top_features), default=0)
    return "\n".join(
        [
            f"{ID_COLUMN} {sk_id_curr}",
            "",
            f"Calibrated probability of default: {explanation.calibrated_probability:.2%}",
            "",
            "Explanation of the raw score (log-odds before calibration, not a probability)",
            f"Base value: {explanation.base_value:+.4f}",
            "Top features by absolute SHAP value:",
            *(
                f"  {item.feature:<{width}}  {item.shap_value:+.4f}  {item.direction}"
                for item in explanation.top_features
            ),
        ]
    )
