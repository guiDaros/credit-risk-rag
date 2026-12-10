"""Train and evaluate the default-probability model."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from creditrag.data import ID_COLUMN, TARGET_COLUMN, load_applications, validate_applications

TEST_SIZE = 0.2
CALIBRATION_FOLDS = 3
RELIABILITY_BINS = 10
# Gender is left out for fairness and legal reasons: see docs/model-card.md.
EXCLUDED_COLUMNS = (ID_COLUMN, TARGET_COLUMN, "CODE_GENDER")
MODEL_FILENAME = "model.joblib"
METRICS_FILENAME = "metrics.json"
CALIBRATION_FILENAME = "calibration.json"


@dataclass(frozen=True)
class Metrics:
    auc: float
    ks: float
    gini: float
    brier: float


@dataclass(frozen=True)
class ReliabilityBin:
    count: int
    min_predicted: float
    max_predicted: float
    mean_predicted: float
    observed_rate: float


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return every column not in EXCLUDED_COLUMNS, with non-numeric ones as category."""
    features = frame.drop(columns=list(EXCLUDED_COLUMNS))
    categorical = [
        column for column in features.columns if not pd.api.types.is_numeric_dtype(features[column])
    ]
    return features.astype(dict.fromkeys(categorical, "category"))


def evaluate(target: "pd.Series[int]", probability: npt.NDArray[np.float64]) -> Metrics:
    auc = float(roc_auc_score(target, probability))
    false_positive_rate, true_positive_rate, _ = roc_curve(target, probability)
    ks = float(np.max(true_positive_rate - false_positive_rate))
    brier = float(brier_score_loss(target, probability))
    return Metrics(auc=auc, ks=ks, gini=2 * auc - 1, brier=brier)


def reliability_table(
    target: "pd.Series[int]", probability: npt.NDArray[np.float64]
) -> list[ReliabilityBin]:
    """Compare predicted and observed rates in equal-sized bins, from lowest to highest score."""
    order = np.argsort(probability, kind="stable")
    observed = target.to_numpy()[order]
    predicted = probability[order]
    return [
        ReliabilityBin(
            count=len(rows),
            min_predicted=float(predicted[rows].min()),
            max_predicted=float(predicted[rows].max()),
            mean_predicted=float(predicted[rows].mean()),
            observed_rate=float(observed[rows].mean()),
        )
        for rows in np.array_split(np.arange(len(predicted)), RELIABILITY_BINS)
        if len(rows) > 0
    ]


def train_model(data_path: Path, model_dir: Path, random_state: int) -> Metrics:
    """Train on the application table, then save the model, test metrics and reliability table."""
    frame = load_applications(data_path)
    validate_applications(frame)

    train_features, test_features, train_target, test_target = train_test_split(
        build_features(frame),
        frame[TARGET_COLUMN],
        test_size=TEST_SIZE,
        stratify=frame[TARGET_COLUMN],
        random_state=random_state,
    )
    model = CalibratedClassifierCV(
        LGBMClassifier(random_state=random_state, verbose=-1),
        method="isotonic",
        cv=CALIBRATION_FOLDS,
    )
    model.fit(train_features, train_target)
    probability = model.predict_proba(test_features)[:, 1]
    metrics = evaluate(test_target, probability)
    bins = reliability_table(test_target, probability)

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / MODEL_FILENAME)
    (model_dir / METRICS_FILENAME).write_text(
        json.dumps(asdict(metrics), indent=2) + "\n", encoding="utf-8"
    )
    (model_dir / CALIBRATION_FILENAME).write_text(
        json.dumps([asdict(row) for row in bins], indent=2) + "\n", encoding="utf-8"
    )
    return metrics
