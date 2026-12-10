from pathlib import Path

import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV

from creditrag.data import load_applications
from creditrag.model import build_features

FIXTURE = Path(__file__).parent / "fixtures" / "application_sample.csv"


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
