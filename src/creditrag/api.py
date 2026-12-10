"""HTTP API: score one applicant and explain the score with SHAP and the policy documents."""

import sys
from collections.abc import Mapping
from typing import Any

import joblib
import numpy as np
import pandas as pd
import structlog
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.calibration import CalibratedClassifierCV

from creditrag.config import Settings
from creditrag.explain import ExplainError, Explanation, FeatureContribution, explain_customer
from creditrag.model import MODEL_FILENAME
from creditrag.rag.answer import answer_question
from creditrag.rag.index import E5Embedder, Embedder, VectorIndex
from creditrag.rag.llm import LLMClient, LLMError, create_llm

# Retrieval uses this fixed text: feature names and numbers would pull in unrelated chunks.
RETRIEVAL_QUERY = (
    "Which score cut-offs apply to the probability of default, "
    "and how are the main model factors given as reasons?"
)


class Citation(BaseModel):
    id: str
    title: str
    heading: str
    text: str


class ExplainResponse(BaseModel):
    probability: float
    top_factors: list[FeatureContribution]
    explanation: str
    citations: list[Citation]


def categorical_levels(model: CalibratedClassifierCV) -> dict[str, list[str]]:
    """Return the categories the model was trained with, for each categorical feature."""
    # The folds are subsets of one frame, so they all hold the same categories.
    booster = model.calibrated_classifiers_[0].estimator.booster_
    positions = booster.params.get("categorical_column", [])
    return {
        str(model.feature_names_in_[position]): levels
        for position, levels in zip(positions, booster.pandas_categorical or [], strict=True)
    }


def feature_row(model: CalibratedClassifierCV, values: Mapping[str, Any]) -> pd.DataFrame:
    """Build the one-row frame the model expects. Absent and null features are NaN.

    Raises ValueError listing every unknown feature and unusable value.
    """
    names = [str(name) for name in model.feature_names_in_]
    levels = categorical_levels(model)
    problems = [f"unknown feature: {name}" for name in values if name not in names]
    columns: dict[str, pd.Series[Any]] = {}
    for name in names:
        value = values.get(name)
        if name in levels:
            # LightGBM would silently score an unknown category as missing.
            if value is not None and value not in levels[name]:
                problems.append(f"{name} must be one of: {', '.join(levels[name])}")
                value = None
            columns[name] = pd.Series([value], dtype=pd.CategoricalDtype(levels[name]))
        else:
            # The range check also rejects NaN, infinity and integers too large for a float.
            if value is not None and not (
                type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max
            ):
                problems.append(f"{name} must be a finite number or null")
                value = None
            columns[name] = pd.Series([np.nan if value is None else value], dtype=np.float64)
    if problems:
        raise ValueError(problems)
    return pd.DataFrame(columns)


def policy_question(explanation: Explanation) -> str:
    # Feature names and directions only: the applicant's values are not sent to the language model.
    factors = "\n".join(f"- {item.feature} ({item.direction})" for item in explanation.top_features)
    return (
        "A model estimates this applicant's calibrated probability of default at "
        f"{explanation.calibrated_probability:.1%}. The factors that moved the score most are:\n"
        f"{factors}\n"
        "In at most four sentences, say what the policy requires for an application with this "
        "probability and how these factors may be used as reasons."
    )


def create_app(
    model: CalibratedClassifierCV, index: VectorIndex, embedder: Embedder, llm: LLMClient
) -> FastAPI:
    app = FastAPI(title="credit-risk-rag")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/explain")
    def explain(features: dict[str, Any]) -> ExplainResponse:
        try:
            row = feature_row(model, features)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=exc.args[0]) from exc
        explanation = explain_customer(model, row)
        hits = index.search(RETRIEVAL_QUERY, embedder)
        try:
            answer = answer_question(policy_question(explanation), hits, llm)
        except LLMError as exc:
            structlog.get_logger().error("explain_failed", error=str(exc))
            raise HTTPException(status_code=503, detail="language model unavailable") from exc
        return ExplainResponse(
            probability=explanation.calibrated_probability,
            top_factors=explanation.top_features,
            explanation=answer.text,
            citations=[
                Citation(
                    id=hit.chunk.id,
                    title=hit.chunk.title,
                    heading=hit.chunk.heading,
                    text=hit.chunk.text,
                )
                for hit in hits
                if hit.chunk.id in answer.citations
            ],
        )

    return app


def load_app(settings: Settings) -> FastAPI:
    """Create the app from the saved model and index.

    Raises ExplainError, RagError or LLMError if something it needs is not available.
    """
    model_path = settings.model_dir / MODEL_FILENAME
    if not model_path.is_file():
        raise ExplainError(f"model not found: {model_path} (run `creditrag model train` first)")
    # The cheap checks come first: loading the embedding model takes seconds.
    index = VectorIndex.load(settings.index_dir)
    llm = create_llm(settings)
    return create_app(joblib.load(model_path), index, E5Embedder(), llm)
