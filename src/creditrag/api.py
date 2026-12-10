"""HTTP API: score one applicant and explain the score with SHAP and the decision rules."""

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
from creditrag.explain import ExplainError, FeatureContribution, explain_customer
from creditrag.explain.labels import PROTECTED_FEATURES, PROTECTED_FLAG
from creditrag.explain.narrative import (
    NO_USABLE_REASON,
    Reason,
    build_reasons,
    check_decision_rules,
    decision_chunks,
    explain_with_policy,
    lacks_decline_reason,
)
from creditrag.model import MODEL_FILENAME
from creditrag.rag.chunking import Chunk
from creditrag.rag.index import VectorIndex
from creditrag.rag.llm import LLMClient, LLMError, create_llm


class Citation(BaseModel):
    id: str
    title: str
    heading: str
    text: str


class TopFactor(FeatureContribution):
    # Set when the feature is protected, and so is not among the reasons.
    flag: str | None = None


class ExplainResponse(BaseModel):
    probability: float
    top_factors: list[TopFactor]
    # Chosen by code from top_factors. The language model has no say in them.
    reasons: list[Reason]
    explanation: str
    # True, with a note, for a decline that has no reason to give.
    needs_human_review: bool
    review_note: str | None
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


def create_app(model: CalibratedClassifierCV, chunks: list[Chunk], llm: LLMClient) -> FastAPI:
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
        reasons = build_reasons(explanation)
        rules = decision_chunks(explanation.calibrated_probability, chunks)
        try:
            answer = explain_with_policy(explanation.calibrated_probability, reasons, rules, llm)
        except LLMError as exc:
            structlog.get_logger().error("explain_failed", error=str(exc))
            raise HTTPException(status_code=503, detail="language model unavailable") from exc
        needs_review = lacks_decline_reason(explanation.calibrated_probability, reasons)
        return ExplainResponse(
            probability=explanation.calibrated_probability,
            top_factors=[
                TopFactor(
                    **item.model_dump(),
                    flag=PROTECTED_FLAG if item.feature in PROTECTED_FEATURES else None,
                )
                for item in explanation.top_features
            ],
            reasons=reasons,
            explanation=answer.text,
            needs_human_review=needs_review,
            review_note=NO_USABLE_REASON if needs_review else None,
            citations=[
                Citation(**chunk.model_dump()) for chunk in rules if chunk.id in answer.citations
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
    chunks = VectorIndex.load(settings.index_dir).chunks
    check_decision_rules(chunks)
    llm = create_llm(settings)
    return create_app(joblib.load(model_path), chunks, llm)
