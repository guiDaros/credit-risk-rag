from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.calibration import CalibratedClassifierCV

from creditrag.api import categorical_levels, create_app
from creditrag.cli import main
from creditrag.explain import explain_customer
from creditrag.rag.answer import INSUFFICIENT_EVIDENCE
from creditrag.rag.chunking import Chunk
from creditrag.rag.index import VectorIndex, Vectors
from creditrag.rag.llm import FakeLLM, LLMClient, LLMError


class FakeEmbedder:
    """Every text gets the same vector: retrieval itself is tested in test_rag.py."""

    def embed_passages(self, texts: Sequence[str]) -> Vectors:
        return np.ones((len(texts), 2), dtype=np.float32)

    def embed_query(self, text: str) -> Vectors:
        return self.embed_passages([text])


class BrokenLLM:
    def complete(self, system: str, prompt: str) -> str:
        raise LLMError("could not reach Ollama")


def client(model: CalibratedClassifierCV, llm: LLMClient) -> TestClient:
    chunk = Chunk(id="policy-05#2", title="Review", heading="Cut-offs", text="Above 20%: declined.")
    index = VectorIndex.build([chunk], FakeEmbedder())
    return TestClient(create_app(model, index, FakeEmbedder(), llm))


def as_json(row: pd.DataFrame) -> dict[str, Any]:
    records = row.astype(object).where(row.notna(), None).to_dict(orient="records")
    return {str(name): value for name, value in records[0].items()}


def test_health(model: CalibratedClassifierCV) -> None:
    response = client(model, FakeLLM("")).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("position", [0, 3, 7])
def test_explain_matches_the_model(
    model: CalibratedClassifierCV, features: pd.DataFrame, position: int
) -> None:
    row = features.iloc[[position]]
    llm = FakeLLM("Declined above 20% [policy-05#2].")

    response = client(model, llm).post("/explain", json=as_json(row))

    assert response.status_code == 200
    expected = explain_customer(model, row)
    body = response.json()
    assert body["probability"] == expected.calibrated_probability
    assert body["top_factors"] == [item.model_dump() for item in expected.top_features]
    assert len(body["top_factors"]) == 5
    assert body["explanation"] == "Declined above 20% [policy-05#2]."
    assert body["citations"] == [
        {
            "id": "policy-05#2",
            "title": "Review",
            "heading": "Cut-offs",
            "text": "Above 20%: declined.",
        }
    ]
    [(_, prompt)] = llm.calls
    assert "Above 20%: declined." in prompt
    assert all(item.feature in prompt for item in expected.top_features)


@pytest.mark.parametrize("payload", [{}, {"AMT_CREDIT": None, "NAME_CONTRACT_TYPE": None}])
def test_missing_features_are_nan(
    model: CalibratedClassifierCV, features: pd.DataFrame, payload: dict[str, None]
) -> None:
    row = features.iloc[[0]].copy()
    for column in row.columns:
        row[column] = row[column].where(pd.Series(False, index=row.index))
    assert row.isna().all(axis=None)

    response = client(model, FakeLLM("")).post("/explain", json=payload)

    assert response.status_code == 200
    assert response.json()["probability"] == model.predict_proba(row)[0, 1]


def test_reply_without_citation_is_withheld(model: CalibratedClassifierCV) -> None:
    response = client(model, FakeLLM("Declined.")).post("/explain", json={})

    assert response.json()["explanation"] == INSUFFICIENT_EVIDENCE
    assert response.json()["citations"] == []


def test_unknown_keys_are_rejected(model: CalibratedClassifierCV) -> None:
    llm = FakeLLM("")

    response = client(model, llm).post(
        "/explain", json={"AMT_CREDIT": 1, "CODE_GENDER": "F", "TYPO": 2}
    )

    assert response.status_code == 422
    assert response.json()["detail"] == [
        "unknown feature: CODE_GENDER",
        "unknown feature: TYPO",
    ]
    assert llm.calls == []


@pytest.mark.parametrize("value", ["1000", True, [1], 10**400])
def test_bad_numeric_values_are_rejected(model: CalibratedClassifierCV, value: object) -> None:
    response = client(model, FakeLLM("")).post("/explain", json={"AMT_CREDIT": value})

    assert response.status_code == 422
    assert response.json()["detail"] == ["AMT_CREDIT must be a finite number or null"]


@pytest.mark.parametrize("value", ["No such type", 1, ["Cash loans"]])
def test_bad_categories_are_rejected(model: CalibratedClassifierCV, value: object) -> None:
    assert "NAME_CONTRACT_TYPE" in categorical_levels(model)

    response = client(model, FakeLLM("")).post("/explain", json={"NAME_CONTRACT_TYPE": value})

    assert response.status_code == 422
    assert response.json()["detail"][0].startswith("NAME_CONTRACT_TYPE must be one of: ")


def test_body_must_be_an_object(model: CalibratedClassifierCV) -> None:
    assert client(model, FakeLLM("")).post("/explain", json=[1]).status_code == 422


def test_unavailable_language_model(model: CalibratedClassifierCV) -> None:
    response = client(model, BrokenLLM()).post("/explain", json={})

    assert response.status_code == 503
    assert response.json() == {"detail": "language model unavailable"}


def test_serve_without_a_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CREDITRAG_MODEL_DIR", raising=False)

    with pytest.raises(SystemExit) as excinfo:
        main(["serve"])

    assert excinfo.value.code == 1
    assert "model not found" in capsys.readouterr().err
